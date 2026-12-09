# ruff: noqa: PLC0415
# Backend imports stay lazy so preparation does not initialize a GPU runtime.
"""Paired, teacher-forced EE62 evaluation directly from held-out native MCAP.

Run --prepare-only once, then give both model runs the same --selection JSON.
Every checkpoint predicts its native chunk; only the common first16 steps are
scored against command targets. Raw recordings stay on OSS. Closed NPZ files
are assembled in memory before sequential OSS writes.
"""

import argparse
import dataclasses
import gc
import io
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from openpi.shared.tianji_mcap import ARM_COMMAND
from openpi.shared.tianji_mcap import ARM_STATE
from openpi.shared.tianji_mcap import COMMAND_TOPICS
from openpi.shared.tianji_mcap import HEAD
from openpi.shared.tianji_mcap import STATE_TOPICS
from openpi.shared.tianji_mcap import TACTILE_TOPICS
from openpi.shared.tianji_mcap import McapEpisode
from openpi.shared.tianji_mcap import load_manifest
from openpi.shared.tianji_sharpa import rot6d_to_matrix


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_npz(path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    with Path(path).open("wb") as target:
        target.write(buffer.getvalue())


def rotation_error_degrees(prediction, target):
    pred = rot6d_to_matrix(prediction)
    gt = rot6d_to_matrix(target)
    return np.rad2deg(Rotation.from_matrix((pred @ np.swapaxes(gt, -1, -2)).reshape(-1, 3, 3)).magnitude()).reshape(
        prediction.shape[:-1]
    )


def physical_metrics(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.shape != prediction.shape or target.ndim != 3 or target.shape[-1] != 62:
        raise ValueError("Expected matching (anchors,horizon,62) absolute action arrays.")
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Nonfinite action prediction.")
    result = {}
    for side, offset in (("left", 0), ("right", 31)):
        pos = np.linalg.norm(prediction[..., offset : offset + 3] - target[..., offset : offset + 3], axis=-1) * 100
        rot = rotation_error_degrees(prediction[..., offset + 3 : offset + 9], target[..., offset + 3 : offset + 9])
        hand = prediction[..., offset + 9 : offset + 31] - target[..., offset + 9 : offset + 31]
        result[side] = {
            "position_mean_cm": float(pos.mean()),
            "position_p95_cm": float(np.quantile(pos, 0.95)),
            "rotation_mean_deg": float(rot.mean()),
            "rotation_p95_deg": float(np.quantile(rot, 0.95)),
            "hand_mae_rad": float(np.abs(hand).mean()),
            "hand_rmse_rad": float(np.sqrt(np.square(hand).mean())),
        }
    result["mean_position_cm"] = (result["left"]["position_mean_cm"] + result["right"]["position_mean_cm"]) / 2
    result["mean_rotation_deg"] = (result["left"]["rotation_mean_deg"] + result["right"]["rotation_mean_deg"]) / 2
    return result


def active_anchors(states, targets):
    """Report commands that depart from measured state; thresholds are fixed before inference."""
    active = np.zeros(len(states), dtype=bool)
    for offset in (0, 31):
        pos = np.linalg.norm(targets[..., offset : offset + 3] - states[:, None, offset : offset + 3], axis=-1)
        current_rot = np.broadcast_to(
            states[:, None, offset + 3 : offset + 9], targets[..., offset + 3 : offset + 9].shape
        )
        rot = rotation_error_degrees(targets[..., offset + 3 : offset + 9], current_rot)
        hand = np.abs(targets[..., offset + 9 : offset + 31] - states[:, None, offset + 9 : offset + 31])
        active |= (pos.max(axis=1) > 0.005) | (rot.max(axis=1) > 3) | (hand.max(axis=(1, 2)) > 0.05)
    return active


def episode_anchors(reader, *, fps=30, required_future=50):
    topics = (HEAD, ARM_STATE, ARM_COMMAND, *STATE_TOPICS, *COMMAND_TOPICS, *TACTILE_TOPICS)
    start, end = reader.bounds(topics)
    times = start + np.rint(np.arange(int((end - start) * fps / 1e9) + 1) * 1e9 / fps).astype(np.int64)
    observations, commands = np.ones((2, len(times)), dtype=bool)
    for i, t in enumerate(times):
        try:
            reader.vector(t)
            reader.joints(t)
            reader.at(HEAD, t, max_age_ns=100_000_000)
            for topic in TACTILE_TOPICS:
                reader.at(topic, t, max_age_ns=50_000_000)
        except ValueError:
            observations[i] = False
        try:
            reader.vector(t, command=True)
        except ValueError:
            commands[i] = False
    return [
        int(times[i])
        for i in range(len(times) - required_future + 1)
        if observations[i] and commands[i : i + required_future].all()
    ]


def load_evaluation(args):
    entries = load_manifest(args.manifest, "validation")
    saved = json.loads(args.selection.read_text()) if args.selection and args.selection.exists() else None
    if saved and (
        saved["fps"] != args.fps or saved["horizon"] != args.horizon or saved["required_future"] != args.required_future
    ):
        raise ValueError("Selection and evaluation temporal contracts differ.")
    episodes, selection = [], []
    for entry in entries:
        print(f"Indexing validation {entry['episode_id']}", flush=True)
        reader = McapEpisode(entry["path"], rgb_views=args.rgb_views)
        if saved:
            selected = next(x for x in saved["episodes"] if x["episode_id"] == entry["episode_id"])
            if selected["path"] != entry["path"] or selected["task"] != entry["task"]:
                raise ValueError("Selection refers to another recording or task.")
            times = selected["times_ns"]
        else:
            times = episode_anchors(reader, fps=args.fps, required_future=args.required_future)
        if args.max_anchors:
            times = times[: args.max_anchors]
        if not times:
            raise ValueError(f"No complete evaluation windows in {entry['episode_id']}.")
        for t in times:
            for topic in reader.rgb_topics.values():
                reader.at(topic, t, max_age_ns=100_000_000)
        states = np.stack([reader.vector(t) for t in times])
        joints = np.stack([reader.joints(t) for t in times])
        targets = np.stack(
            [
                np.stack([reader.vector(t + round(k * 1e9 / args.fps), command=True) for k in range(args.horizon)])
                for t in times
            ]
        )
        episodes.append(
            {
                **entry,
                "reader": reader,
                "times": times,
                "states": states,
                "joints": joints,
                "targets": targets,
                "active": active_anchors(states, targets),
            }
        )
        selection.append({k: entry[k] for k in ("episode_id", "path", "task")})
        selection[-1]["times_ns"] = times
        print(f"{entry['episode_id']}: {len(times)} shared anchors", flush=True)
    return episodes, {
        "fps": args.fps,
        "horizon": args.horizon,
        "required_future": args.required_future,
        "split": "validation",
        "episodes": selection,
    }


def openpi_policy(args, checkpoint, *, pretrained=False):
    from flax import nnx
    import jax
    import jax.numpy as jnp

    from openpi import transforms
    from openpi.policies import policy as policy_lib
    from openpi.policies import policy_config
    from openpi.shared import normalize
    from openpi.training import config

    base = config.get_config("pi05_tianji_sharpa_mcap")
    base = dataclasses.replace(
        base,
        data=dataclasses.replace(base.data, rgb_views=tuple(args.rgb_views)),
        policy_metadata={**base.policy_metadata, "rgb_views": list(args.rgb_views)},
    )
    stats = normalize.load(args.norm_checkpoint / "assets" / "tianji_sharpa_mcap")
    if not pretrained:
        return policy_config.create_trained_policy(
            base, checkpoint, norm_stats=stats, sample_kwargs={"num_steps": args.inference_steps}
        )
    # Reproduce the seed42 training initialization of the rebuilt62D projections.
    _, init_rng = jax.random.split(jax.random.key(base.seed))
    model = base.model.create(init_rng)
    graphdef, state = nnx.split(model)
    loader = dataclasses.replace(base.weight_loader, params_path=str(args.pretrained_dir / "params"))
    loaded = loader.load(state.to_pure_dict())
    state.replace_by_pure_dict(jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), loaded))
    model = nnx.merge(graphdef, state)
    data = base.data.create(base.assets_dirs, base.model)
    return policy_lib.Policy(
        model,
        transforms=[
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(stats, use_quantiles=data.use_quantile_norm),
            *data.data_transforms.outputs,
        ],
        sample_kwargs={"num_steps": args.inference_steps},
    )


def ftp1_policy(args, checkpoint, *, pretrained=False):
    import torch

    from openpi.policies.adapters.tianji_sharpa_ftp1 import TianjiSharpaFTP1Policy
    from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper
    from openpi.policies.ftp1_load_utils import _load_ftp1_model_weights

    wrapper = FTP1InferenceWrapper(
        str(args.norm_checkpoint if pretrained else checkpoint),
        "TianjiSharpaNativeMcap",
        device="cuda",
        num_inference_steps=args.inference_steps,
    )
    if pretrained:
        _load_ftp1_model_weights(wrapper.model, args.pretrained_dir, "cuda")
    wrapper.model.eval()
    # This run normalizes in the domain layer; the serialized shared layer is intentionally empty.
    if wrapper.domain_norm_stats is None:
        raise ValueError("Missing training normalization; refusing unnormalized evaluation.")
    torch.cuda.synchronize()
    return TianjiSharpaFTP1Policy(wrapper, head_only=tuple(args.rgb_views) == ("head",), native_mcap=True)


def rgb_observation(reader, time_ns, rgb_views):
    """Preserve camera identity and use the reader's causal freshness checks."""
    return {
        "observation/image" if view == "head" else f"observation/{view}_image": reader.rgb(view, time_ns)
        for view in rgb_views
    }


def summarize(episodes, predictions, latency):
    per_episode = []
    for ep, pred in zip(episodes, predictions, strict=True):
        row = {
            "episode_id": ep["episode_id"],
            "anchors": len(pred),
            "active_anchors": int(ep["active"].sum()),
            "metrics": physical_metrics(ep["targets"], pred),
        }
        row["active_metrics"] = (
            physical_metrics(ep["targets"][ep["active"]], pred[ep["active"]]) if ep["active"].any() else None
        )
        per_episode.append(row)
    macro = {
        k: float(np.mean([r["metrics"][k] for r in per_episode])) for k in ["mean_position_cm", "mean_rotation_deg"]
    }
    result = {
        "per_episode": per_episode,
        "macro_average": macro,
        "pooled": physical_metrics(np.concatenate([e["targets"] for e in episodes]), np.concatenate(predictions)),
    }
    if latency:
        result["latency_ms"] = {
            "p50": float(np.median(latency)),
            "p95": float(np.quantile(latency, 0.95)),
            "count": len(latency),
        }
    return result


def evaluate(args, episodes, label, checkpoint=None):
    predictions, latencies = [], []
    backend = None
    if args.model != "hold":
        backend = (
            openpi_policy(args, checkpoint, pretrained=label == "pretrained")
            if args.model == "openpi"
            else ftp1_policy(args, checkpoint, pretrained=label == "pretrained")
        )
    warmed = False
    for ep_index, ep in enumerate(episodes):
        output = []
        for i, t in enumerate(ep["times"]):
            state = ep["states"][i]
            if backend is None:
                actions = np.repeat(state[None], args.horizon, axis=0)
            else:
                cache = ep.setdefault("observations", {})
                if i not in cache:
                    obs = {
                        "observation/state": state,
                        **rgb_observation(ep["reader"], t, args.rgb_views),
                        "prompt": ep["task"],
                    }
                    if args.model == "ftp1":
                        frames = ep["reader"].deform(t)
                        obs.update(
                            {
                                "observation/joints": ep["joints"][i],
                                "observation/left_tactile_deform": frames[:5],
                                "observation/right_tactile_deform": frames[5:],
                            }
                        )
                    cache[i] = obs
                obs = cache[i]
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, ep_index, i]))
                if args.model == "ftp1":
                    import torch

                    torch.manual_seed(int(rng.integers(0, 2**31)))
                    if not warmed:
                        backend.infer(obs)
                        torch.cuda.synchronize()
                        warmed = True
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    actions = backend.infer(obs)["actions"]
                    torch.cuda.synchronize()
                else:
                    noise = rng.standard_normal((50, 62), dtype=np.float32)
                    if not warmed:
                        backend.infer(obs, noise=noise)
                        warmed = True
                    start = time.perf_counter()
                    actions = backend.infer(obs, noise=noise)["actions"]
                latencies.append((time.perf_counter() - start) * 1000)
            if actions.shape[0] < args.horizon:
                raise ValueError("Model prediction is shorter than the common scoring horizon.")
            output.append(actions[: args.horizon])
            if (i + 1) % 100 == 0:
                print(f"{args.model}/{label}/{ep['episode_id']}: {i + 1}/{len(ep['times'])}", flush=True)
        predictions.append(np.stack(output))
    result = summarize(episodes, predictions, latencies)
    result.update(
        model=args.model,
        label=label,
        checkpoint=str(checkpoint) if checkpoint else None,
        seed=args.seed,
        horizon=args.horizon,
        inference_steps=args.inference_steps,
        rgb_views=list(args.rgb_views),
        native_horizon=16 if backend is None else backend.metadata.get("action_horizon", 50),
        active_thresholds={"position_m": 0.005, "rotation_deg": 3, "hand_rad": 0.05},
    )
    output_dir = args.output_dir / label
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "metrics.json", result)
    write_npz(
        output_dir / "predictions.npz",
        prediction=np.concatenate(predictions),
        target=np.concatenate([e["targets"] for e in episodes]),
        state=np.concatenate([e["states"] for e in episodes]),
        time_ns=np.concatenate([e["times"] for e in episodes]),
        active=np.concatenate([e["active"] for e in episodes]),
        episode_id=np.concatenate([np.full(len(e["times"]), e["episode_id"]) for e in episodes]),
    )
    print(f"RESULT {args.model}/{label}: {json.dumps(result['macro_average'])}", flush=True)
    del backend
    gc.collect()
    if args.model == "ftp1":
        import torch

        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["hold", "openpi", "ftp1"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--norm-checkpoint", type=Path)
    parser.add_argument("--pretrained-dir", type=Path)
    parser.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--include-pretrained", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--required-future", type=int, default=50)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--rgb-views", nargs="+", choices=("head", "left_wrist", "right_wrist"), default=["head"])
    parser.add_argument("--max-anchors", type=int, default=0, help="Per-episode limit, only for smoke checks")
    args = parser.parse_args()
    if args.fps <= 0 or not 0 < args.horizon <= args.required_future or args.inference_steps <= 0:
        parser.error("Invalid sampling frequency or horizon")
    if args.model != "hold" and (not args.norm_checkpoint or not args.checkpoints):
        parser.error("Model evaluation requires --norm-checkpoint and --checkpoints")
    if args.include_pretrained and not args.pretrained_dir:
        parser.error("--include-pretrained requires --pretrained-dir")
    if args.max_anchors < 0:
        parser.error("--max-anchors must be non-negative")
    if tuple(args.rgb_views) not in (("head",), ("head", "left_wrist", "right_wrist")):
        parser.error("--rgb-views must be head, or head left_wrist right_wrist")
    episodes, selection = load_evaluation(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.selection and not args.selection.exists():
        write_json(args.selection, selection)
    write_json(args.output_dir / "selection.json", selection)
    if args.model == "hold":
        evaluate(args, episodes, "hold")
    elif not args.prepare_only:
        if args.include_pretrained:
            evaluate(args, episodes, "pretrained", args.pretrained_dir)
        results = [evaluate(args, episodes, str(int(c.name) + 1), c) for c in args.checkpoints]
        write_json(args.output_dir / "checkpoint_summary.json", results)


if __name__ == "__main__":
    main()
