"""Offline Tianji + Sharpa checkpoint inference; never connects to hardware."""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_TOKENIZER_REL = Path("big_vision/paligemma_tokenizer.model")
DEFAULT_LOCAL_ASSETS_FALLBACKS = (
    Path.home() / ".cache/openpi",
    Path("/mnt/data/zsh/ckpt/TJ_sharpa/lerobot_v002"),
)
DEFAULT_VENDOR_OPENPI_FALLBACK = Path(
    "/mnt/workspace/zsh/worktrees/openpi-pi05-v1/trainers/openpitrainer/vendor/openpi"
)


def ensure_vendor_openpi_on_path() -> Path | None:
    """Prefer the canonical vendored OpenPI checkout when available before importing openpi."""
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    candidates: list[Path] = []
    env_vendor = os.environ.get("OPENPI_VENDOR_ROOT", "").strip()
    if env_vendor:
        candidates.append(Path(env_vendor).expanduser())
    if len(script_dir.parents) >= 2:
        candidates.append(script_dir.parents[1] / "vendor/openpi")
    candidates.append(DEFAULT_VENDOR_OPENPI_FALLBACK)

    for vendor_root in candidates:
        src = vendor_root / "src"
        if not (src / "openpi/models/pi0_realtime.py").is_file():
            continue
        client_src = vendor_root / "packages/openpi-client/src"
        for entry in (client_src, src):
            if entry.is_dir():
                text = str(entry.resolve())
                if text in sys.path:
                    sys.path.remove(text)
                sys.path.insert(0, text)
        return vendor_root.resolve()
    return None


def resolve_assets_root(
    checkpoint: Path | str | None = None,
    assets_root: Path | str | None = None,
) -> Path:
    """Resolve an offline directory containing ``big_vision/paligemma_tokenizer.model``."""
    if assets_root is not None:
        explicit = Path(assets_root).expanduser().resolve()
        tok = explicit / DEFAULT_TOKENIZER_REL
        if not tok.is_file():
            raise FileNotFoundError(
                f"Specified --assets-root does not contain {DEFAULT_TOKENIZER_REL}: {tok}"
            )
        return explicit

    candidates: list[Path] = []
    if checkpoint is not None:
        candidates.append(Path(checkpoint).expanduser().resolve())
    env_home = os.environ.get("OPENPI_DATA_HOME", "").strip()
    if env_home:
        candidates.append(Path(env_home).expanduser().resolve())
    candidates.extend(p.expanduser().resolve() for p in DEFAULT_LOCAL_ASSETS_FALLBACKS)

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if (cand / DEFAULT_TOKENIZER_REL).is_file():
            return cand

    searched = ", ".join(str(c) for c in seen)
    raise FileNotFoundError(
        f"Offline tokenizer {DEFAULT_TOKENIZER_REL} not found in any local assets root "
        f"(searched: {searched}). Pass --assets-root <dir> or stage the checkpoint with stage_deploy.py."
    )


def _canonicalize_model_dict(raw: dict) -> dict:
    """Convert JSON-deserialized list fields back to hashable tuples for frozen SharpaConfig."""
    out = dict(raw)
    if "bbox_query_token_ids" in out and out["bbox_query_token_ids"] is not None:
        out["bbox_query_token_ids"] = tuple(tuple(int(t) for t in q) for q in out["bbox_query_token_ids"])
    if "bbox_query_coord_counts" in out and out["bbox_query_coord_counts"] is not None:
        out["bbox_query_coord_counts"] = tuple(int(c) for c in out["bbox_query_coord_counts"])
    return out


def _ensure_state_clip_contract(manifest: dict) -> None:
    """Guarantee PaligemmaTokenizer clips normalized state to manifest['state_clip_range'] (even in older containers)."""
    clip_range = manifest.get("state_clip_range")
    if not clip_range or len(clip_range) != 2:
        return
    lo, hi = float(clip_range[0]), float(clip_range[1])
    from openpi.models import tokenizer as openpi_tokenizer

    def _has_minus_one(tok) -> bool:
        probe = np.full(58, lo - 1.0, dtype=np.float32)
        tokens, mask = tok.tokenize("clip probe", probe)
        decoded = tok._tokenizer.decode(tokens[mask].tolist())
        return (" -1" in decoded) or ("State: -1" in decoded)

    tok = openpi_tokenizer.PaligemmaTokenizer(512)
    if not _has_minus_one(tok):
        return
    logger.warning(
        "Installed openpi.models.tokenizer lacks lower state clipping; installing runtime [%g, %g] clip guard",
        lo,
        hi,
    )
    orig_tokenize = openpi_tokenizer.PaligemmaTokenizer.tokenize
    if not getattr(orig_tokenize, "_sharpa_clip_patched", False):
        def _clipped_tokenize(self, prompt: str, state=None):
            if state is not None:
                state = np.clip(np.asarray(state), lo, hi)
            return orig_tokenize(self, prompt, state)

        _clipped_tokenize._sharpa_clip_patched = True  # type: ignore[attr-defined]
        openpi_tokenizer.PaligemmaTokenizer.tokenize = _clipped_tokenize  # type: ignore[assignment]
    if _has_minus_one(tok):
        raise RuntimeError("Failed to enforce state_clip_range on PaligemmaTokenizer; refusing unsafe inference")


def _ensure_trained_rtc_contract(manifest: dict) -> None:
    """Verify the imported OpenPI Pi0 implementation supports Trained-RTC action_prefix arguments."""
    if int(manifest.get("model", {}).get("train_time_rtc_max_delay", 0)) <= 0:
        return
    from openpi.models import pi0

    sig = inspect.signature(pi0.Pi0.sample_actions)
    if "action_prefix" not in sig.parameters or "prefix_length" not in sig.parameters:
        raise RuntimeError(
            f"Imported openpi.models.pi0 ({pi0.__file__}) does not support Trained-RTC "
            "(action_prefix/prefix_length); prepend trainers/openpitrainer/vendor/openpi/src to PYTHONPATH."
        )


def load_policy(checkpoint, *, install_realtime=False, sample_kwargs=None, assets_root=None):
    ensure_vendor_openpi_on_path()
    checkpoint = Path(checkpoint).resolve()
    resolved_assets = resolve_assets_root(checkpoint, assets_root)
    if assets_root is not None or not (
        os.environ.get("OPENPI_DATA_HOME")
        and (Path(os.environ["OPENPI_DATA_HOME"]) / DEFAULT_TOKENIZER_REL).is_file()
    ):
        os.environ["OPENPI_DATA_HOME"] = str(resolved_assets)

    from config import build
    from model import SharpaConfig
    from openpi.policies.policy_config import create_trained_policy

    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
    _ensure_trained_rtc_contract(manifest)
    _ensure_state_clip_contract(manifest)
    if install_realtime:
        from openpi.models import pi0_realtime

        sig = inspect.signature(pi0_realtime.realtime_sample_actions)
        if "action_prefix" not in sig.parameters or "prefix_length" not in sig.parameters:
            raise RuntimeError(
                "Installed openpi.models.pi0_realtime.realtime_sample_actions does not support "
                "Trained-RTC (action_prefix/prefix_length); update vendor/openpi before serving"
            )
        pi0_realtime.install_realtime_patch()
    config = build(manifest["settings"], checkpoint=checkpoint)
    config = dataclasses.replace(config, model=SharpaConfig(**_canonicalize_model_dict(manifest["model"])))
    return create_trained_policy(config, checkpoint, sample_kwargs=sample_kwargs)


if __name__ == "__main__":
    ensure_vendor_openpi_on_path()
    from dataset import SharpaDataset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--assets-root", type=Path, default=None)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    sample = SharpaDataset(args.dataset)[args.index]
    policy = load_policy(args.checkpoint, assets_root=args.assets_root)
    result = policy.infer({k: sample[k] for k in ("images", "state", "prompt")})
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 58) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid output shape/values: {actions.shape}")
    print(
        json.dumps(
            {
                "status": "INFERENCE_OK",
                "shape": list(actions.shape),
                "absolute_joint_action_first": actions[0].tolist(),
            }
        )
    )
