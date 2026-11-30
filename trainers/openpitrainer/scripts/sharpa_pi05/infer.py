"""Offline Tianji + Sharpa checkpoint inference; never connects to hardware."""

import argparse
import dataclasses
import inspect
import json
import logging
from pathlib import Path

import numpy as np
from config import build
from dataset import SharpaDataset
from model import SharpaConfig
from openpi.policies.policy_config import create_trained_policy

logger = logging.getLogger(__name__)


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


def load_policy(checkpoint, *, install_realtime=False, sample_kwargs=None):
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads((checkpoint / "training_manifest.json").read_text())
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--index", type=int, default=0)
    args = p.parse_args()
    sample = SharpaDataset(args.dataset)[args.index]
    policy = load_policy(args.checkpoint)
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
