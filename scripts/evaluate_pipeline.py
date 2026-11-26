"""Re-evaluate every trained tier on the canonical held-out AG News split.

This script scores bronze/silver/gold using exactly the inference code the API
runs (normalization, framing, calibration), so a discrepancy between these
numbers and the metrics.json numbers points to a train/serve skew bug.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(PROJECT_ROOT / ".hf_cache" / "datasets"))

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from newsclass.config import env_artifacts_dir  # noqa: E402
from newsclass.registry import ModelRegistry  # noqa: E402
from newsclass.train import load_split  # noqa: E402


def evaluate_tier(registry: ModelRegistry, tier: str, texts: list[str], labels: list[int]):
    model, _, reason = registry.resolve(tier, tier)
    if reason:
        raise RuntimeError(f"could not load tier {tier}: {reason}")
    predicted_indices, probabilities = model.predict(texts)
    accuracy = float(accuracy_score(labels, predicted_indices))
    macro_f1 = float(f1_score(labels, predicted_indices, average="macro"))
    confidences = probabilities.max(axis=1)
    mean_conf = float(confidences.mean())
    return {
        "tier": tier,
        "n": len(texts),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_confidence": round(mean_conf, 4),
    }


def main():
    artifacts_dir = env_artifacts_dir()
    registry = ModelRegistry(artifacts_dir)
    available = registry.available_tiers()
    print(f"available tiers: {available}", flush=True)

    _, _val_df, test_df = load_split(rows=20000)
    texts = test_df["text"].tolist()
    labels = test_df["label"].tolist()
    print(f"canonical test set size: {len(texts)}", flush=True)

    results = {}
    for tier in ("bronze", "silver", "gold"):
        if tier not in available:
            print(f"skipping {tier}: no artifacts", flush=True)
            results[tier] = None
            continue
        r = evaluate_tier(registry, tier, texts, labels)
        results[tier] = r
        print(f"{tier}: accuracy={r['accuracy']} macro_f1={r['macro_f1']}", flush=True)

    out_path = artifacts_dir / "pipeline_recheck.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
