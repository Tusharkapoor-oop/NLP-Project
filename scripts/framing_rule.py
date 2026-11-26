"""Measure the Business/Sci-Tech framing override, before and after.

Two datasets, because the defect shows up in different sizes on each:

* in-domain -- AG News test rows the model was tuned on (sample 1000, seed 42,
  the same slice ``scripts/evaluate.py`` uses), where the bias is small because
  the labels themselves carry it;
* out-of-distribution -- the human-adjudicated 2026 Guardian set
  (``artifacts/adjudication_ood.jsonl``), where the bias is the reason the
  labels disagree. Truth is the adjudicated label; ``EXCLUDE`` rows are skipped.

Each tier is run **once**; the "before" pass uses the raw artifact
probabilities and the "after" pass feeds the same array through
:func:`newsclass.framing.adjust`, which is exactly what ``predict_proba`` does
in production. So the two columns differ only by the rule, never by inference.

Usage:
    python scripts/framing_rule.py              # measure and write the report
    python scripts/framing_rule.py --fit        # sweep the rule constants on val
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_DATASETS_CACHE", str(PROJECT_ROOT / ".hf_cache" / "datasets"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support  # noqa: E402

from newsclass import framing  # noqa: E402
from newsclass.config import env_artifacts_dir  # noqa: E402
from newsclass.registry import ModelRegistry  # noqa: E402
from newsclass.train import LABEL_NAMES, load_split  # noqa: E402

LABELS = list(LABEL_NAMES)


def score(truth: list[int], predicted: np.ndarray) -> dict:
    """Accuracy, macro-F1 and per-class detail for one prediction column."""
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(range(len(LABELS))), zero_division=0
    )
    confusion = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for want, got in zip(truth, predicted, strict=True):
        confusion[want, got] += 1
    return {
        "accuracy": round(float(accuracy_score(truth, predicted)), 4),
        "macro_f1": round(float(f1_score(truth, predicted, average="macro")), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
                "predicted": int(confusion[:, i].sum()),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion": confusion.tolist(),
    }


def transitions(before: np.ndarray, after: np.ndarray) -> dict:
    """Which labels moved, and in which direction."""
    moved = Counter(
        f"{LABELS[int(b)]}->{LABELS[int(a)]}" for b, a in zip(before, after, strict=True) if b != a
    )
    return dict(sorted(moved.items()))


def raw_probabilities(model, texts: list[str]) -> np.ndarray:
    """Artifact probabilities with the rule forced off, so before/after share one pass."""
    framing.set_enabled(False)
    try:
        return model.predict_proba(texts)
    finally:
        framing.set_enabled(None)


def compare(model, texts: list[str], truth: list[int]) -> dict:
    """Run one tier once and score it with the rule off and on."""
    raw = raw_probabilities(model, texts)
    before = raw.argmax(axis=1)
    adjusted, fired = framing.adjust(raw, texts, LABELS)
    after = adjusted.argmax(axis=1)
    return {
        "n": len(texts),
        "before": score(truth, before),
        "after": score(truth, after),
        "changed": int(fired.sum()),
        "transitions": transitions(before, after),
    }


def load_ood(max_rows: int | None = None) -> tuple[list[str], list[int], list[int], list[str]]:
    """Adjudicated Guardian rows: (texts, label ids, sections, notes)."""
    path = env_artifacts_dir() / "adjudication_ood.jsonl"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the OOD evaluation/adjudication first")
    texts, truth, sections = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        label = str(row.get("adjudicated") or "").strip()
        if label not in LABELS:
            continue  # EXCLUDE and anything unmapped
        texts.append(row["text"])
        truth.append(LABELS.index(label))
        sections.append(str(row.get("section") or ""))
        if max_rows and len(texts) >= max_rows:
            break
    return texts, truth, [LABELS.index(s) if s in LABELS else -1 for s in sections], sections


def fit_table(sample: int, seed: int) -> None:
    """Sweep the rule's two constants on the validation split, never the test set."""
    _, val_df, _ = load_split()
    if sample and sample < len(val_df):
        val_df = val_df.sample(n=sample, random_state=seed).reset_index(drop=True)
    texts = val_df["text"].tolist()
    truth = val_df["label"].tolist()

    model = ModelRegistry(env_artifacts_dir()).get("gold")
    raw = raw_probabilities(model, texts)
    base = raw.argmax(axis=1)
    print(f"validation split: n={len(texts)} (seed {seed})")
    print(
        f"baseline        : acc={accuracy_score(truth, base):.4f} "
        f"macro-F1={f1_score(truth, base, average='macro'):.4f}"
    )
    print(f"{'min_fin':>8} {'metric':>7} {'changed':>8} {'acc':>7} {'macroF1':>8}  transitions")
    for require_metric in (True, False):
        for min_finance in (1, 2, 3):
            adjusted, fired = framing.adjust(
                raw,
                texts,
                LABELS,
                min_finance=min_finance,
                require_metric=require_metric,
            )
            predicted = adjusted.argmax(axis=1)
            moved = transitions(base, predicted)
            print(
                f"{min_finance:>8} {str(require_metric):>7} {int(fired.sum()):>8} "
                f"{accuracy_score(truth, predicted):>7.4f} "
                f"{f1_score(truth, predicted, average='macro'):>8.4f}  {moved}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", action="append", help="tier to measure (repeatable)")
    parser.add_argument("--sample", type=int, default=1000, help="in-domain rows (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit", action="store_true", help="sweep constants on the val split")
    parser.add_argument("--fit-sample", type=int, default=1000)
    parser.add_argument("--fit-seed", type=int, default=13)
    parser.add_argument("--out", type=Path, default=env_artifacts_dir() / "framing_report.json")
    args = parser.parse_args()

    if args.fit:
        fit_table(args.fit_sample, args.fit_seed)
        return 0

    registry = ModelRegistry(env_artifacts_dir())
    tiers = args.tier or [t for t in ("bronze", "silver", "gold") if registry.get(t).ready]

    _, _, test_df = load_split()
    if args.sample and args.sample < len(test_df):
        test_df = test_df.sample(n=args.sample, random_state=args.seed).reset_index(drop=True)
    in_texts = test_df["text"].tolist()
    in_truth = test_df["label"].tolist()

    ood_texts, ood_truth, ood_sections, _ = load_ood()

    report = {
        "rule": {
            "min_finance_cues": framing.MIN_FINANCE_CUES,
            "require_metric": True,
            "env_flag": framing.ENV_FLAG,
            "wired_into_serving": False,
            "enabled_by_default": framing.enabled(),
            "note": (
                "adjust() is only applied when a caller invokes it; predict_proba "
                "does not call it. Measured net-negative, so it is not wired in."
            ),
        },
        "in_domain": {"source": "AG News test split", "n": len(in_texts)},
        "ood": {"source": "artifacts/adjudication_ood.jsonl (adjudicated)", "n": len(ood_texts)},
        "tiers": {},
    }

    for tier in tiers:
        model = registry.get(tier)
        if not model.ready:
            continue
        entry = {
            "in_domain": compare(model, in_texts, in_truth),
            "ood": compare(model, ood_texts, ood_truth),
        }
        section_hits = sum(
            1
            for want, got in zip(
                ood_sections, raw_probabilities(model, ood_texts).argmax(axis=1), strict=True
            )
            if want >= 0 and want == got
        )
        entry["ood"]["section_agreement_before"] = round(section_hits / max(1, len(ood_texts)), 4)
        report["tiers"][tier] = entry
        print(f"\n[{tier}]")
        for name in ("in_domain", "ood"):
            block = entry[name]
            print(
                f"  {name:<10} n={block['n']:<5} "
                f"acc {block['before']['accuracy']:.4f} -> {block['after']['accuracy']:.4f}  "
                f"macroF1 {block['before']['macro_f1']:.4f} -> {block['after']['macro_f1']:.4f}  "
                f"changed={block['changed']} {block['transitions']}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
