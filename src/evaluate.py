"""Evaluate a trained SentinelDL model on the held-out test split.

    python -m src.evaluate

Reports two systems side by side:

  * "model only"    - the neural tagger alone (what the deep learning learned)
  * "model + rules" - the same model plus the validators in src/patterns.py

and writes reports/evaluation.md + reports/metrics.json.
"""

import json
from datetime import datetime, timezone

import numpy as np

from .config import (ENTITY_TYPES, META_PATH, MODEL_DIR, REPORT_DIR, TEST_PATH,
                     WEIGHTS_PATH, Config)
from .dataset import encode_dataset, load_jsonl
from .decode import allowed_transitions
from .inference import decode_batch
from .metrics import confusion_summary, format_table, prf
from .model import load_model
from .patterns import find_pattern_spans, merge_spans

BANNER = "SentinelDL - Sensitive Data Leakage Detection"


def main():
    if not WEIGHTS_PATH.exists():
        raise SystemExit("No trained model found. Run: python -m src.train")

    print(BANNER)
    model, meta = load_model(WEIGHTS_PATH, META_PATH)
    cfg = Config.from_dict(meta["config"])
    id2tag = meta["id2tag"]
    allowed = allowed_transitions(id2tag)

    records = load_jsonl(TEST_PATH)
    examples = encode_dataset(records, meta["char_vocab"], meta["word_vocab"],
                              meta["tag2id"], cfg.max_len)
    gold = [ex["spans"] for ex in examples]

    neural = decode_batch(model, examples, id2tag, allowed)
    hybrid = []
    for record, spans in zip(records, neural):
        hybrid.append(merge_spans(record["text"], spans, find_pattern_spans(record["text"])))

    neural_result = prf(gold, neural, ENTITY_TYPES)
    hybrid_result = prf(gold, hybrid, ENTITY_TYPES)
    confusion = confusion_summary(gold, hybrid, ENTITY_TYPES)

    print(f"test documents: {len(records)}\n")
    print(format_table(neural_result["per_type"], "MODEL ONLY (neural tagger)"))
    print(f"  micro P {neural_result['micro']['precision']:.4f}  "
          f"R {neural_result['micro']['recall']:.4f}  F1 {neural_result['micro']['f1']:.4f}  "
          f"macro F1 {neural_result['macro_f1']:.4f}\n")
    print(format_table(hybrid_result["per_type"], "MODEL + RULES (delivered system)"))
    print(f"  micro P {hybrid_result['micro']['precision']:.4f}  "
          f"R {hybrid_result['micro']['recall']:.4f}  F1 {hybrid_result['micro']['f1']:.4f}  "
          f"macro F1 {hybrid_result['macro_f1']:.4f}\n")

    print("confusion summary (gold -> predicted, largest overlap):")
    for key, count in sorted(confusion["counts"].items(), key=lambda kv: -kv[1]):
        if count:
            print(f"  {key:<28} {count}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_documents": len(records),
        "model_only": neural_result,
        "model_plus_rules": hybrid_result,
        "confusion": confusion,
        "n_parameters": meta.get("n_parameters"),
        "best_epoch": meta.get("best_epoch"),
        "training_seconds": meta.get("training_seconds"),
    }
    with open(REPORT_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    write_markdown(payload, meta)
    print(f"\nwrote {REPORT_DIR / 'metrics.json'} and {REPORT_DIR / 'evaluation.md'}")
    return payload


def _table_rows(rows):
    lines = ["| Entity | Precision | Recall | F1 | TP | FP | FN | Gold |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(f"| {row['type']} | {row['precision']:.3f} | {row['recall']:.3f} | "
                     f"{row['f1']:.3f} | {row['tp']} | {row['fp']} | {row['fn']} | {row['support']} |")
    return "\n".join(lines)


def write_markdown(payload, meta):
    neural = payload["model_only"]
    hybrid = payload["model_plus_rules"]
    lines = [
        "# SentinelDL evaluation",
        "",
        f"Generated: {payload['generated_at']}",
        f"Test documents: {payload['test_documents']} (never seen during training)",
        f"Model: {payload['n_parameters']:,} parameters, best epoch {payload['best_epoch']}",
        "",
        "Exact-match scoring: a span counts only if the type and both character offsets match.",
        "",
        "## Model only (neural tagger)",
        "",
        _table_rows(neural["per_type"]),
        "",
        f"Micro P {neural['micro']['precision']:.4f} / R {neural['micro']['recall']:.4f} / "
        f"F1 {neural['micro']['f1']:.4f}; macro F1 {neural['macro_f1']:.4f}",
        "",
        "## Model + rules (delivered system)",
        "",
        _table_rows(hybrid["per_type"]),
        "",
        f"Micro P {hybrid['micro']['precision']:.4f} / R {hybrid['micro']['recall']:.4f} / "
        f"F1 {hybrid['micro']['f1']:.4f}; macro F1 {hybrid['macro_f1']:.4f}",
        "",
        "## Confusion summary",
        "",
        "| gold | predicted | count |",
        "|---|---|---|",
    ]
    for key, count in sorted(payload["confusion"]["counts"].items(), key=lambda kv: -kv[1]):
        gold, pred = key.split("->")
        lines.append(f"| {gold} | {pred} | {count} |")
    with open(REPORT_DIR / "evaluation.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
