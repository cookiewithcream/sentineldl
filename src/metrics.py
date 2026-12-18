"""Scoring: per-entity precision / recall / F1 and a confusion summary.

A prediction counts as correct only when the entity type *and* both character
offsets match the gold span exactly. That is the strict (exact-match) protocol
used in named-entity-recognition papers, and it is what makes the numbers in
the README meaningful rather than flattering.
"""

from collections import defaultdict


def _keys(spans):
    return {(int(s["start"]), int(s["end"]), s["type"]) for s in spans}


def prf(gold_docs, pred_docs, entity_types):
    """gold_docs: [[(start, end, type)]]   pred_docs: [[{start,end,type}]]"""
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for gold, pred in zip(gold_docs, pred_docs):
        gold_keys = {(int(s), int(e), t) for s, e, t in gold}
        pred_keys = _keys(pred)
        for key in gold_keys & pred_keys:
            tp[key[2]] += 1
        for key in pred_keys - gold_keys:
            fp[key[2]] += 1
        for key in gold_keys - pred_keys:
            fn[key[2]] += 1

    rows = []
    for etype in entity_types:
        t, p, f = tp[etype], fp[etype], fn[etype]
        precision = t / (t + p) if t + p else 0.0
        recall = t / (t + f) if t + f else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"type": etype, "tp": t, "fp": p, "fn": f, "support": t + f,
                     "precision": precision, "recall": recall, "f1": f1})

    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0

    with_support = [r for r in rows if r["support"] > 0]
    macro_f1 = sum(r["f1"] for r in with_support) / len(with_support) if with_support else 0.0

    return {
        "per_type": rows,
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1,
                  "tp": total_tp, "fp": total_fp, "fn": total_fn},
        "macro_f1": macro_f1,
    }


def confusion_summary(gold_docs, pred_docs, entity_types):
    """Where the errors go.

    Each gold span is matched to the predicted span with the largest character
    overlap; the pair (gold type, predicted type) is counted. A gold span with
    no overlap at all is counted as MISSED, and a prediction that matches no
    gold span as SPURIOUS.
    """
    matrix = defaultdict(int)
    labels = entity_types + ["MISSED", "SPURIOUS"]

    for gold, pred in zip(gold_docs, pred_docs):
        used = set()
        for g_start, g_end, g_type in gold:
            best_index, best_overlap = None, 0
            for index, span in enumerate(pred):
                overlap = min(g_end, span["end"]) - max(g_start, span["start"])
                if overlap > best_overlap:
                    best_index, best_overlap = index, overlap
            if best_index is None:
                matrix[(g_type, "MISSED")] += 1
            else:
                used.add(best_index)
                matrix[(g_type, pred[best_index]["type"])] += 1
        for index, span in enumerate(pred):
            if index not in used:
                matrix[("SPURIOUS", span["type"])] += 1

    return {"labels": labels, "counts": {f"{g}->{p}": c for (g, p), c in sorted(matrix.items())}}


def format_table(rows, title=""):
    lines = []
    if title:
        lines.append(title)
    lines.append(f"{'entity':<14}{'P':>7}{'R':>7}{'F1':>7}{'TP':>6}{'FP':>6}{'FN':>6}{'gold':>6}")
    lines.append("-" * 59)
    for row in rows:
        lines.append(f"{row['type']:<14}{row['precision']:>7.3f}{row['recall']:>7.3f}"
                     f"{row['f1']:>7.3f}{row['tp']:>6d}{row['fp']:>6d}{row['fn']:>6d}"
                     f"{row['support']:>6d}")
    return "\n".join(lines)
