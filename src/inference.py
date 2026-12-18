"""Inference: one object that turns raw text into spans, with or without the
pattern layer, plus the redaction helper.

``Detector`` is used by the CLI, by the demo and by the evaluation script, so
training-time validation and user-facing inference run exactly the same code.
"""

import numpy as np

from .config import META_PATH, MODEL_DIR, WEIGHTS_PATH, Config
from .dataset import encode_record
from .decode import allowed_transitions, spans_with_confidence, viterbi
from .model import load_model
from .patterns import find_pattern_spans, merge_spans


def decode_batch(model, examples, id2tag, allowed, batch_size=64):
    """Run the network over encoded examples and decode spans for each one."""
    results = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        length = max(1, max(len(ex["text"]) for ex in chunk))
        char_ids = np.zeros((len(chunk), length), dtype=np.int64)
        word_ids = np.zeros((len(chunk), length), dtype=np.int64)
        feats = np.zeros((len(chunk), length, model.cfg.n_features), dtype=np.float32)
        for i, ex in enumerate(chunk):
            n = len(ex["text"])
            char_ids[i, :n] = ex["char_ids"]
            word_ids[i, :n] = ex["word_ids"]
            feats[i, :n] = ex["feats"]
        probs = model.predict_proba(char_ids, word_ids, feats)
        for i, ex in enumerate(chunk):
            n = len(ex["text"])
            seq = np.maximum(probs[i, :n], 1e-12)
            tags = viterbi(np.log(seq), allowed, id2tag)
            results.append(spans_with_confidence(tags, probs[i, :n], id2tag))
    return results


def chunk_text(text, max_len):
    """Split a long document into overlapping windows so nothing is cut off."""
    if len(text) <= max_len:
        return [(0, text)]
    step = max(1, max_len // 2)
    chunks = []
    index = 0
    while index < len(text):
        chunks.append((index, text[index:index + max_len]))
        if index + max_len >= len(text):
            break
        index += step
    return chunks


def _dedupe(spans):
    """Overlapping windows produce duplicates: keep the longest, then the most
    confident, and drop anything that overlaps an accepted span."""
    ordered = sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"]), -s["confidence"]))
    accepted = []
    for span in ordered:
        clash = any(min(span["end"], a["end"]) - max(span["start"], a["start"]) > 0
                    for a in accepted)
        if not clash:
            accepted.append(span)
    return accepted


class Detector:
    """Loads a trained SentinelDL model and detects sensitive spans."""

    def __init__(self, model, meta, use_patterns=True):
        self.model = model
        self.meta = meta
        self.use_patterns = use_patterns
        self.cfg = Config.from_dict(meta["config"])
        self.char_vocab = meta["char_vocab"]
        self.word_vocab = meta["word_vocab"]
        self.tag2id = meta["tag2id"]
        self.id2tag = meta["id2tag"]
        self.allowed = allowed_transitions(self.id2tag)

    @classmethod
    def from_disk(cls, model_dir=MODEL_DIR, use_patterns=True):
        weights = model_dir / "weights.npz" if hasattr(model_dir, "joinpath") else WEIGHTS_PATH
        meta_path = model_dir / "meta.json" if hasattr(model_dir, "joinpath") else META_PATH
        model, meta = load_model(weights, meta_path)
        return cls(model, meta, use_patterns=use_patterns)

    # ------------------------------------------------------------------
    def neural_spans(self, text):
        spans = []
        for offset, chunk in chunk_text(text, self.cfg.max_len):
            example = encode_record({"text": chunk, "spans": []}, self.char_vocab,
                                    self.word_vocab, self.tag2id, self.cfg.max_len)
            decoded = decode_batch(self.model, [example], self.id2tag, self.allowed)[0]
            for span in decoded:
                span["start"] += offset
                span["end"] += offset
                spans.append(span)
        return _dedupe(spans)

    def predict(self, text):
        """Return the detection report for one string."""
        spans = self.neural_spans(text)
        if self.use_patterns:
            spans = merge_spans(text, spans, find_pattern_spans(text))
        for span in spans:
            span["text"] = text[span["start"]:span["end"]]
        by_type = {}
        for span in spans:
            by_type[span["type"]] = by_type.get(span["type"], 0) + 1
        return {
            "text": text,
            "n_spans": len(spans),
            "spans": spans,
            "by_type": dict(sorted(by_type.items())),
            "redacted": redact(text, spans),
            "mode": "model+patterns" if self.use_patterns else "model only",
        }


def redact(text, spans):
    """Replace every detected span with ``[TYPE]``, right to left."""
    out = text
    for span in sorted(spans, key=lambda s: s["start"], reverse=True):
        out = out[:span["start"]] + f"[{span['type']}]" + out[span["end"]:]
    return out
