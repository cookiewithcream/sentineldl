"""Dataset handling: JSONL on disk, padded numpy batches in memory.

A record on disk is one line of JSON:

    {"text": "...", "spans": [[start, end, "EMAIL"], ...]}

Character-level BIO tags are derived from the spans at load time, so the
label file stays human readable and a span is a span, not 30 tag decisions.
"""

import json

import numpy as np

from .config import Config
from .text import (PAD_ID, UNK_ID, build_char_vocab, build_word_vocab,
                   char_features, encode_chars, encode_words)


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def tags_for(text_len, spans, tag2id, max_len):
    """BIO tag ids for one string; padding positions get -1."""
    tags = np.zeros(max_len, dtype=np.int64)          # O is id 0
    for start, end, etype in spans:
        start = max(0, int(start))
        end = min(int(end), max_len)
        if start >= end:
            continue
        tags[start] = tag2id[f"B-{etype}"]
        if end > start + 1:
            tags[start + 1:end] = tag2id[f"I-{etype}"]
    return tags


def encode_record(rec, char_vocab, word_vocab, tag2id, max_len):
    text = rec["text"][:max_len]
    spans = [(s, e, t) for s, e, t in rec["spans"] if s < max_len]
    return {
        "text": text,
        "spans": spans,
        "char_ids": encode_chars(text, char_vocab),
        "word_ids": encode_words(text, word_vocab),
        "feats": char_features(text),
        "tags": tags_for(len(text), spans, tag2id, max_len),
    }


def encode_dataset(records, char_vocab, word_vocab, tag2id, max_len):
    return [encode_record(r, char_vocab, word_vocab, tag2id, max_len) for r in records]


def make_batch(examples, max_len, word_dropout=0.0, rng=None):
    """Right-pad a list of encoded examples into arrays of shape (B, T, ...).

    ``word_dropout`` replaces a random share of the word ids with <unk> during
    training. It stops the network from leaning on a memorised word embedding
    for a name it has seen, and forces it to use the character evidence, which
    is what generalises to names it has never seen.
    """
    B = len(examples)
    T = min(max_len, max(1, max(len(ex["text"]) for ex in examples)))
    char_ids = np.zeros((B, T), dtype=np.int64)
    word_ids = np.zeros((B, T), dtype=np.int64)
    feats = np.zeros((B, T, Config().n_features), dtype=np.float32)
    tags = np.full((B, T), -1, dtype=np.int64)
    for i, ex in enumerate(examples):
        n = len(ex["text"])
        char_ids[i, :n] = ex["char_ids"]
        word_ids[i, :n] = ex["word_ids"]
        feats[i, :n] = ex["feats"]
        tags[i, :n] = ex["tags"][:n]
    if word_dropout > 0 and rng is not None:
        drop = (rng.random(word_ids.shape) < word_dropout) & (word_ids != PAD_ID)
        word_ids[drop] = UNK_ID
    return {"char_ids": char_ids, "word_ids": word_ids, "feats": feats, "tags": tags}


def build_vocabs(train_records, min_count):
    texts = [r["text"] for r in train_records]
    return build_char_vocab(texts), build_word_vocab(texts, min_count)
