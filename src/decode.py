"""BIO tagging: tag vocabulary, constrained Viterbi decoding, span extraction.

The model emits one score per character per tag. Turning scores into spans is
a decoding problem:

  * a plain arg-max per character produces illegal sequences such as
    ``I-EMAIL`` with no ``B-EMAIL`` before it;
  * so we run Viterbi over a *constrained* transition matrix that only allows
    the BIO grammar (O -> O|B-X, B-X -> I-X|O|B-Y, I-X -> I-X|O|B-Y).

The transitions are fixed rather than learned - a design choice that keeps the
model simple and fully explainable, at the cost of a small amount of
flexibility that a full CRF would have.
"""

import numpy as np

NEG_INF = -1e9


def build_tag_vocab(entity_types):
    """['O', 'B-EMAIL', 'I-EMAIL', 'B-PHONE', ...] with O fixed at id 0."""
    id2tag = ["O"]
    for etype in entity_types:
        id2tag.append(f"B-{etype}")
        id2tag.append(f"I-{etype}")
    tag2id = {tag: i for i, tag in enumerate(id2tag)}
    return tag2id, id2tag


def _transition_ok(prev, cur):
    if cur == "O":
        return True
    kind, etype = cur.split("-", 1)
    if prev == "O":
        return kind == "B"
    prev_kind, prev_type = prev.split("-", 1)
    if kind == "I":
        return prev_type == etype          # I-X only after B-X / I-X
    return prev_type != etype              # a new B-X cannot follow X directly


def allowed_transitions(id2tag):
    n = len(id2tag)
    allowed = np.zeros((n, n), dtype=bool)
    for i, prev in enumerate(id2tag):
        for j, cur in enumerate(id2tag):
            allowed[i, j] = _transition_ok(prev, cur)
    return allowed


def viterbi(log_probs, allowed, id2tag):
    """Best legal tag path for one sequence. log_probs: (T, C)."""
    T, C = log_probs.shape
    if T == 0:
        return []

    mask = np.where(allowed, 0.0, NEG_INF)

    score = log_probs[0].copy()
    for c, tag in enumerate(id2tag):
        if tag.startswith("I-"):
            score[c] = NEG_INF                # a sentence cannot start with I-

    back = np.zeros((T, C), dtype=np.int32)
    for t in range(1, T):
        cand = score[:, None] + mask          # (prev, cur)
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0) + log_probs[t]

    tags = [int(score.argmax())]
    for t in range(T - 1, 0, -1):
        tags.append(int(back[t, tags[-1]]))
    tags.reverse()
    return tags


def tags_to_spans(tags, id2tag):
    """[tag ids] -> [(start, end, entity_type)] with end exclusive."""
    spans = []
    current = None
    for i, tag_id in enumerate(tags):
        tag = id2tag[tag_id]
        if tag == "O":
            if current:
                spans.append(tuple(current))
                current = None
            continue
        kind, etype = tag.split("-", 1)
        if kind == "B":
            if current:
                spans.append(tuple(current))
            current = [i, i + 1, etype]
        else:                                  # I-
            if current and current[2] == etype:
                current[1] = i + 1
            else:                              # orphan I- starts a span anyway
                if current:
                    spans.append(tuple(current))
                current = [i, i + 1, etype]
    if current:
        spans.append(tuple(current))
    return spans


def spans_with_confidence(tags, probs, id2tag):
    """Attach a confidence = mean probability of the chosen tag over the span."""
    out = []
    for start, end, etype in tags_to_spans(tags, id2tag):
        conf = float(np.mean([probs[i, tags[i]] for i in range(start, end)]))
        out.append({"start": int(start), "end": int(end), "type": etype,
                    "confidence": round(conf, 4)})
    return out
