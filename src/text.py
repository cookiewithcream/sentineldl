"""Text -> tensors: vocabularies, word tokenisation, per-character features.

The network sees three parallel views of the same string:

    char_ids  one integer per character           (character embedding)
    word_ids  the id of the whitespace word that  (word embedding, broadcast
              the character belongs to            to every char of the word)
    features  12 hand-crafted numeric flags       (cheap, always available)

The features are generic linguistic signals - case, digit runs, "am I right
after a cue word such as password:" - and never encode any specific value.
"""

import re
from collections import Counter

import numpy as np

PAD_ID = 0
UNK_ID = 1
NUM_ID = 2          # every all-digit word shares one id

N_FEATURES = 12

# A word is a run of letters, a run of digits, or a single other character.
WORD_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")

# Context words that usually introduce a sensitive value. They only shift the
# features; the network still has to learn what may follow them.
CUE_WORDS = {
    "name", "password", "pass", "passwd", "pwd", "passphrase", "secret",
    "card", "email", "mail", "phone", "mobile", "tel", "iban", "address",
    "key", "token", "id", "ip", "contact", "account", "holder", "customer",
    "signed", "by", "to", "cc", "bcc", "number", "no", "code", "username",
}


# --------------------------------------------------------------------------
# Vocabularies
# --------------------------------------------------------------------------
def tokenize(text):
    """Return [(start, end, token), ...] over the string."""
    return [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(text)]


def build_char_vocab(texts):
    chars = sorted({ch for text in texts for ch in text})
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for ch in chars:
        vocab[ch] = len(vocab)
    return vocab


def build_word_vocab(texts, min_count=2):
    counts = Counter()
    for text in texts:
        for _, _, tok in tokenize(text):
            if not tok.isdigit():
                counts[tok] += 1
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<num>": NUM_ID}
    for word, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if count >= min_count:
            vocab[word] = len(vocab)
    return vocab


def word_id(token, vocab):
    if token.isdigit():
        return NUM_ID
    return vocab.get(token, UNK_ID)


def encode_chars(text, char_vocab):
    return np.array([char_vocab.get(ch, UNK_ID) for ch in text], dtype=np.int64)


def encode_words(text, word_vocab):
    """One word id per character; whitespace keeps PAD."""
    ids = np.full(len(text), PAD_ID, dtype=np.int64)
    for start, end, tok in tokenize(text):
        ids[start:end] = word_id(tok, word_vocab)
    return ids


# --------------------------------------------------------------------------
# Per-character features
# --------------------------------------------------------------------------
def char_features(text):
    """(len(text), 12) float32 matrix.

    column 0 is_lower          6 token start
    column 1 is_upper          7 token length >= 6
    column 2 is_digit          8 inside a digit run of length >= 4
    column 3 is_space          9 previous word is a cue word
    column 4 is_punctuation   10 proper-noun shape (Capitalised, not sentence start)
    column 5 is_letter        11 delimiter character ( : @ = / )
    """
    n = len(text)
    feats = np.zeros((n, N_FEATURES), dtype=np.float32)
    if n == 0:
        return feats

    toks = tokenize(text)

    # token-level columns
    for k, (start, end, tok) in enumerate(toks):
        prev_tok = toks[k - 1][2].lower() if k > 0 else ""
        cue = 1.0 if prev_tok in CUE_WORDS else 0.0

        j = start - 1
        while j >= 0 and text[j] in " \t\n":
            j -= 1
        sentence_start = j < 0 or text[j] in ".!?:\n"
        proper = 1.0 if (tok[0].isalpha() and tok[0].isupper()
                         and not sentence_start and (end - start) > 2) else 0.0
        long_tok = 1.0 if (end - start) >= 6 else 0.0

        feats[start:end, 6] = 1.0
        feats[start:end, 7] = long_tok
        feats[start:end, 9] = cue
        feats[start:end, 10] = proper

    # character-level columns
    for i, ch in enumerate(text):
        feats[i, 0] = 1.0 if ch.islower() else 0.0
        feats[i, 1] = 1.0 if ch.isupper() else 0.0
        feats[i, 2] = 1.0 if ch.isdigit() else 0.0
        feats[i, 3] = 1.0 if ch.isspace() else 0.0
        feats[i, 4] = 1.0 if (not ch.isalnum() and not ch.isspace()) else 0.0
        feats[i, 5] = 1.0 if ch.isalpha() else 0.0
        feats[i, 11] = 1.0 if ch in ":@=/" else 0.0

    # digit runs
    i = 0
    while i < n:
        if text[i].isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            if j - i >= 4:
                feats[i:j, 8] = 1.0
            i = j
        else:
            i += 1

    return feats
