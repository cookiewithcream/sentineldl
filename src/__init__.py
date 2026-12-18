"""Sensitive data leakage detector - a from-scratch deep learning project.

The package is deliberately small and dependency-free (NumPy only):

    src/nn.py        layers with hand-written forward/backward passes + Adam
    src/model.py     the character+word CNN-BiLSTM tagger
    src/text.py      vocabularies, tokeniser, per-character features
    src/data/        the synthetic corpus generator (templates + validators)
    src/dataset.py   JSONL loading, BIO tagging, batch padding
    src/decode.py    constrained Viterbi over BIO tags, span extraction
    src/patterns.py  high-precision validators (Luhn, IBAN mod-97, regexes)
    src/metrics.py   per-entity precision / recall / F1, confusion summary
    src/train.py     training loop
    src/evaluate.py  held-out evaluation
    src/predict.py   command line inference + redaction
    src/demo.py      self-contained HTML report
"""

__version__ = "1.0.0"
