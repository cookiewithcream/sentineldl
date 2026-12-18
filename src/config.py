"""Single place for every hyper-parameter and every path.

Keeping this in one file makes the project reproducible: the training run, the
evaluation run and the inference CLI all read the same numbers.
"""

from dataclasses import dataclass, asdict
from pathlib import Path

# --------------------------------------------------------------------------
# The entity inventory. Order matters: it defines the tag ids, so a saved
# model must always be loaded with the same list (it is stored in meta.json).
# --------------------------------------------------------------------------
ENTITY_TYPES = [
    "EMAIL",
    "PHONE",
    "CREDIT_CARD",
    "IBAN",
    "NATIONAL_ID",
    "IP",
    "API_KEY",
    "PASSWORD",
    "PERSON",
    "ADDRESS",
]

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so the project can be copied
# anywhere - e.g. into htdocs or a submission folder - and still run).
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SAMPLE_DIR = ROOT / "samples"

TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"

WEIGHTS_PATH = MODEL_DIR / "weights.npz"
META_PATH = MODEL_DIR / "meta.json"


@dataclass
class Config:
    """Architecture and optimiser settings (stored inside meta.json)."""

    seed: int = 42
    max_len: int = 224          # characters per training example
    emb_char: int = 32          # character embedding size
    emb_word: int = 32          # word embedding size
    n_features: int = 12        # hand-crafted per-character features
    conv_filters: int = 96      # 1-D convolution channels
    conv_kernel: int = 5        # convolution width in characters
    lstm_hidden: int = 64       # units per direction
    dense_hidden: int = 128
    dropout: float = 0.3
    batch_size: int = 32
    epochs: int = 12
    lr: float = 2e-3
    lr_decay: float = 0.4       # learning-rate multiplier every lr_decay_every epochs
    lr_decay_every: int = 4
    clip: float = 5.0           # global gradient-norm clip
    o_weight: float = 0.25      # loss weight of the background tag "O"
    word_min_count: int = 2     # words rarer than this become <unk>
    word_dropout: float = 0.15  # training-only: chance a word id becomes <unk>

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f: d[f] for f in cls.__dataclass_fields__ if f in d}
        return cls(**known)
