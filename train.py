#!/usr/bin/env python3
"""SentinelDL - Sensitive Data Leakage Detection.

Entry point: train the character+word CNN-BiLSTM tagger.

    python train.py
    python train.py --epochs 12 --batch-size 32 --lr 0.002 --seed 42

Reads data/train.jsonl + data/val.jsonl, writes models/weights.npz,
models/meta.json and reports/training_log.csv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.train import main  # noqa: E402

if __name__ == "__main__":
    main()
