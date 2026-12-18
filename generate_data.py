#!/usr/bin/env python3
"""SentinelDL - Sensitive Data Leakage Detection.

Entry point: build the synthetic corpus.

    python generate_data.py
    python generate_data.py --n-train 4000 --n-val 800 --n-test 800 --seed 42

Writes data/train.jsonl, data/val.jsonl and data/test.jsonl.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.generate import main  # noqa: E402

if __name__ == "__main__":
    main()
