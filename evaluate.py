#!/usr/bin/env python3
"""SentinelDL - Sensitive Data Leakage Detection.

Entry point: evaluate the trained model on the held-out test split.

    python evaluate.py

Writes reports/metrics.json and reports/evaluation.md.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
