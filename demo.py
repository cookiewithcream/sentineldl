#!/usr/bin/env python3
"""SentinelDL - Sensitive Data Leakage Detection.

Entry point: build the self-contained HTML demo report.

    python demo.py
    python demo.py --file samples/sample_document.txt --out reports/demo.html
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.demo import main  # noqa: E402

if __name__ == "__main__":
    main()
