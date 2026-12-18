#!/usr/bin/env python3
"""SentinelDL - Sensitive Data Leakage Detection.

Entry point: detect sensitive data in a string or a text file.

    python detect.py --text "my mail is sara@example.com"
    python detect.py --file samples/sample_document.txt
    python detect.py --file doc.txt --json reports/doc.json --redacted reports/doc.redacted.txt
    python detect.py --text "..." --no-patterns     # neural model only

Prints the spans (type, offsets, confidence), the redacted text and a summary.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.predict import main  # noqa: E402

if __name__ == "__main__":
    main()
