"""Command-line inference for SentinelDL.

    python -m src.predict --text "mail me at sara@example.com"
    python -m src.predict --file samples/sample_document.txt
    python -m src.predict --file doc.txt --json out.json --redacted out.txt
    python -m src.predict --text "..." --no-patterns     # neural model only

Output: the detected spans with type, offsets and confidence, the redacted
text, and optionally a JSON report.
"""

import argparse
import json
import sys

from .config import MODEL_DIR, WEIGHTS_PATH

BANNER = "SentinelDL - Sensitive Data Leakage Detection"


def render(report):
    lines = [BANNER, "=" * 60,
             f"mode: {report['mode']}   spans: {report['n_spans']}"]
    if report["n_spans"]:
        lines.append("")
        lines.append(f"{'type':<12}{'start':>6}{'end':>6}{'conf':>7}  value")
        lines.append("-" * 60)
        for span in report["spans"]:
            value = span["text"].replace("\n", " ")
            if len(value) > 34:
                value = value[:31] + "..."
            lines.append(f"{span['type']:<12}{span['start']:>6}{span['end']:>6}"
                         f"{span['confidence']:>7.2f}  {value}")
    lines.append("")
    lines.append("by type: " + (", ".join(f"{k}={v}" for k, v in report["by_type"].items()) or "none"))
    lines.append("")
    lines.append("--- redacted text " + "-" * 43)
    lines.append(report["redacted"])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Detect sensitive data in text.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="text to analyse")
    source.add_argument("--file", help="path to a UTF-8 text file")
    parser.add_argument("--json", dest="json_out", help="write the full report as JSON")
    parser.add_argument("--redacted", dest="redacted_out", help="write the redacted text")
    parser.add_argument("--no-patterns", action="store_true",
                        help="use the neural model alone, without the rule layer")
    parser.add_argument("--quiet", action="store_true", help="only write the output files")
    args = parser.parse_args(argv)

    if not WEIGHTS_PATH.exists():
        raise SystemExit("No trained model found. Run: python -m src.train")

    from .inference import Detector

    detector = Detector.from_disk(MODEL_DIR, use_patterns=not args.no_patterns)

    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = args.text

    report = detector.predict(text)
    report["source"] = args.file or "<text>"

    if not args.quiet:
        print(render(report))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        if not args.quiet:
            print(f"\nwrote {args.json_out}")
    if args.redacted_out:
        with open(args.redacted_out, "w", encoding="utf-8") as fh:
            fh.write(report["redacted"])
        if not args.quiet:
            print(f"wrote {args.redacted_out}")
    return report


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
