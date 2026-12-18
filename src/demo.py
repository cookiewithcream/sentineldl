"""Build a self-contained HTML report - the demo she can show in class.

    python -m src.demo --file samples/sample_document.txt --out reports/demo.html

The file it writes has no external CSS, no JavaScript and no network calls: it
opens straight from disk in any browser, which is exactly what a lab machine
needs.
"""

import argparse
import html
import json
from datetime import datetime

from .config import MODEL_DIR, META_PATH, REPORT_DIR, SAMPLE_DIR, WEIGHTS_PATH

BANNER = "SentinelDL"
SUBTITLE = "Sensitive Data Leakage Detection"

COLORS = {
    "EMAIL": "#2f6fed", "PHONE": "#0f9d58", "CREDIT_CARD": "#c62828",
    "IBAN": "#6a1b9a", "NATIONAL_ID": "#ef6c00", "IP": "#00838f",
    "API_KEY": "#ad1457", "PASSWORD": "#5d4037", "PERSON": "#1565c0",
    "ADDRESS": "#827717",
}


def _cls(etype):
    return "t-" + etype.lower().replace("_", "-")


def highlight(text, spans):
    """Wrap every detected span in a coloured <mark>."""
    pieces, cursor = [], 0
    for span in sorted(spans, key=lambda s: s["start"]):
        if span["start"] < cursor:
            continue
        pieces.append(html.escape(text[cursor:span["start"]]))
        value = html.escape(text[span["start"]:span["end"]])
        pieces.append(
            f'<mark class="{_cls(span["type"])}" '
            f'title="{span["type"]} · confidence {span["confidence"]:.2f}">{value}</mark>'
        )
        cursor = span["end"]
    pieces.append(html.escape(text[cursor:]))
    return "".join(pieces)


def _style():
    rules = "\n".join(
        f"mark.{_cls(name)} {{ background: {color}22; border-bottom: 2px solid {color}; color: #111; }}"
        for name, color in COLORS.items()
    )
    return f"""
    :root {{ --ink:#12161c; --muted:#5b6674; --line:#e3e7ee; --bg:#f6f8fb; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; background:var(--bg); color:var(--ink);
           font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
           line-height:1.55; }}
    header {{ background:#0f1b2d; color:#fff; padding:30px 32px 56px; }}
    header .kicker {{ font-size:12px; letter-spacing:.16em; text-transform:uppercase;
                      color:#8fb3ff; }}
    header h1 {{ margin:6px 0 4px; font-size:26px; font-weight:650; }}
    header p {{ margin:0; color:#b9c6d8; font-size:14px; }}
    main {{ max-width:1080px; margin:0 auto; padding:24px 20px 60px; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
              gap:12px; margin:-38px 0 24px; }}
    .card {{ background:#fff; border:1px solid var(--line); border-radius:10px;
             padding:14px 16px; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
    .card .label {{ font-size:11px; letter-spacing:.08em; text-transform:uppercase;
                    color:var(--muted); }}
    .card .value {{ font-size:22px; font-weight:650; margin-top:2px; }}
    section {{ background:#fff; border:1px solid var(--line); border-radius:10px;
               padding:20px 22px; margin-bottom:18px; }}
    h2 {{ font-size:15px; letter-spacing:.02em; margin:0 0 12px; }}
    .doc {{ white-space:pre-wrap; font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
            font-size:13px; line-height:1.75; }}
    .legend {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:14px; font-size:12px;
               color:var(--muted); }}
    .legend span {{ display:inline-flex; align-items:center; gap:6px; }}
    .legend i {{ width:10px; height:10px; border-radius:2px; display:inline-block; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid var(--line); }}
    th {{ font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); }}
    td.num {{ font-variant-numeric:tabular-nums; }}
    code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12.5px; }}
    .bar {{ height:6px; background:#eef1f6; border-radius:3px; overflow:hidden; }}
    .bar > div {{ height:100%; background:#2f6fed; }}
    footer {{ text-align:center; color:var(--muted); font-size:12px; padding:10px 0 0; }}
    """


def build_html(report, source_name, metrics=None, meta=None):
    spans = report["spans"]
    by_type = report["by_type"]
    counts = "".join(
        f"<tr><td><code>{html.escape(name)}</code></td>"
        f"<td class='num'>{count}</td></tr>"
        for name, count in sorted(by_type.items(), key=lambda kv: -kv[1])
    ) or "<tr><td colspan='2'>no spans detected</td></tr>"

    rows = "".join(
        f"<tr><td><code>{span['type']}</code></td>"
        f"<td class='num'>{span['start']}</td><td class='num'>{span['end']}</td>"
        f"<td class='num'>{span['confidence']:.2f}</td>"
        f"<td>{html.escape(span['text'][:70])}</td></tr>"
        for span in spans
    ) or "<tr><td colspan='5'>no spans detected</td></tr>"

    legend = "".join(
        f"<span><i style='background:{COLORS.get(name, '#888')}'></i>{html.escape(name)}</span>"
        for name in by_type
    )

    metrics_html = ""
    if metrics:
        hybrid = metrics.get("model_plus_rules", {}).get("per_type", [])
        body = "".join(
            f"<tr><td><code>{row['type']}</code></td>"
            f"<td class='num'>{row['precision']:.3f}</td>"
            f"<td class='num'>{row['recall']:.3f}</td>"
            f"<td class='num'>{row['f1']:.3f}</td>"
            f"<td><div class='bar'><div style='width:{row['f1'] * 100:.0f}%'></div></div></td></tr>"
            for row in hybrid
        )
        micro = metrics.get("model_plus_rules", {}).get("micro", {})
        metrics_html = f"""
        <section>
          <h2>Held-out test performance (exact span match)</h2>
          <table>
            <thead><tr><th>Entity</th><th>Precision</th><th>Recall</th><th>F1</th><th></th></tr></thead>
            <tbody>{body}</tbody>
          </table>
          <p style="color:var(--muted);font-size:12.5px;margin:10px 0 0">
            Micro precision {micro.get('precision', 0):.3f}, recall {micro.get('recall', 0):.3f},
            F1 {micro.get('f1', 0):.3f} over {metrics.get('test_documents', 0)} documents
            the model never saw during training.
          </p>
        </section>"""

    params = f"{meta.get('n_parameters', 0):,}" if meta else "n/a"
    redacted = html.escape(report["redacted"])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{BANNER} · {SUBTITLE}</title>
<style>{_style()}</style>
</head>
<body>
<header>
  <div class="kicker">{SUBTITLE}</div>
  <h1>{BANNER}</h1>
  <p>Deep-learning detection of sensitive data in free text &middot; report generated
     {datetime.now().strftime('%d %b %Y, %H:%M')}</p>
</header>
<main>
  <div class="cards">
    <div class="card"><div class="label">spans found</div><div class="value">{report['n_spans']}</div></div>
    <div class="card"><div class="label">entity types</div><div class="value">{len(by_type)}</div></div>
    <div class="card"><div class="label">characters scanned</div><div class="value">{len(report['text']):,}</div></div>
    <div class="card"><div class="label">model parameters</div><div class="value">{params}</div></div>
  </div>

  <section>
    <h2>Source document &mdash; {html.escape(source_name)}</h2>
    <div class="doc">{highlight(report['text'], spans)}</div>
    <div class="legend">{legend}</div>
  </section>

  <section>
    <h2>Detected spans</h2>
    <table>
      <thead><tr><th>Type</th><th>Start</th><th>End</th><th>Confidence</th><th>Value</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Redacted output</h2>
    <div class="doc">{redacted}</div>
  </section>

  <section>
    <h2>Spans by type</h2>
    <table><tbody>{counts}</tbody></table>
  </section>
  {metrics_html}
  <footer>Generated locally by SentinelDL &middot; detection mode: {report['mode']}</footer>
</main>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the SentinelDL HTML demo report.")
    parser.add_argument("--file", default=str(SAMPLE_DIR / "sample_document.txt"))
    parser.add_argument("--out", default=str(REPORT_DIR / "demo.html"))
    args = parser.parse_args(argv)

    if not WEIGHTS_PATH.exists():
        raise SystemExit("No trained model found. Run: python -m src.train")

    from .inference import Detector

    detector = Detector.from_disk(MODEL_DIR)
    with open(args.file, encoding="utf-8") as fh:
        text = fh.read()
    report = detector.predict(text)

    metrics = None
    metrics_path = REPORT_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as fh:
            metrics = json.load(fh)

    meta = None
    if META_PATH.exists():
        with open(META_PATH, encoding="utf-8") as fh:
            meta = json.load(fh)

    page = build_html(report, args.file.split("/")[-1], metrics, meta)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(page)

    print(f"{BANNER} demo report: {args.out}")
    print(f"  source    : {args.file}")
    print(f"  spans     : {report['n_spans']} {report['by_type']}")
    print(f"  open it   : file://{args.out}")
    return report


if __name__ == "__main__":
    main()
