"""Run an offline experiment with artificial harmonics, then open its review."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import webbrowser

import run
import verify
import evaluate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "test" / "controls"))
from make_controls import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="A new directory for the test")
    parser.add_argument("--condition", default="dry_stereo",
                        choices=["dry_stereo", "dry_mono", "wet_stereo", "wet_mono"])
    parser.add_argument("--no-open", action="store_true", help="Do not launch a browser")
    parser.add_argument("--standalone", action="store_true",
                        help="Also build a single HTML document with the test signals embedded")
    args = parser.parse_args()
    base = args.directory or Path("runs") / datetime.now().strftime("example-%Y%m%d-%H%M%S")
    base = base.resolve()
    if base.exists():
        parser.error(f"Choose a new directory. {base} already exists.")
    fixtures, result = base / "signals", base / "analysis"
    generate(fixtures)
    source = fixtures / (args.condition + ".wav")
    run.run(source, result)
    verify.inspect(result, code=True, media=source)
    # Never pass a reference path into run.run or its worker.
    scores = evaluate.evaluate_folder(result, fixtures / "reference.csv")
    metric = scores["methods"]["Refined"]["strict"]
    print(f"Test signals only. {metric['correct']}/{metric['reference']} labeled notes matched. "
          f"{metric['false_positive']} extra. Strict F1 {metric['F1']:.2f}%.")
    page = result / "Compare.html"
    if args.standalone:
        from portable import pack
        page = base / "Choir-Lab-Demo.html"
        pack(result, page, comparison=True)
        title = "Six diagnostic chords · " + args.condition.replace("_", " ")
        banner = ('<aside style="color:#d2e4ef;background:#142c3c;padding:12px 16px;'
                  'border-left:3px solid #76e6d7;border-radius:6px;margin-block:8px 18px">'
                  '<b>Synthetic demo</b> · Six test sounds, no recorded singers. '
                  'Choose <b>Previous</b> under Audio pass to hear mistakes, then try <b>Refined</b>. '
                  'Results on these sounds do not measure accuracy on a real choir.</aside>')
        html = page.read_text(encoding="utf-8")
        html = html.replace("<body><main>", "<body><main>" + banner, 1)
        html = html.replace("<title>Choir Lab · ", "<title>" + title + " · ", 1)
        page.write_text(html, encoding="utf-8", newline="\n")
    print("Open", page)
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
