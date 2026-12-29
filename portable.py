"""Embed the local audio and review flags in a single private HTML file."""
import argparse
import base64
import json
from pathlib import Path
from verify import inspect, require


def uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def pack(folder, output, comparison=False):
    info, _ = inspect(folder)
    html = (folder / ("Compare.html" if comparison else "Review.html")).read_text(encoding="utf-8")
    require(info["predictions_sha256"][:16] in html, "Wrong review file")
    require("/*CHOIR_MEDIA*/" in html, "Use the current version of the review player.")
    media = {"Source": uri(folder / "Source.wav", "audio/wav")}
    for staff in ("S", "S2", "A", "T", "B", "V"):
        audio = folder / "focus" / (staff + ".wav")
        if audio.is_file():
            media[staff] = uri(audio, "audio/wav")
    html = html.replace("/*CHOIR_MEDIA*/", "data.media=" + json.dumps(media) + ";", 1)
    flags = uri(folder / "review.csv", "text/csv")
    html = html.replace('href="review.csv" download', f'href="{flags}" download="review.csv"', 1)
    license_text = Path(__file__).with_name("LICENSE").read_text(encoding="utf-8")
    html = html.replace("<!doctype html>", "<!doctype html>\n<!--\n" + license_text + "-->\n", 1)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)
    print("Contains the recording and filtered audio. Keep private.", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--comparison", action="store_true", help="Include the aligned reference")
    args = parser.parse_args()
    pack(args.run, args.file or args.run / "Standalone.html", args.comparison)
