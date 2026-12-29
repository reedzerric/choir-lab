"""Recreate two acoustic studies. Score only after all inference jobs finish."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import run
import verify
import evaluate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "test" / "probes"))
import backing
import ensemble

STUDIES = {"ensemble": ensemble, "backing": backing}


def analyze(folder, name):
    output = folder / name
    source = folder / "inputs" / (name + ".wav")
    command = [sys.executable, "-B", "-X", "utf8", str(ROOT / "run.py"),
               str(source), str(output), "--no-view"]
    with (folder / (name + ".log")).open("xb") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    manifest, _ = verify.inspect(output, code=True, media=source)
    print(name, "frozen", flush=True)
    return manifest["predictions_sha256"]


def compare(folder):
    receipt = verify.read(folder / "receipt.json")
    totals = {}
    details = {}
    for name, hashes in receipt.items():
        path = folder / "inputs" / (name + ".csv")
        source = path.with_suffix(".wav")
        meta, predictions = verify.inspect(folder / name, code=True, media=source)
        verify.require(meta["predictions_sha256"] == hashes["output"], "Changed predictions")
        verify.require(verify.sha(path) == hashes["reference"], "Changed reference")
        verify.require(verify.sha(source) == hashes["input"], "Changed audio")
        ref = evaluate.load_reference(path, meta["audio"]["duration"])
        suite = name.split("-")[0]
        for label in ("Previous", meta["recommended"]):
            notes = predictions[label]
            # The backing study defines a single soprano section. Keep multiplicity.
            if suite == "backing":
                notes = [dict(n, part="S") if n["part"] == "S2" else n for n in notes]
            counts = Counter(reference=len(ref), detected=len(notes),
                             pitch=len(evaluate.match(ref, notes, part=False)),
                             assigned=len(evaluate.match(ref, notes)),
                             lead=sum(n["part"] == "V" for n in ref),
                             lead_detected=sum(n["part"] == "V" for n in notes))
            counts["lead_correct"] = sum(ref[i]["part"] == "V" for i, _ in evaluate.match(ref, notes))
            totals.setdefault((suite,label), Counter()).update(counts)
            details.setdefault(name,{})[label] = dict(counts)
    summary = {}
    for (suite, label), raw in totals.items():
        def f1(key):
            return evaluate.scores(raw["reference"],raw["detected"],raw[key])["F1"]
        summary.setdefault(suite, {})[label] = dict(raw, strict_f1=f1("assigned"),
                                                    pitch_f1=f1("pitch"))
        print(f"{suite:10} {label:10}  pitch F1 {f1('pitch'):6.2f}%"
              f"   strict part + pitch F1 {f1('assigned'):6.2f}%"
              f"   matched {raw['assigned']}/{raw['reference']}")
    run.write(folder / "scores.json", dict(summary=summary, clips=details), pretty=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Fresh output folder")
    parser.add_argument("--jobs", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--suite", choices=list(STUDIES)+["both"], default="both")
    options = parser.parse_args()
    folder = options.folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "inputs"
    inputs.mkdir()
    receipt = {}
    for title, study in STUDIES.items():
        if options.suite not in ("both", title):
            continue
        for name in study.generate(inputs):
            receipt[name] = dict(input=verify.sha(inputs/(name+".wav")),
                                 reference=verify.sha(inputs/(name+".csv")))
    run.write(folder / "fixtures.json", receipt, pretty=True)
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        tasks = {name:pool.submit(analyze,folder,name) for name in receipt}
        for name,task in tasks.items():
            receipt[name]["output"] = task.result()
    run.write(folder / "receipt.json", receipt, pretty=True)
    compare(folder)


if __name__ == "__main__":
    main()
