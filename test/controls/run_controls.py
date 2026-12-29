"""Run the local transcription CLI on anonymized WAV copies without exposing any label files."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from score_controls import HERE, frozen_runs, read_json, score_runs, verify


def transcribe(engine, wav, dest, digest):
    """Each subprocess receives one staged WAV and a new target. No label path is passed."""
    verify(wav, digest)
    log = dest.with_suffix(".log")
    t0 = time.monotonic()
    with TemporaryDirectory(prefix="stage-", dir=dest.parent) as td:
        staged = Path(td) / "input.wav"
        shutil.copyfile(wav, staged)
        verify(staged, digest)
        env = dict(os.environ, TMP=td, TEMP=td, TMPDIR=td, PYTHONDONTWRITEBYTECODE="1")
        with log.open("wb") as f:
            result = subprocess.run([sys.executable, "-B", str(engine), str(staged),
                                     str(dest), "--no-view"], cwd=td, env=env,
                                    stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{wav.name} failed. Inspect {log}")
    print(f"{wav.name} frozen in {time.monotonic() - t0:.1f}s", flush=True)


def run(root, engine, mode="pair", jobs=2):
    if not engine.is_file():
        raise FileNotFoundError(f"Set --engine to your run.py. Could not find {engine}")
    if mode == "holdouts":
        src = HERE / "holdouts" / "audio"
        spec = read_json(src.parent / "commitment.json")
    else:
        src = HERE / "fixtures"
        spec = read_json(src / "fixtures.json")
    names = [Path(file).stem for file in spec["files"]]
    if mode == "pair":
        names = ["dry_stereo", "wet_mono"]
    if not names or len(set(names)) != len(names):
        raise ValueError("The manifest needs distinct WAV names.")
    for name in names:
        verify(src / (name + ".wav"), spec["files"][name + ".wav"])
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = [pool.submit(transcribe, engine, src / (n + ".wav"), root / n,
                               spec["files"][n + ".wav"]) for n in names]
        for job in pending:
            job.result()
    frozen_runs(root, src, spec, names)
    if mode == "holdouts":
        print("All blind files frozen. Run score_holdouts.py separately when ready.")
    else:
        score_runs(root, src, names)
    print(f"Elapsed {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New results folder")
    parser.add_argument("--engine", type=Path, default=HERE.parents[1] / "run.py")
    parser.add_argument("--mode", choices=("pair", "all", "holdouts"), default="pair")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    run(args.root.resolve(), args.engine.resolve(), args.mode, args.jobs)
