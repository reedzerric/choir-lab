"""Only after all blind predictions are frozen, open labels and score with calibration rules."""
from __future__ import annotations

import argparse
from pathlib import Path

from score_controls import (
    HERE, STEP, core_scores, estimates, frame_score, frozen_runs, rate, read_json,
    read_reference, show, verify, write_csv,
)

SEALED = "dfe5d12e91fa91b231f86622717233c7b3ed3c7245a085be79422d3015a2733c"


def by_density(r, p, vr, vp):
    for label, low, high in (("gap", 0, 0), ("1-3", 1, 3), ("4", 4, 4),
                             ("5", 5, 5), ("6+", 6, 128)):
        idx = [i for i, frame in enumerate(r) if low <= len(frame) <= high]
        if not idx:
            continue
        pitches = frame_score((r[i] for i in idx), (p[i] for i in idx))
        parts = frame_score((vr[i] for i in idx), (vp[i] for i in idx))
        yield dict(unique_true_pitches=label, frames=len(idx),
                   exact_pitch_set=rate(p[i] == r[i] for i in idx),
                   missed_pitch_s=round(pitches["fn"] * STEP, 3),
                   extra_pitch_s=round(pitches["fp"] * STEP, 3),
                   pitch_precision=pitches["precision"], pitch_recall=pitches["recall"],
                   pitch_f1=pitches["f1"], part_f1=parts["f1"])


def score(root, holdouts=HERE / "holdouts", sealed_sha=SEALED):
    public = read_json(holdouts / "commitment.json")
    if public["sealed_sha256"] != sealed_sha:
        raise ValueError("Holdout commitment differs from the expected checksum.")
    names = [Path(filename).stem for filename in public["files"]]
    if not names:
        raise ValueError("Empty suite.")
    runs = frozen_runs(root, holdouts / "audio", public, names)
    # This is the first read inside labels/. All declared runs must already be present.
    private = holdouts / "labels"
    verify(private / "sealed.json", sealed_sha)
    secret = read_json(private / "sealed.json")
    if set(secret["datasets"]) != set(names):
        raise ValueError("Files differ from the precommitted list.")
    metrics, density = [], []
    for name, manifest, path in runs:
        spec = secret["datasets"][name]
        if (manifest["audio"]["duration"] != spec["duration"]
                or manifest["input_sha256"] != spec["input_sha256"]):
            raise ValueError(f"Wrong file for {name}")
        ref = read_reference(private, spec)
        for variant, selected, pred in estimates(manifest, path, spec["duration"]):
            scores, (_, r, p, vr, vp) = core_scores(ref, pred, spec["duration"])
            key = dict(fixture=name, variant=variant, recommended=selected)
            metrics.extend({**key, "metric": k, **v} for k, v in scores.items())
            density.extend({**key, **row} for row in by_density(r, p, vr, vp))
            if selected:
                show(name, variant, scores)
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "density.csv", density)
    return metrics, density


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of all blind prediction folders")
    parser.add_argument("--holdouts", type=Path, default=HERE / "holdouts")
    parser.add_argument("--sealed-sha", default=SEALED,
                        help="Override only for a separately regenerated and committed suite")
    args = parser.parse_args()
    score(args.root, args.holdouts, args.sealed_sha)
