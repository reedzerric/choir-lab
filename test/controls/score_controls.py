"""Verify frozen waveform-only runs, then score held-sonority measurement controls.

No analysis engine imports or reference alignment. Match exact MIDI. Time is in seconds.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
STEP = .010
ONSET = .050
EDGE = .100
PARTS = ("S", "S2", "A", "T", "B")


@dataclass(frozen=True)
class Note:
    part: str
    midi: int
    start: float
    end: float
    case: str = ""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path}")


def checked(row, duration):
    midi = row["midi"]
    if isinstance(midi, str) and midi.isdigit():
        midi = int(midi)
    part = row["part"]
    start, end = float(row["start"]), float(row["end"])
    if (type(midi) is not int or not 0 <= midi <= 127 or part not in PARTS
            or not 0 <= start < end <= duration):
        raise ValueError(f"Invalid event {row}")
    return Note(part, midi, start, end, row.get("case", ""))


def read_reference(fixtures, spec):
    path = fixtures / spec["reference"]
    verify(path, spec["reference_sha256"])
    with path.open(encoding="utf-8-sig", newline="") as f:
        notes = [checked(row, spec["duration"]) for row in csv.DictReader(f)]
    if not notes or any(not n.case for n in notes):
        raise ValueError("Expected held-sonority labels with a case on every event.")
    return notes


def stats(tp, fp, fn):
    """Undefined precision/recall are blank. Empty predictions on voiced data have F1 0."""
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None)


def frames(notes, times, by_part=False):
    """Half-open intervals and frame midpoints. Exact set membership at each instant."""
    out = [set() for _ in times]
    for n in notes:
        first, last = np.searchsorted(times, [n.start, n.end], side="left")
        key = (n.part, n.midi) if by_part else n.midi
        for index in range(first, last):
            out[index].add(key)
    return out


def frame_score(ref, pred):
    tp = fp = fn = 0
    for truth, estimate in zip(ref, pred, strict=True):
        tp += len(truth & estimate)
        fp += len(estimate - truth)
        fn += len(truth - estimate)
    return stats(tp, fp, fn)


def event_score(ref, pred, by_part=False, require_end=True):
    """One-to-one source events, including unisons and prediction duplicates.

    Every valid edge costs at most one. An invalid edge costs more than the sum
    of every valid edge in any matching. This prioritizes maximum cardinality.
    """
    if not ref or not pred:
        return stats(0, len(pred), len(ref))
    invalid = 1. + min(len(ref), len(pred))
    cost = np.full((len(ref), len(pred)), invalid)
    for i, r in enumerate(ref):
        end_tol = max(ONSET, .20 * (r.end - r.start))
        for j, p in enumerate(pred):
            if r.midi != p.midi or (by_part and r.part != p.part):
                continue
            onset = abs(p.start - r.start)
            offset = abs(p.end - r.end) if require_end else 0.
            if onset <= ONSET + 1e-10 and offset <= end_tol + 1e-10:
                cost[i, j] = min(1., .5 * (onset / ONSET + offset / end_tol))
    rows, cols = linear_sum_assignment(cost)
    tp = int(np.count_nonzero(cost[rows, cols] < invalid))
    return stats(tp, len(pred) - tp, len(ref) - tp)


def windows(ref, times):
    """Split at every true change, including soft-note entry. Trim only diagnostic windows."""
    boundaries = sorted({x for n in ref for x in (n.start, n.end)})
    for a, b in zip(boundaries, boundaries[1:]):
        cases = {n.case for n in ref if n.start <= a and n.end >= b}
        if not cases:
            continue
        if len(cases) != 1 or b - a <= 2 * EDGE:
            raise ValueError(f"Ambiguous or too short window {a}, {b}")
        label = cases.pop()
        if label == "soft_entry":
            label += "_post" if any(n.case == label and n.midi == 62 and n.start <= a
                                    for n in ref) else "_pre"
        first, last = np.searchsorted(times, [a + EDGE, b - EDGE])
        yield label, a, b, slice(first, last)


def rate(seq):
    vals = list(seq)
    return sum(vals) / len(vals) if vals else None


def tally(frames_):
    counts = Counter(key for keys in frames_ for key in keys)
    return " ".join(f"{k}={v}" for k, v in sorted(counts.items()))


def core_scores(ref, pred, duration):
    """All headline metrics cover the full file with no shifts or transition collars."""
    times = np.round((np.arange(math.ceil(duration / STEP)) + .5) * STEP, 9)
    times = times[times < duration]
    r = frames(ref, times)
    p = frames(pred, times)
    vr = frames(ref, times, by_part=True)
    vp = frames(pred, times, by_part=True)
    scores = {
        "pitch_frames": frame_score(r, p),
        "part_pitch_frames": frame_score(vr, vp),
        "pitch_onsets": event_score(ref, pred, require_end=False),
        "pitch_events": event_score(ref, pred),
        "part_pitch_events": event_score(ref, pred, by_part=True),
    }
    return scores, (times, r, p, vr, vp)


def measure(ref, pred, duration):
    scores, (times, r, p, vr, vp) = core_scores(ref, pred, duration)
    diagnostics = dict(
        gap_active=rate(bool(y) for x, y in zip(r, p) if not x),
        extra_pitch_s=round(scores["pitch_frames"]["fp"] * STEP, 3),
        missed_pitch_s=round(scores["pitch_frames"]["fn"] * STEP, 3),
    )
    cases = []
    for label, a, b, s in windows(ref, times):
        refw, predw = r[s], p[s]
        pitches = frame_score(refw, predw)
        voices = frame_score(vr[s], vp[s])
        exact = rate(x == y for x, y in zip(refw, predw))
        cases.append(dict(case=label, start=round(a + EDGE, 3), end=round(b - EDGE, 3),
                          frames=len(refw), pitch_f1=pitches["f1"], part_f1=voices["f1"],
                          exact_pitch_set=exact, expected=" ".join(map(str, sorted(refw[0]))),
                          extra_frames=tally(y - x for x, y in zip(refw, predw)),
                          missing_frames=tally(x - y for x, y in zip(refw, predw))))
        if label in ("strong_partial", "real_octave"):
            diagnostics[label + "_65"] = rate(65 in x for x in predw)
        if label == "unison":
            diagnostics["unison_60"] = rate(60 in x for x in predw)
            diagnostics["unison_both"] = rate({("T", 60), ("A", 60)} <= x for x in vp[s])
        if label == "dense_six":
            diagnostics["dense_six_exact"] = exact
            diagnostics["dense_six_all"] = rate(x <= y for x, y in zip(refw, predw))
        if label.startswith("soft_entry"):
            diagnostics[label + "_62"] = rate(62 in x for x in predw)
    return scores, diagnostics, cases


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frozen_runs(root, fixtures, spec, names):
    """Read predictions only after checking every requested input and prediction hash."""
    accepted = []
    code = None
    for name in names:
        wav = name + ".wav"
        verify(fixtures / wav, spec["files"][wav])
        dest = root / name
        manifest = read_json(dest / "manifest.json")
        if manifest["input_sha256"] != spec["files"][wav]:
            raise ValueError(f"Wrong recording in {dest}")
        if "duration" in spec and manifest["audio"]["duration"] != spec["duration"]:
            raise ValueError(f"Unexpected duration in {dest}")
        if code is not None and manifest["code"] != code:
            raise ValueError("Engine revision changed across runs. Re-run these WAVs together.")
        code = manifest["code"]
        path = dest / "predictions.json"
        verify(path, manifest["predictions_sha256"])
        accepted.append((name, manifest, path))
    return accepted


def estimates(manifest, path, duration):
    """Unpack every predeclared variant. Never select a winner using the reference."""
    output = read_json(path)
    selected = manifest["recommended"]
    if selected not in output or set(output) != set(manifest["events"]):
        raise ValueError(f"Manifest output mismatch in {path}")
    for variant, rows in output.items():
        pred = [checked(row, duration) for row in rows]
        if len(pred) != manifest["events"][variant]:
            raise ValueError(f"Inconsistent event count for {variant} in {path}")
        yield variant, int(variant == selected), pred


def show(name, variant, scores):
    print(f"{name:12} {variant:15} " +
          " ".join(f"{k}={v['f1']:.1%}" for k, v in scores.items()))


def score_runs(root, fixtures=HERE / "fixtures", names=None):
    spec = read_json(fixtures / "fixtures.json")
    if names is None:
        names = [Path(filename).stem for filename in spec["files"]]
    runs = frozen_runs(root, fixtures, spec, names)
    ref = read_reference(fixtures, spec)
    metrics, probes, cases = [], [], []
    for name, manifest, path in runs:
        for variant, selected, pred in estimates(manifest, path, spec["duration"]):
            scores, diag, chunks = measure(ref, pred, spec["duration"])
            key = dict(fixture=name, variant=variant, recommended=selected)
            metrics.extend({**key, "metric": metric, **stats} for metric, stats in scores.items())
            probes.append({**key, **diag})
            cases.extend({**key, **chunk} for chunk in chunks)
            if selected:
                show(name, variant, scores)
    write_csv(root / "metrics.csv", metrics)
    write_csv(root / "probes.csv", probes)
    write_csv(root / "windows.csv", cases)
    return metrics, probes, cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory of run.py results, one subfolder per WAV stem")
    parser.add_argument("--fixtures", type=Path, default=HERE / "fixtures")
    parser.add_argument("--only", nargs="+", help="Specify a subset of WAV stems")
    args = parser.parse_args()
    score_runs(args.root, args.fixtures, args.only)
