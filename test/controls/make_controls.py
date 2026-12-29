"""Deterministic isolated test sonorities for waveform-only multipitch measurements.

There are no source recordings, scores or model calls here. Times are sample-aligned.
The same dry mix and identical ground truth are used in every channel/room condition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.io import wavfile
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
RATE = 48_000
MS = RATE // 1000
SEED = 127321
# Source name -> public section label and direct signal pan. A2 is alto divisi.
SOURCES = {
    "B": ("B", 0.64), "T": ("T", 0.26), "A2": ("A", -0.08),
    "A": ("A", -0.23), "S2": ("S2", -0.43), "S": ("S", -0.68),
}
# (case, onset ms, offset ms, source-seed bank, {source: (MIDI, RMS dB, delay ms)})
# The harmonic pair uses bit-identical base sources. Only the real S2 is added.
BASE = {"B": (43, 0, 0), "T": (53, 0, 0), "A": (60, 0, 0), "S": (70, 0, 0)}
CASES = (
    ("open_four", 360, 1670, 1,
     {"B": (39, 0, 0), "T": (52, 0, 0), "A": (61, 0, 0), "S": (69, 0, 0)}),
    ("strong_partial", 2320, 3740, 2, BASE),
    ("real_octave", 4540, 5960, 2, {**BASE, "S2": (65, -4, 0)}),
    ("unison", 6670, 7950, 3,
     {"B": (46, 0, 0), "T": (60, 0, 0), "A": (60, 0, 0), "S": (67, 0, 0)}),
    ("dense_six", 8710, 10310, 4,
     {"B": (42, 0, 0), "T": (50, 0, 0), "A2": (58, -3, 0),
      "A": (59, 0, 0), "S2": (65, -2, 0), "S": (72, 0, 0)}),
    ("soft_entry", 11070, 13070, 5,
     {"B": (44, 0, 0), "T": (54, 0, 0), "A": (62, -15, 760), "S": (71, 0, 0)}),
)
LENGTH_MS = 14_000


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_wave(name, midi, bank, n):
    """Two independently phased oscillators, light vibrato, harmonics and a shared gate."""
    rng = np.random.default_rng([SEED, bank, list(SOURCES).index(name)])
    t = np.arange(n) / RATE
    f0 = 440 * 2 ** ((midi - 69) / 12)
    signal = np.zeros(n)
    for direction in (-1, 1):
        vib = rng.uniform(4.4, 5.6)
        cents = direction * 3 + rng.uniform(5, 9) * np.sin(
            2 * np.pi * vib * t + rng.uniform(0, 2 * np.pi))
        phase = 2 * np.pi * f0 * np.cumsum(2 ** (cents / 1200)) / RATE
        weights = np.array([1., .69, .47, .27, .21, .15, .09, .08, .05, .035])
        weights *= rng.uniform(.86, 1.14, size=len(weights))
        if bank == 2 and name == "T":
            weights[:2] = (.35, 1.4)  # 4:1 in amplitude even when S2 is absent.
        for index, w in enumerate(weights, start=1):
            signal += w * np.sin(index * phase + rng.uniform(0, 2 * np.pi))
    signal /= np.sqrt(np.mean(signal ** 2))
    attack = np.minimum(1., t / .032)
    release = np.minimum(1., (n / RATE - t) / .050)
    return signal * np.sin(.5 * np.pi * np.minimum(attack, release)) ** 2


def render_dry():
    stereo = np.zeros((LENGTH_MS * MS, 2))
    labels = []
    for case, start, end, bank, sources in CASES:
        for name, (midi, db, delay) in sources.items():
            part, pan = SOURCES[name]
            a, b = (start + delay) * MS, end * MS
            x = source_wave(name, midi, bank, b - a)
            gains = np.sqrt((1. + np.array([-pan, pan])) / 2.)
            stereo[a:b] += 10 ** (db / 20) * x[:, None] * gains
            labels.append(dict(part=part, midi=midi, start=f"{a / RATE:.3f}",
                               end=f"{b / RATE:.3f}", case=case, source=name,
                               gain_db=db, dominant_h2=int(bank == 2 and name == "T")))
    return stereo, labels


def add_room(stereo):
    """A deterministic diffuse tail and three early reflections. Direct path unchanged."""
    rng = np.random.default_rng([SEED, 317])
    tail = np.empty_like(stereo)
    t = np.arange(850 * MS) / RATE
    mono = stereo.mean(axis=1)
    for channel in (0, 1):
        h = rng.standard_normal(len(t)) * 10 ** (-3 * t / 1.10)
        h[:33 * MS] = 0
        h /= np.linalg.norm(h)
        for delay, amp in ((17, .44), (28, -.33), (45, .23)):
            h[(delay + 2 * channel) * MS] += amp
        tail[:, channel] = fftconvolve(mono, h)[:len(stereo)]
    tail *= 10 ** (-8 / 20) * np.linalg.norm(stereo) / np.linalg.norm(tail)
    return stereo + tail


def generate(dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    dry, labels = render_dry()
    wet = add_room(dry)
    scale = 28_000 / max(np.max(np.abs(dry)), np.max(np.abs(wet)))
    reference = dest / "reference.csv"
    with reference.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels)
    manifest = dict(seed=SEED, sample_rate=RATE, duration=LENGTH_MS / 1000,
                    numpy=np.__version__, scipy=scipy.__version__,
                    reference=reference.name, reference_sha256=sha(reference), files={})
    for room, mix in (("dry", dry), ("wet", wet)):
        stereo = np.rint(scale * mix).astype(np.int16)
        mono = np.rint(stereo.mean(axis=1)).astype(np.int16)
        for layout, data in (("stereo", stereo), ("mono", mono)):
            filename = f"{room}_{layout}.wav"
            path = dest / filename
            wavfile.write(path, RATE, data)
            manifest["files"][filename] = sha(path)
    (dest / "fixtures.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HERE / "fixtures")
    print(json.dumps(generate(parser.parse_args().dest), indent=2))
