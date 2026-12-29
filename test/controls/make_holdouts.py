"""Construct blind additive-oscillator probes, independently of the calibration generator.

Run in a fresh target directory when reproducing. Filenames and wave hashes may be
shared before inference. Keep this file and everything in labels/ sealed until then.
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
# id, seed, rate, channels, late decay seconds, wet/direct RMS dB, section split masks
CONFIGS = (
    ("probe_01", 840173247, 48000, 2, .43, -19, (2, 0, 5, 15, 8, 3, 0)),
    ("probe_02", 235790413, 32000, 1, .93, -10, (0, 12, 1, 10, 7, 0)),
    ("probe_03", 587422601, 48000, 2, 1.29, -6, (9, 4, 0, 14, 6, 0, 11)),
)
BOUNDS = {"B": (37, 50), "T": (48, 61), "A": (56, 68), "S": (63, 78)}
N = 4096


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def layout(rng, mask, unison, force_octave):
    """One or two independent continuous sources in each section."""
    for _ in range(20000):
        names, pitches = [], []
        for bit, (part, (lo, hi)) in enumerate(BOUNDS.items()):
            split = bool(mask & (1 << bit))
            values = sorted(rng.choice(np.arange(lo, hi + 1), 1 + int(split), replace=False))
            # Lead soprano is always upper. Second label is separate only for soprano.
            names.extend(([part + "2", part] if split else [part]))
            pitches.extend(int(v) for v in values)
        if unison:
            pitches[names.index("A")] = pitches[names.index("T")] = int(rng.integers(56, 62))
        if min(np.diff(pitches)) < 0 or len(set(pitches)) != len(names) - int(unison):
            continue
        if force_octave and not any(m + 12 in pitches for m in pitches):
            continue
        return list(zip(names, pitches))
    raise RuntimeError("Cannot draw a legal section layout.")


def draw_labels(rng, masks):
    rows = []
    start = int(rng.integers(286, 672))
    for index, mask in enumerate(masks):
        duration = int(rng.integers(1423, 2237))
        unison = mask == 0 and index == max(i for i, m in enumerate(masks) if not m)
        voices = layout(rng, mask, unison, index % 3 == 0 and not unison)
        quiet = int(rng.integers(0, len(voices))) if index % 3 != 1 else -1
        late = quiet if index % 2 == 0 else int(rng.integers(0, len(voices)))
        rich = int(rng.integers(0, len(voices) - 1)) if index % 3 == 1 else -1
        spread = int(rng.integers(30, 165))
        endspread = int(rng.integers(50, 262))
        for j, (name, midi) in enumerate(voices):
            onset = int(rng.integers(0, spread))
            offset = int(rng.integers(0, endspread))
            if j == late:
                onset += int(rng.integers(207, 540))
            if j == (index + 2) % len(voices) and index % 3 == 2:
                offset += int(rng.integers(160, 320))
            gain = float(rng.uniform(-18.5, -10.5) if j == quiet else rng.uniform(-3.8, 1.3))
            rows.append(dict(part="S2" if name == "S2" else name[0], midi=midi,
                             start=f"{(start + onset) / 1000:.3f}",
                             end=f"{(start + duration - offset) / 1000:.3f}",
                             case=f"c{index+1:02d}", source=name, gain_db=round(gain, 3),
                             rich=int(j == rich)))
        start += duration + int(rng.integers(397, 934))
    return rows, start + 785


def oscillator(rng, rate, t, midi, drift, bright):
    """Interpolated periodic glottal spectrum with randomized resonances and phase."""
    f0 = 440 * 2 ** ((midi - 69) / 12)
    k = np.arange(1, 1 + min(24, int(7400 // f0)))
    hz = k * f0
    weights = k.astype(float) ** (-rng.uniform(1.05, 1.54))
    for center, width in ((rng.uniform(395, 810), 125),
                          (rng.uniform(1050, 1910), 205),
                          (rng.uniform(2240, 3100), 345)):
        weights *= 1 + rng.uniform(.8, 2.9) * np.exp(-.5 * ((hz - center) / width) ** 2)
    weights *= rng.uniform(.81, 1.19, size=len(k))
    if bright:
        weights[1] = weights[0] * rng.uniform(1.7, 3.6)
    spectrum = np.zeros(N // 2 + 1, dtype=complex)
    spectrum[k] = weights * np.exp(1j * rng.uniform(-np.pi, np.pi, size=len(k)))
    table = np.fft.irfft(spectrum)
    table /= table.std()
    vib = np.sin(2 * np.pi * rng.uniform(4.0, 6.45) * t + rng.uniform(-np.pi, np.pi))
    wander = np.interp(t, np.linspace(t[0], t[-1], 6), rng.uniform(-4., 4., size=6))
    cents = (drift + rng.uniform(-7, 7) + wander + rng.uniform(3, 13) * vib
             + rng.uniform(-18, 10) * np.exp(-t / .064))
    phase = rng.uniform(0, N) + np.cumsum((f0 * N / rate) * np.exp2(cents / 1200))
    indices = phase.astype(np.int64)
    blend = phase - indices
    return (1 - blend) * table[indices % N] + blend * table[(indices + 1) % N]


def render_line(rng, rate, n, row, drift):
    t = np.arange(n) / rate
    x = sum(oscillator(rng, rate, t, row["midi"], drift, row["rich"])
            for _ in range(int(rng.integers(1, 5))))
    x /= np.sqrt(np.mean(x * x))
    attack = np.clip(t / rng.uniform(.018, .089), 0, 1)
    release = np.clip((n / rate - t) / rng.uniform(.030, .121), 0, 1)
    gate = .5 - .5 * np.cos(np.pi * np.minimum(attack, release))
    movement = np.interp(t, np.linspace(t[0], t[-1], 5), rng.uniform(-2.4, 2.4, size=5))
    return x * gate * np.power(10., (row["gain_db"] + movement) / 20.)


def synthesize(config):
    item, seed, rate, channels, decay, room_db, masks = config
    label_rng = np.random.default_rng([seed, 1])
    rng = np.random.default_rng([seed, 2])
    rows, length_ms = draw_labels(label_rng, masks)
    stereo = np.zeros((length_ms * (rate // 1000), 2))
    drift = rng.uniform(-9., 9.)
    pan = dict(zip("BTAS", rng.permutation(np.array([-.54, -.12, .21, .61]))))
    for row in rows:
        a, b = (round(float(row[k]) * rate) for k in ("start", "end"))
        line = render_line(rng, rate, b - a, row, drift)
        position = pan[row["part"][0]] + rng.uniform(-.132, .132)
        gains = np.sqrt(.5 * np.array([1. - position, 1. + position]))
        stereo[a:b] += line[:, None] * gains
    room = np.zeros_like(stereo)
    time = np.arange(round(rate * min(1.17, decay))) / rate
    for chan in range(2):
        feed = .43 * stereo[:, chan] + .57 * stereo[:, 1 - chan]
        h = np.convolve(rng.standard_normal(len(time)), [.18, .30, .32, .20], mode="same")
        h *= np.power(10., -3 * time / decay)
        h[:round(.041 * rate)] = 0.
        h /= np.linalg.norm(h)
        for _ in range(9):
            h[round(rng.uniform(.011, .049) * rate)] += rng.uniform(-.37, .37)
        room[:, chan] = fftconvolve(feed, h)[:len(stereo)]
    stereo += room * (10 ** (room_db / 20.) * np.linalg.norm(stereo) / np.linalg.norm(room))
    output = stereo if channels == 2 else stereo.mean(axis=1)
    pcm = np.rint(output * (rng.uniform(23100, 28400) / np.max(np.abs(output)))).astype(np.int16)
    return rate, pcm, rows


def validate(rows, rate, pcm):
    assert 0 < np.max(np.abs(pcm.astype(np.int32))) < 30000
    assert np.all(pcm[:int(min(float(r["start"]) for r in rows) * rate)] == 0)
    for case in sorted({r["case"] for r in rows}):
        notes = [r for r in rows if r["case"] == case]
        assert 4 <= len(notes) <= 8
        assert len({r["source"] for r in notes}) == len(notes)
        assert {r["source"][0] for r in notes} == set("BTAS")
        a = max(float(r["start"]) for r in notes)
        b = min(float(r["end"]) for r in notes)
        assert b - a > .240
        assert np.std(pcm[round(a * rate):round(b * rate)]) > 50
        for r in notes:
            assert 0 < float(r["start"]) < float(r["end"]) < len(pcm) / rate
            assert float(r["end"]) - float(r["start"]) > .450


def generate(root):
    audio, private = root / "audio", root / "labels"
    audio.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    if (root / "commitment.json").exists():
        raise FileExistsError(f"Use a fresh directory. Frozen labels already committed in {root}.")
    public = dict(files={})
    secret = dict(generator_sha256=digest(Path(__file__)), numpy=np.__version__,
                  scipy=scipy.__version__, datasets={})
    for config in CONFIGS:
        item = config[0]
        rate, pcm, rows = synthesize(config)
        validate(rows, rate, pcm)
        wav = audio / (item + ".wav")
        target = private / (item + ".csv")
        wavfile.write(wav, rate, pcm)
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        public["files"][wav.name] = digest(wav)
        secret["datasets"][item] = dict(reference=target.name, reference_sha256=digest(target),
                                       duration=len(pcm) / rate, input_sha256=digest(wav))
    write_json(private / "sealed.json", secret)
    public["sealed_sha256"] = digest(private / "sealed.json")
    write_json(root / "commitment.json", public)
    return public


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    print(json.dumps(generate(p.parse_args().dest), indent=2))
