"""Independent nonmetric oscillator mixtures. Generate the fixed public test set."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import io
import numpy as np
from scipy import signal
from scipy.io import wavfile


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


FS = 48000
MS = FS // 1000
N = 8192
TAU = 2 * np.pi
# Public seed for deterministic acoustic diagnostics.
SEED = bytes.fromhex("9890ec4913188890d9e59f6e052701ad4c9dd98dddae2b0505ecc80ceeae8775")


@dataclass(frozen=True)
class Test:
    length: int                  # exact ms
    stereo: bool
    rt60: float
    roles: tuple[str, ...]       # ordered bottom up
    layers: int
    joins: str
    spread: int
    tone: str
    probes: tuple[str, ...]


FOUR = ("B", "T", "A", "S")
FIVE_HIGH = ("B", "T", "A", "S2", "S")
FIVE_MID = ("B", "T", "A", "A", "S")
SIX = ("B", "T", "A", "A", "S2", "S")

TESTS = (
    Test(14100, False, 0, FOUR, 1, "gaps", 25, "harmonic", ("free", "close", "control")),
    Test(15700, True, .46, FOUR, 2, "joined", 165, "vowel", ("free", "octave", "close")),
    Test(16800, False, .74, FOUR, 2, "mixed", 105, "contrast", ("octave", "control")),
    Test(15600, True, 0, FIVE_HIGH, 1, "mixed", 85, "vowel", ("close", "same", "free", "free")),
    Test(15100, False, .39, FIVE_MID, 1, "joined", 235, "vowel", ("close", "free", "octave")),
    Test(18000, True, .94, SIX, 2, "mixed", 157, "vowel", ("close", "same", "octave", "free")),
    Test(14300, True, 0, FOUR, 1, "joined", 255, "contrast", ("free", "same", "close", "control")),
    Test(17400, False, .36, SIX, 1, "gaps", 120, "harmonic", ("octave", "same", "free", "close")),
)

FORMANTS = np.array([[755., 1180., 2650., 3480.], [455., 1770., 2480., 3560.],
                     [370., 2080., 2860., 3640.], [505., 915., 2560., 3340.],
                     [595., 1510., 2550., 3510.]])


def slots(roles, rng):
    cuts = [39, 51, 57]
    if roles.count("A") == 2:
        cuts.append(61)
    cuts.append(65)
    if "S2" in roles:
        cuts.append(70)
    cuts.append(77)
    # Shared endpoints permit adjacent or exactly coincident oscillators while
    # keeping parts ordered even when transitions are asynchronous.
    cuts = np.array(cuts) + rng.integers(-1, 2, len(cuts)) + rng.integers(-1, 2)
    return [(int(lo), int(hi)) for lo, hi in zip(cuts, cuts[1:])]


def state(rng, limits, roles, probe):
    distance = {"same": 0, "close": 1, "octave": 12}.get(probe)
    pairs = []
    if distance is not None:
        for i, (lo, hi) in enumerate(limits):
            for j, (a, b) in enumerate(limits[i + 1:], i + 1):
                if roles[i] == roles[j] and distance == 0:
                    continue
                available = [m for m in range(lo, hi + 1) if a <= m + distance <= b]
                if available:
                    pairs.append((i, j, available))
    for _ in range(1000):
        notes = [int(rng.integers(lo, hi + 1)) for lo, hi in limits]
        if distance is not None:
            i, j, avail = pairs[int(rng.integers(len(pairs)))]
            notes[i] = int(rng.choice(avail))
            notes[j] = notes[i] + distance
        if len(set(notes)) != len(notes) - int(probe == "same"):
            continue
        if probe == "control" and any(m + 12 in notes or m + 24 in notes for m in notes):
            continue
        return notes
    raise RuntimeError("Could not construct test state")


def timeline(test, rng):
    start = 245 + test.spread
    stop = test.length - int(1000 * test.rt60) - 255
    edges = [start]
    while stop - edges[-1] >= 2190:
        edges.append(edges[-1] + int(rng.integers(1030, 1710)))
    if stop - edges[-1] < 900:
        edges.pop()
    edges.append(stop)
    limits = slots(test.roles, rng)
    n = len(edges) - 1
    probes = (list(test.probes) * (1 + n // len(test.probes)))[:n]
    rng.shuffle(probes)
    active = [state(rng, limits, test.roles, p) for p in probes]
    # A non-metric laboratory sequence. No source notes, pitch templates or tempo.
    tracks = []
    cuts = [test.joins == "gaps" or (test.joins == "mixed" and rng.random() < .35)
            for _ in edges]
    for index, role in enumerate(test.roles):
        line = []
        for k, pitches in enumerate(active):
            pitch = pitches[index]
            shift = int(rng.integers(-test.spread, test.spread + 1))
            t = edges[k] + shift
            if line:
                gap = int(rng.integers(145, 315)) if cuts[k] else 0
                if not gap and line[-1][0] == pitch:
                    continue  # no artificial attack label in a continuous hold
                line[-1][3] = t - gap
            line.append([pitch, role, t, stop + int(rng.integers(-75, 95))])
        require(all(0 < e[2] < e[3] < test.length and e[3] - e[2] >= 160 for e in line),
                "Invalid oscillator interval")
        tracks.append(line)
    return tracks


def oscillator(rng, test, note, tract, shape, pitch_bias, speed):
    pitch, _, start, end = note
    size = (end - start) * MS
    t = np.arange(size, dtype=np.float64) / FS
    f0 = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
    max_h = min(60, int(8200 / f0))
    h = np.arange(1, max_h + 1)
    if test.tone == "harmonic":
        amp = h ** (-rng.uniform(.84, 1.38))
    else:
        centers = FORMANTS[shape] * tract * rng.uniform(.955, 1.045, 4)
        widths = np.array([110., 145., 195., 275.]) * rng.uniform(.88, 1.35)
        response = 1 / (1 + ((h[:, None] * f0 - centers) / widths) ** 2)
        amp = (.70 + response @ np.array([4.6, 3.8, 3.0, 1.8])) / h ** rng.uniform(.89, 1.23)
        if test.tone == "contrast" and rng.random() < .48:
            amp[0] *= rng.uniform(.16, .40)
            amp[1] *= 1.35
    amp *= np.exp(rng.normal(0., .12, max_h))
    amp *= np.exp(-np.square(f0 * h / 6900.))
    spectrum = np.zeros(N // 2 + 1, dtype=np.complex128)
    spectrum[h] = amp * np.exp(1j * rng.uniform(-np.pi, np.pi, max_h))
    table = np.fft.irfft(spectrum, n=N)
    table /= np.sqrt(np.mean(table * table))
    table = np.append(table, table[0])
    drift_x = np.arange(0, t[-1] + .22, .19)
    cents = pitch_bias + rng.normal(0, 2.1) + np.interp(t, drift_x, rng.normal(0, 2.7, len(drift_x)))
    amount = rng.uniform(2, 8) if test.tone == "harmonic" else rng.uniform(8, 24)
    cents += amount * np.minimum(t / .22, 1) * np.sin(TAU * speed * t + rng.uniform(0, TAU))
    cents += rng.uniform(-16., 11.) * np.exp(-t / .044)
    phase = np.cumsum((f0 / FS) * np.exp2(cents / 1200.)) + rng.random()
    addr = np.remainder(phase, 1) * N
    idx = addr.astype(np.int32)
    sig = table[idx] + (table[idx + 1] - table[idx]) * (addr - idx)
    if test.tone != "harmonic":
        air = signal.lfilter([1, -.89], [1, -.35], rng.standard_normal(size))
        sig += rng.uniform(.004, .016) * air
    attack = rng.uniform(.017, .064)
    release = rng.uniform(.038, .093)
    env = np.sin((np.pi / 2) * np.clip(np.minimum(t / attack, (size / FS - t) / release), 0, 1)) ** 2
    env *= np.interp(t, drift_x, rng.uniform(.84, 1.08, len(drift_x)))
    return sig * env * rng.uniform(.82, 1.08)


def room(rng, direct, seconds):
    if not seconds:
        return direct
    length = int(seconds * FS)
    response = np.zeros(length)
    delays = rng.integers(int(.009 * FS), int(.064 * FS), 10)
    response[delays] = rng.uniform(-.084, .084, len(delays))
    t = np.arange(length) / FS
    tail = signal.lfilter([.31], [1, -.69], rng.normal(size=length))
    tail *= np.exp(-6.908 * t / seconds) * np.clip((t - .013) / .027, 0, 1)
    response += tail * (rng.uniform(.17, .33) / np.sqrt(np.sum(tail * tail)))
    response[0] = 1.
    return signal.oaconvolve(direct, response, mode="full")[:len(direct)]


def render(rng, test, tracks):
    channels = 2 if test.stereo else 1
    samples = test.length * MS
    mix = np.zeros((samples, channels))
    places = np.linspace(-.70, .70, len(tracks)) * rng.choice([-1., 1.])
    for place, line in zip(places, tracks):
        role = line[0][1]
        track = np.zeros(samples)
        shapes = rng.integers(0, len(FORMANTS), len(line))
        for _ in range(test.layers):
            scale = {"S": 1.14, "S2": 1.12, "A": 1.08, "T": .99, "B": .94}[role]
            tract = scale * rng.uniform(.96, 1.04)
            shift = rng.uniform(-5.5, 5.5)
            rate = rng.uniform(4.35, 6.28)
            for note, shape in zip(line, shapes):
                track[note[2] * MS:note[3] * MS] += oscillator(rng, test, note, tract, shape, shift, rate)
        track *= rng.uniform(.80, 1.13) / np.sqrt(test.layers)
        angle = np.pi / 4 * (1 + place + rng.uniform(-.064, .064))
        gains = [np.cos(angle), np.sin(angle)] if test.stereo else [1.]
        for j, gain in enumerate(gains):
            mix[:, j] += gain * room(rng, track, test.rt60)
    mix *= .82 / np.max(np.abs(mix))
    mix += rng.normal(scale=1.7e-5, size=mix.shape)
    require(np.all(np.isfinite(mix)) and np.max(np.abs(mix)) < .84, "Invalid audio")
    buf = io.BytesIO()
    wavfile.write(buf, FS, np.rint(mix.squeeze() * 32767).astype("<i2"))
    return buf.getvalue()


def rows(tracks):
    events = sorted((e for line in tracks for e in line), key=lambda e: (e[2], e[0], e[1]))
    data = "midi,part,start,end\n"
    for pitch, part, start, end in events:
        data += f"{pitch},{part},{start / 1000:.3f},{end / 1000:.3f}\n"
    return data.encode("ascii")


def generate(folder):
    for i, test in enumerate(TESTS):
        raw = sha256(SEED + b"noise" + bytes([i])).digest()
        rng = np.random.default_rng(int.from_bytes(raw, "big"))
        tracks = timeline(test, rng)
        name = "ensemble-%02d" % (i+1)
        (folder / (name + ".wav")).write_bytes(render(rng, test, tracks))
        (folder / (name + ".csv")).write_bytes(rows(tracks))
        yield name
