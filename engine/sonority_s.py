"""Secondary pitch, section and timing pass for separated held vocal chords.

Only NumPy and SciPy are needed at inference. The calibration network takes
acoustic evidence for individual fundamental frequencies. Its parameters are
trained from randomized harmonic spectra, independently of the recordings.
Performance on real choirs is unproven. Overlapping unisons, crossed parts and
stereo seating are estimates. Continuous melodies need a separate front end.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.io import wavfile
from scipy import ndimage as ndi, signal as sig
from scipy.optimize import nnls
from scipy.fft import next_fast_len, rfft

_MIN, _MAX = 31, 84
_NOTES = np.arange(_MIN, _MAX + 1)


def _hz(m):
    return 440 * np.exp2((m - 69) / 12)


def _read(path):
    sr, x = wavfile.read(path)
    if x.dtype.kind in "ui":
        if x.dtype.kind == "u":
            x = x.astype(float) - 2 ** (x.itemsize * 8 - 1)
        else:
            x = x.astype(float)
    if x.ndim == 1:
        x = x[:, None]
    x = np.nan_to_num(x[:, :2].astype(float))
    if x.size:
        x -= x.mean(axis=0, keepdims=True)
    peak = np.max(np.abs(x), initial=0.0)
    if peak > 1e-10:
        x /= peak
    if sr > 16000:
        fac = np.gcd(sr, 16000)
        x = sig.resample_poly(x, 16000 // fac, sr // fac, axis=0)
        sr = 16000
    return sr, x


def _gate(sr, x):
    d = max(1, round(0.01 * sr))
    if len(x) < d * 14:
        return []
    a = (
        ndi.gaussian_filter1d(
            np.mean(x[: len(x) // d * d].reshape(-1, d, x.shape[1]) ** 2, axis=(1, 2)), 1.5
        )
        ** 0.5
    )
    if np.max(a) < 1e-7:
        return []
    local = ndi.maximum_filter1d(a, 301)
    upper = max(np.percentile(a, 90), np.max(a) * 0.18)
    ref = np.maximum(0.18 * upper, 0.58 * local)
    on = ndi.binary_closing(a > 0.23 * ref, structure=np.ones(10), border_value=1)
    seg = np.diff(np.r_[0, on.astype(int), 0])
    return [
        (i * d / sr, j * d / sr)
        for i, j in zip(np.flatnonzero(seg == 1), np.flatnonzero(seg == -1))
        if j - i >= 22
    ]


@dataclass
class Spectrum:
    a: float
    b: float
    df: float
    power: np.ndarray
    cents: float

    def band(self, freq, extent=0.018):
        w = 1.5 + extent * freq
        lo = np.maximum(0, np.ceil((freq - w) / self.df).astype(int))
        hi = np.maximum(lo + 1, 1 + np.floor((freq + w) / self.df).astype(int))
        v = np.vstack([np.zeros(self.power.shape[1]), self.power.cumsum(axis=0)])
        return (
            np.maximum(0, np.take(v, hi, axis=0, mode="clip") - np.take(v, lo, axis=0, mode="clip"))
            ** 0.5
        )

    def partials(self, nh=24):
        f = _hz(_NOTES + self.cents / 100.0)
        return self.band(f[:, None] * np.arange(1, nh + 1)[None, :])


def _spectrum(sr, x, a, b):
    y = x[max(0, round(a * sr)) : round(b * sr)]
    win = min(len(y), int(sr * 1.6))
    n = next_fast_len(max(win, sr * 2))
    df = sr / n
    w = sig.windows.tukey(win, 0.16)
    partial = np.zeros((n // 2 + 1, x.shape[1]))
    count = max(1, 1 + int(np.ceil((len(y) - win) / (win * 0.75))))
    for start in np.linspace(0, len(y) - win, count).astype(int):
        partial += np.abs(rfft(y[start : start + win] * w[:, None], n, axis=0)) ** 2
    s = np.mean(partial, axis=1)
    p = ndi.gaussian_filter1d(s, 1.8 / df)
    loc = sig.find_peaks(p, distance=5 / df)[0]
    loc = loc[(loc * df > 40) & (loc * df < 1200) & (p[loc] > p.max() * 1e-3)]
    acc = 0j
    for i in loc:
        ix = np.arange(
            max(1, i - round((1 + 0.012 * i * df) / df)), i + 1 + round((1 + 0.012 * i * df) / df)
        )
        f = np.sum(ix * s[ix]) / max(1e-20, np.sum(s[ix])) * df
        acc += np.exp(2j * np.pi * (69 + 12 * np.log2(f / 440))) * np.sum(s[ix]) ** 0.65
    cents = np.angle(acc) * (50 / np.pi)
    return Spectrum(a, b, df, partial / max(np.max(s), 1e-30), cents)


def _dictionary(s, levels=None):
    # Log-frequency sub-semitone grid.
    frac = 0.2
    grid = np.arange(_MIN - 1, 138, frac) + s.cents / 100
    freq = _hz(grid)
    valid = freq < min(7200, (len(s.power) - 1) * s.df * 0.93)
    grid, freq = grid[valid], freq[valid]
    p = s.band(freq, 0.01).mean(axis=-1)
    p /= max(1e-9, p.max())
    nums = np.arange(1, 25)
    center = _hz(_NOTES + s.cents / 100)[:, None] * nums[None, :]
    if levels is None:
        levels = np.array(
            [
                1,
                0.70,
                0.46,
                0.31,
                0.235,
                0.166,
                0.125,
                0.096,
                0.073,
                0.058,
                0.048,
                0.038,
                0.03,
                0.025,
                0.021,
                0.018,
                0.015,
                0.013,
                0.011,
                0.009,
                0.008,
                0.007,
                0.006,
                0.005,
            ]
        )
    h = np.exp(
        -0.5
        * ((freq[:, None, None] - center[None, :, :]) / (1.3 + 0.010 * center[None, :, :])) ** 2
    )
    mat = np.sum(h * levels[None, None, :], axis=-1)
    w = (0.022 + p) ** -0.55
    pred = nnls(mat * w[:, None], p * w, maxiter=500)[0]
    for _ in range(3):
        w = (0.015 + p + mat @ pred) ** -0.62
        pred = nnls(mat * w[:, None], p * w, maxiter=500)[0]
    return pred, p, mat


def spectra(path):
    sr, x = _read(path)
    return [_spectrum(sr, x, a, b) for a, b in _gate(sr, x)]


def _evidence(z):
    """Estimate relative harmonic strength after discounting competing combs."""
    amp, obs, dic = _dictionary(z)
    h = np.arange(1, 25)
    f = _hz(_NOTES + z.cents / 100)
    grid = f[:, None] * h[None, :]
    bands = z.band(grid, 0.013)
    peak = np.sqrt(np.mean(bands**2, axis=-1))
    peak /= max(1e-9, peak.max())
    cents = np.clip(10.0 * np.log10((bands[:, :, 0] + 1e-12) / (bands[:, :, -1] + 1e-12)), -6, 6)
    frame = (_NOTES[:, None] - _MIN + 1 + 12 * np.log2(h)) / 0.2
    k = np.minimum(np.round(frame).astype(int), len(obs) - 1)
    at = dic[k]
    model = at * amp[None, None, :]
    same = np.eye(len(f), dtype=bool)[:, None, :]
    other = np.sqrt(((model * (~same)) ** 2).sum(axis=-1))
    below = _NOTES[None, None, :] < _NOTES[:, None, None]
    low = model * below
    lower = np.sqrt((low**2).sum(axis=-1))
    nearest = np.argmax(low[:, 0], axis=-1)
    rel = (peak + 0.004) / (other + 0.025)
    expected = np.array([1, 0.72, 0.5, 0.32, 0.22, 0.17, 0.13, 0.10, 0.07, 0.05, 0.04, 0.03])
    scaled = peak[:, : len(expected)] / expected
    harmonic = (
        np.minimum(
            peak[:, : len(expected)],
            np.clip(peak[:, : len(expected)] - other[:, : len(expected)] * 0.78, 0, 1),
        )
        / expected
    )
    rank = np.sort(harmonic[:, :6], axis=-1)
    mod = np.maximum(0.001, peak[:, :6]) ** 0.5
    pan = (cents[:, :6] * mod).sum(1) / mod.sum(1)
    disp = np.sqrt(np.mean((cents[:, :6] - pan[:, None]) ** 2, axis=1))
    contrast = np.abs(pan - pan[nearest]) * np.minimum(lower[:, 0], 0.25) * 3.0
    f0 = peak[:, 0]
    side = z.band(f[:, None] * np.exp2(np.array([-0.39, 0.39])[None, :] / 12), 0.004)
    s0 = z.band(f, 0.006)
    support = np.clip(np.log((s0.mean(-1) + 1e-10) / (side.mean(axis=(1, 2)) + 1e-10)), -3, 4)
    multi = np.minimum(np.max(amp), 1)
    sig = np.column_stack(
        [
            amp,
            amp / (multi + 0.06),
            f0,
            peak[:, 1],
            peak[:, 2],
            lower[:, 0],
            other[:, 1],
            other[:, 2],
            np.sqrt(np.mean(peak[:, 3:6] ** 2, axis=1)),
            np.sqrt(np.mean(peak[:, 6:10] ** 2, axis=1)),
            np.log(rel[:, 0]),
            np.log(rel[:, 1:4]).mean(1),
            np.log(rel[:, 4:8]).mean(1),
            np.mean(harmonic[:, :4], 1),
            np.median(harmonic[:, 1:7], axis=1),
            rank[:, -2],
            rank[:, -3],
            rank[:, -4],
            np.min(scaled[:, :4], axis=1),
            np.median(scaled[:, 2:7], axis=1),
            support,
            disp,
            contrast,
            amp[nearest] * np.minimum(lower[:, 0] * 6, 1),
            np.minimum(1, np.mean(scaled[:, 6:11], axis=1)),
            np.max(amp) * np.ones(len(amp)),
        ]
    )
    return sig


def _weighted_med(x, w):
    i = np.argsort(x)
    return x[i[np.searchsorted(np.cumsum(w[i]), max(w.sum() / 2, 1e-18)).clip(0, len(i) - 1)]]


def _tracks(sr, x, z, pitches):
    """Per-note timbre, approximate direct-to-room pan, and note boundaries."""
    p = np.array(sorted(set(pitches)), dtype=int)
    if not len(p):
        return []
    f = _hz(p + z.cents / 100)
    h = np.arange(1, 21)
    freq = f[:, None] * h[None, :]
    # Nearest component of a competing source.
    delta = np.abs(freq[:, :, None] - np.maximum(1, np.round(freq[:, :, None] / f)) * f)
    delta[np.arange(len(f)), :, np.arange(len(f))] = np.inf
    gap = delta.min(axis=-1)
    relative = f[:, None] / f[None, :]
    related = (relative > 1.5) & (np.abs(relative / np.maximum(1, np.round(relative)) - 1) < 0.018)
    unexplained = np.min(np.where(related[:, None, :], np.inf, delta), axis=2)
    clarity = 1.0 - np.exp(-0.5 * (unexplained / (2.8 + 0.018 * freq)) ** 2)
    gap = np.minimum(unexplained, np.maximum(gap, 14.0))
    bands = z.band(freq, 0.014)
    power = np.mean(bands**2, axis=-1)
    amp = np.sqrt(power / max(1e-10, power.max()))
    pan_h = np.clip(10.0 * np.log10((bands[:, :, 0] + 1e-12) / (bands[:, :, -1] + 1e-12)), -7, 7)
    # Strong, isolated partials are more reliable than shared peaks.
    exclusivity = 1 - np.exp(-0.5 * (delta.min(axis=-1) / (2.4 + 0.018 * freq)) ** 2)
    valid = (freq < min(5700, sr * 0.45)) & (amp > 0.003)
    # A shared partial can still be useful when the competitor would be
    # a much higher harmonic. Estimate power dominance from the harmonic index.
    projected = np.maximum(1, np.round(freq[:, :, None] / f))
    competing = (h[None, :, None] / projected) ** 2.6
    competing *= np.exp(-0.5 * (delta / (1.7 + 0.012 * freq[:, :, None])) ** 2)
    dominance = 1.0 / (1.0 + np.sum(competing, axis=-1))
    weights = valid * np.minimum(1.0, amp**0.7 / 0.105) * (0.02 + dominance**1.65)
    weights *= np.where(freq < 180, 0.8, 1.0)
    # Estimate the spatial balance from both low and upper partials.
    position = np.array([_weighted_med(b, w + 1e-9) for b, w in zip(pan_h, weights)])
    scatter = np.array(
        [_weighted_med(np.abs(b - c), w + 1e-9) for b, w, c in zip(pan_h, weights, position)]
    )
    t = np.arange(z.a - 0.135, z.b + 0.165, 0.01)
    indices = np.round(t * sr).astype(int)
    tracks = np.zeros((len(f), len(h), len(t)))
    windows = np.array([0.09, 0.16, 0.29])
    win_id = np.searchsorted(windows, 1.82 / np.maximum(gap - 0.009 * freq, 1e-3)).clip(
        0, len(windows) - 1
    )
    for i, exp in enumerate(windows):
        k = np.nonzero((win_id == i) & valid)
        if not len(k[0]):
            continue
        w = int(sr * exp * 0.5)
        n = next_fast_len(max(2 * w, sr // 2))
        win = np.hanning(2 * w)[None, :, None]
        center = freq[k]
        offsets = np.round(center * n / sr).astype(int)
        spread = np.maximum(0, np.round(0.009 * center * n / sr)).astype(int)
        lo = np.maximum(1, offsets - spread)
        hi = offsets + spread + 1
        # Batch transform keeps memory bounded on long chords.
        for start in range(0, len(t), 72):
            idx = indices[start : start + 72, None] + np.arange(-w, w)[None, :]
            xx = x[idx.clip(0, len(x) - 1)] * win
            level = np.mean(np.abs(rfft(xx, n, axis=1)) ** 2, axis=-1)
            prefix = np.cumsum(level, axis=1)
            bandpower = prefix[:, hi - 1] - prefix[:, lo - 1]
            tracks[k[0], k[1], start : start + len(idx)] = np.maximum(0, bandpower.T) ** 0.5
    body = (t >= z.a + 0.065) & (t <= z.b - 0.08)
    if not np.any(body):
        body = (t >= z.a) & (t <= z.b)
    scales = np.percentile(tracks[:, :, body], 79, axis=2)
    norm = tracks / (scales[:, :, None] + 1e-8)
    wt = valid * np.minimum(1.0, amp**0.56 / 0.24) * (0.11 + exclusivity) / (h**0.45)
    wt *= np.where(freq < 180, 0.8, 1.0)
    wt = wt * (0.037 + exclusivity) * np.minimum(1.0, (amp + 0.003) / 0.056) / (h**0.48)
    wt /= np.maximum(1e-10, wt.sum(axis=1, keepdims=True))
    lines = np.sqrt((np.minimum(norm, 1.6) ** 2 * wt[:, :, None]).sum(axis=1))
    lines = ndi.gaussian_filter1d(lines, 1.4, axis=-1)
    ll = []
    for ix, m in enumerate(p):
        curve = lines[ix]
        active = (curve > 0.235) & (t >= z.a - 0.08) & (t <= z.b + 0.10)
        active = ndi.binary_opening(active, np.ones(6))
        first = z.a
        if active.any():
            k0 = np.argmax(active)
            # Centre of the first sustained attack, conditional on onset evidence.
            mx = np.max(curve[k0 : k0 + 13])
            crossing = k0 + np.argmax(curve[k0 : k0 + 13] >= mx * 0.53)
            first = t[crossing] - 0.022
        first = _delayed_entry(z, t, first, norm[ix], clarity[ix], amp[ix], valid[ix])
        falling = (curve > 0.44) & (t >= z.a) & (t <= z.b + 0.08)
        last = t[np.flatnonzero(falling)[-1]] + 0.03 if np.any(falling) else z.b
        if abs(first - z.a) < 0.065:
            first = 0.5 * first + 0.5 * (z.a - 0.003)
        if last < first + 0.11:
            last = z.b
        ll.append(
            dict(
                midi=int(m),
                pan=float(position[ix]),
                pan_spread=float(scatter[ix]),
                start=max(0.0, float(first)),
                end=min(len(x) / sr, float(last)),
                strength=float(np.sum(power[ix, :4]) ** 0.5),
                uniq=float(np.sum(weights[ix] * exclusivity[ix])),
            )
        )
    if len(ll) >= 3:
        anchor = np.percentile([v["end"] for v in ll], 65)
        for i, v in enumerate(ll):
            near = (t > anchor - 0.125) & (t < anchor - 0.035)
            mid = np.mean(lines[i, near]) if near.any() else 0.0
            if 0 < anchor - v["end"] < 0.48 and mid > 0.075:
                v["end"] = max(v["end"], float(anchor - 0.023))
    return ll


@lru_cache(maxsize=1)
def _params():
    here = Path(__file__).resolve().parent
    paths = (here / "sonority_s.npz", here / "acoustic.npz", here / "sdev" / "acoustic.npz")
    for path in paths:
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                return {k: data[k] for k in data.files}
    raise FileNotFoundError("Put acoustic.npz next to sonority_s.py or in its sdev directory.")


def _calibrate(z, feat=None):
    if feat is None:
        feat = _evidence(z)
    params = _params()
    X = np.clip((feat - params["mean"]) / params["std"], -5, 5)
    for i in range(3):
        X = X @ params["w%d" % i] + params["b%d" % i]
        if i < 2:
            X = np.tanh(X)
    return 1.0 / (1.0 + np.exp(-X[:, 0]))


def _tonal(z):
    power = z.power.mean(axis=1)
    band = power[round(45 / z.df) : round(1400 / z.df)]
    if not len(band) or band.sum() < 0.21 * power.sum() or band.max() <= 1e-10:
        return False
    # A broad, approximately flat spectrum is poor evidence for a choir.
    return np.exp(np.log(band / band.mean() + 1e-12).mean()) < 0.37


def _pick(z):
    if not _tonal(z):
        return np.array([], dtype=int)
    feat = _evidence(z)
    score = _calibrate(z, feat)
    level, root, focus = feat[:, 0], feat[:, 2], feat[:, 20]
    credible = (level > 0.035) & (root > 0.047) & (focus > -0.75)
    strong = (
        (score > 0.635)
        | ((score > 0.395) & (level > 0.19))
        | ((score > 0.48) & (focus > 0.78) & (root < 0.20))
    )
    k = np.flatnonzero(credible & strong)
    return _NOTES[np.sort(k[np.argsort(-score[k])[:8]])]


_ROLES = ("B", "T", "A", "S2", "S")
_CENTRES = np.array([42.5, 53.0, 61.0, 67.25, 71.5])
_WIDTH = np.array([4.6, 4.0, 3.7, 3.5, 4.0])
_LIMITS = np.array([[29, 52], [44, 63], [53, 70], [57, 78], [60, 87]])
_LAYOUTS = {n: [] for n in range(1, 9)}
for _counts in product(range(3), range(3), range(3), range(2), range(2)):
    if sum(_counts):
        _LAYOUTS[sum(_counts)].append((np.repeat(np.arange(5), _counts), np.asarray(_counts)))


def _infer_roles(chords):
    """Alternate register-constrained assignment and robust spatial fitting.

    Pans here are estimated from the recording. Both reversed and unordered
    seating are permitted. In mono the decision reduces to register and voicing.
    """
    if not any(chords):
        return [[] for _ in chords]
    centre = _CENTRES.copy()
    pan = np.zeros(5)
    spread = np.ones(5)
    observed = np.zeros(5)
    for iteration in range(4):
        best = []
        for chord in chords:
            if not chord:
                best.append([])
                continue
            real = np.array([v["midi"] for v in chord])
            x = np.array([v["pan"] for v in chord])
            noise = np.array([v["pan_spread"] for v in chord])
            q = np.array([v["uniq"] for v in chord])
            options = []
            for tags, cnt in _LAYOUTS[len(real)]:
                register = np.mean((real - centre[tags]) / (_WIDTH[tags] ** 2)) * 0.95
                register = np.clip(register * 8, -2.0, 2.0)
                delta = real - centre[tags] - register
                legato = 0.5 * np.sum((delta / _WIDTH[tags]) ** 2)
                beyond = np.maximum(0, np.maximum(_LIMITS[tags, 0] - real, real - _LIMITS[tags, 1]))
                legato += 0.4 * np.sum(beyond**2)
                # Four independent primary lines are the default. A division
                # uses one additional slot in the same vocal range.
                legato += np.dot((cnt == 0), [2.4, 2.3, 2.3, 0.0, 2.7])
                legato += np.dot((cnt == 2), [0.28, 0.30, 0.23, 0.0, 0.0])
                legato += 0.18 * cnt[3] + 2.7 * cnt[3] * (1 - cnt[4])
                repeated = np.diff(tags) == 0
                legato += 0.09 * np.sum(np.maximum(0, np.diff(real)[repeated] - 7) ** 2)
                confid = observed[tags] * np.clip((q + 1) / 2, 0.55, 1.0)
                miss = (x - pan[tags]) / np.sqrt(spread[tags] ** 2 + 0.42 * noise**2)
                legato += np.sum(np.minimum(3.0, 1.45 * np.log1p(0.5 * miss**2)) * confid)
                options.append((legato, tags))
            tags = min(options, key=lambda v: v[0])[1].copy()
            # Resolve nearby voice crossings only when the microphone balance
            # consistently separates the adjacent sections.
            if iteration > 0:
                for k in np.where((np.diff(tags) == 1) & (np.diff(real) <= 6))[0]:
                    pair = tags[k : k + 2]
                    if np.min(observed[pair]) < 0.9 or abs(np.diff(pan[pair])[0]) < 1.1:
                        continue

                    def match(order):
                        miss = (x[k : k + 2] - pan[order]) / np.sqrt(
                            spread[order] ** 2 + 0.35 * noise[k : k + 2] ** 2
                        )
                        register = (real[k : k + 2] - centre[order]) / _WIDTH[order]
                        return np.sum(
                            np.minimum(3.0, 1.65 * np.log1p(0.5 * miss**2)) + 0.35 * register**2
                        )

                    if match(pair[::-1]) + 0.7 < match(pair):
                        tags[k : k + 2] = pair[::-1].copy()
            best.append(tags)
        for role in range(5):
            group = [
                e
                for chords_i, tags in zip(chords, best)
                for e, r in zip(chords_i, tags)
                if r == role
            ]
            if not group:
                continue
            levels = np.array([v["pan"] for v in group])
            pitch = np.array([v["midi"] for v in group])
            var = np.array([v["pan_spread"] for v in group])
            estimate = np.median(levels)
            pan[role] = estimate
            observed[role] = min(1.0, len(group) / 3.0)
            spread[role] = np.clip(
                1.35 * np.median(np.abs(levels - estimate)) + 0.4 * np.median(var), 0.58, 1.65
            )
            strength = min(0.58, len(group) / 15)
            centre[role] = (
                _CENTRES[role] + np.clip(np.median(pitch) - _CENTRES[role], -4.0, 4.0) * strength
            )
    # A unison is one detected frequency but can be two independent staves.
    use_unisons = sum(len(ch) >= 4 for ch in chords) >= 2
    result = []
    for c, tags in zip(chords, best):
        voices = [[_ROLES[int(tag)]] for tag in tags]
        if use_unisons and len(c) == 3 and tags[0] == 0 and tags[-1] == 4:
            m = c[1]["midi"]
            middle = any(r in (1, 2) for r in tags)
            if middle and 55 <= m <= 62 and c[2]["midi"] - m >= 4 and m - c[0]["midi"] >= 6:
                expected = 0.5 * (pan[1] + pan[2])
                if abs(c[1]["pan"] - expected) < 1.3 + 0.5 * c[1]["pan_spread"] + 0.35 * abs(
                    pan[1] - pan[2]
                ):
                    voices[1] = ["T", "A"]
        result.append(voices)
    return result


def _events(groups):
    labels = _infer_roles(groups)
    result = []
    for chord, parts in zip(groups, labels):
        for point, roles in zip(chord, parts):
            for role in roles:
                result.append(
                    dict(
                        part=role,
                        midi=point["midi"],
                        start=round(point["start"], 3),
                        end=round(point["end"], 3),
                    )
                )
    return result


def label_chords(path, chords):
    """Label and time supplied (start, end, iterable of MIDI pitches) triples."""
    sr, x = _read(path)
    groups = []
    for a, b, notes in chords:
        a, b = max(0.0, float(a)), min(len(x) / sr, float(b))
        notes = sorted(set(int(n) for n in notes))
        if b - a < 0.08 or not notes:
            continue
        if len(notes) > 8:
            raise ValueError("The SATB layout supports two simultaneous pitches per section.")
        if notes[0] < 0 or notes[-1] > 127:
            raise ValueError("MIDI pitch must be in [0, 127].")
        z = _spectrum(sr, x, a, b)
        groups.append(_tracks(sr, x, z, notes))
    return _events(groups)


def transcribe(path):
    """Return distinct SATB events from an intermittent sustained-chord recording."""
    sr, x = _read(path)
    groups = []
    for a, b in _gate(sr, x):
        z = _spectrum(sr, x, a, b)
        groups.append(_tracks(sr, x, z, _pick(z)))
    return _events(groups)


def _delayed_entry(z, t, first, norm, clarity, amp, valid):
    """Search for a coordinated rise in upper harmonics, including octave doublings."""
    if z.b - z.a < 0.56 or first > z.a + 0.17:
        return first
    k = np.where((t > z.a + 0.155) & (t < z.b - 0.23))[0]
    if len(k) < 3:
        return first
    w = valid * np.minimum(1.0, amp / 0.024) * (0.06 + 0.94 * clarity)
    if w.sum() < 1.8:
        return first
    u = np.minimum(1.35, norm)
    # Evaluate a two-state change point using sustained level and local contrast.
    integ = np.cumsum(u, axis=1)
    begin = np.argmax(t > z.a + 0.055)
    end = np.argmax(t > z.b - 0.09)
    pre = (integ[:, k - 5] - integ[:, begin, None]) / np.maximum(1, k - begin - 5)
    post = (integ[:, end, None] - integ[:, k + 5]) / np.maximum(1, end - k - 5)
    rise = (integ[:, k + 15] - integ[:, k + 3]) / 12.0
    before = (integ[:, k - 3] - integ[:, k - 12]) / 9.0
    diff = np.clip((post - pre) / 0.65, 0, 1) * np.clip((rise - before) / 0.48, 0, 1)
    evidence = diff * np.clip((0.55 - pre) / 0.47, 0, 1)
    combined = (evidence * w[:, None]).sum(0)
    loc = np.argmax(combined)
    if combined[loc] < max(1.36, 0.205 * w.sum()):
        return first
    if (evidence[:, loc] > 0.44).sum() < 2:
        return first
    return t[k[loc]] - 0.017


def sonority_profile(path):
    """Report acoustic evidence for routing, without loading calibration weights.

    The stability score is a lower-quartile cosine similarity between the
    low partials of short frames and the pooled sonority. Scores near one
    indicate little pitch movement. Noise or locally moving harmony may have
    low scores. Callers should decide whether to use the chord pass.
    """
    sr, x = _read(path)
    regions = []
    for a, b in _gate(sr, x):
        z = _spectrum(sr, x, a, b)
        y = x[round(sr * a) : round(sr * b)]
        win = min(len(y), round(sr * 0.36))
        hop = max(1, win // 2)
        n = next_fast_len(max(win, sr))
        f = _hz(_NOTES + z.cents / 100)
        lo = np.maximum(1, np.floor((f * 0.978 - 1) * n / sr).astype(int))
        hi = np.minimum(n // 2, np.ceil((f * 1.022 + 1) * n / sr).astype(int))
        profile = []
        window = np.hanning(win)[:, None]
        for start in range(0, len(y) - win + 1, hop):
            power = np.mean(np.abs(rfft(y[start : start + win] * window, n, axis=0)) ** 2, axis=1)
            sums = power.cumsum()
            band = np.clip(sums[hi] - sums[lo - 1], 0, None)
            vec = np.sqrt(band)
            profile.append(vec / max(1e-12, np.linalg.norm(vec)))
        mean = np.mean(profile, axis=0)
        similarities = np.array(profile) @ (mean / max(1e-12, np.linalg.norm(mean)))
        regions.append(
            dict(
                start=float(a),
                end=float(b),
                tonal=bool(_tonal(z)),
                stability=round(float(np.percentile(similarities, 25)), 4),
            )
        )
    return regions
