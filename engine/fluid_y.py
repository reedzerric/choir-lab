"""Decode moving choral mixtures from acoustic probabilities and a stereo WAV.

The pitch model, tuning curve and clarity measurements are the regular front end.
This pass only reads those measurements and the recording. It has no pitch
sequence, meter, key or arrangement as input. Use infer(directory) to return
(notes, diagnostics). All decisions are estimates, especially near unisons.
"""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi, signal
from scipy.io import wavfile
from scipy.fft import rfft


DT = .04
PITCH = np.arange(32, 85)
HZ = 440 * np.exp2((PITCH - 69) / 12)
PART = ("B", "T", "A", "S", "S2")


def _clip(x):
    return np.clip(x, 0., 1.)


def _smooth(x, frames):
    return ndi.gaussian_filter1d(x, frames, axis=0, mode="nearest")


def _runs(x):
    return np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)


def _read(folder):
    rate, sig = wavfile.read(folder / "choir.wav", mmap=True)
    if sig.ndim == 1:
        sig = sig[:, None]
    x = sig[:, :2].astype("f")
    if len(x):
        x -= x.mean(axis=0)
    peak = np.max(np.abs(x), initial=0.)
    if peak <= 1e-7 or len(x) < rate * .1:
        return None, len(x) / rate
    x /= peak
    duration = len(x) / rate
    g = np.gcd(rate, 8000)
    x = signal.resample_poly(x, 8000 // g, rate // g, axis=0)
    return x, duration


def _blocks(x, width, hop, nfft, group=64):
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((width // 2, width // 2), (0, 0))), width, axis=0
    )[::hop]
    win = np.hanning(width).astype("f")
    for i in range(0, len(frames), group):
        z = rfft(frames[i:i + group] * win, nfft, axis=-1)
        yield i, z[:, 0], z[:, -1]


def _bands(z, lo, hi):
    # A prefix sum in float64 keeps very quiet partials above roundoff.
    power = np.cumsum(z, axis=1, dtype=float)
    t = np.arange(len(power))[:, None, None]
    return (power[t, hi] - power[t, lo - 1]).astype("f")


def _spectrum(x, shift):
    """Long-window stereo covariance of each tuned harmonic, by 40 ms frame."""
    nh = 8
    nfft = 4096
    n = len(shift)
    out = np.zeros((3, n, len(HZ), nh), "f")
    tonality = np.zeros(n, "f")
    for i, left, right in _blocks(x, 2400, 320, nfft):
        if i >= n:
            break
        b = slice(i, min(n, i + len(left)))
        freq = (np.exp2(shift[b, None, None] / 12) * HZ[None, :, None]
                * np.arange(1, nh + 1))
        radius = 1.55 + .012 * freq
        lo = np.ceil((freq - radius) * (nfft / 8000)).astype(int)
        hi = np.floor((freq + radius) * (nfft / 8000)).astype(int)
        lo = np.clip(lo, 1, nfft // 2)
        hi = np.clip(hi, lo, nfft // 2)
        L = np.abs(left[:len(freq)]) ** 2
        R = np.abs(right[:len(freq)]) ** 2
        C = (left[:len(freq)] * right[:len(freq)].conj()).real
        band = (L + R)[:, 31:591]
        ref = np.mean(band, axis=1)
        flatness = np.exp(np.mean(np.log(band + 1.e-8), axis=1)) / (ref + 1.e-8)
        tonality[b] = 1 - np.minimum(1., flatness)
        for k, value in enumerate((L + R, R - L, 2 * C)):
            out[k, b] = _bands(value, lo, hi) * (freq < 3900)
    return out, tonality


@dataclass
class Evidence:
    shift: np.ndarray
    raw: np.ndarray
    F: np.ndarray
    valid: np.ndarray
    score: np.ndarray
    amp: np.ndarray
    pan: np.ndarray
    parent: np.ndarray
    independent: np.ndarray
    stereo: float
    sparse: float
    corr: np.ndarray


def _evidence(folder, x):
    with np.load(folder / "evidence.npz") as e, np.load(folder / "post.npz") as p:
        shift = e["shift"]
        raw = .78 * e["raw"] + .22 * p["prob"]
        level = e["level"]
    with np.load(folder / "clarity.npz") as c:
        F, tune, snr = c["F"], c["tune"], c["snr"]
        agreement = np.nan_to_num(c["score"])

    (energy, diff, cross), tonal = _spectrum(x, shift)
    local = np.max(energy[:, :, :3], axis=(1, 2))
    ref = max(1.e-9, float(np.percentile(local, 85)), .06 * np.max(local))
    valid = (_clip((tonal - .43) / .44) * _clip(level / 2.)
             * _clip(np.sqrt(local / ref) / .085))
    amp = np.sqrt(energy / np.maximum(.02 * ref, _smooth(local, 1.5))[:, None, None])
    pan = diff / (energy + ref * 1.e-8)
    corr = cross / (energy + ref * 1.e-8)
    support = _clip((F - .014) / .093) * _clip((snr - 1.25) / 2.9)
    peak = support * _clip((.56 - np.abs(tune)) / .24)
    estimated = _smooth(raw, 1.) * peak
    certain = (estimated > .77) & (F > .13)
    if certain.sum() >= 6:
        # A low spatial noise floor is needed to use differences of pan to
        # rescue octave doublings. In diffuse rooms this evidence is weak.
        coherence = np.hypot(pan[:, :, 0][certain], corr[:, :, 0][certain])
        noise = float(np.median(np.sqrt(_clip((1. - coherence) * .5))))
        span = np.ptp(np.percentile(pan[:, :, 0][certain], [12, 88]))
        stereo = float(_clip((.088 - noise) / .073) * _clip((span - .045) / .24))
    else:
        noise = .2
        stereo = 0.

    # Is this a sparse set of nearly sinusoidal sources? A vocal model will
    # underestimate tones with no overtones of their own.
    good = valid > .7
    evidence_peak = np.median(np.max(raw[good], axis=1)) if np.any(good) else 1.
    sparse = float(_clip((.62 - evidence_peak) / .39))
    parent = np.zeros_like(raw)
    claims = np.zeros_like(raw)
    extra = np.zeros_like(raw)
    same = np.zeros_like(raw)
    for h in range(2, 18):
        d = int(np.rint(12 * np.log2(h)))
        q, p = slice(None, -d), slice(d, None)
        claim = _clip((estimated[:, q] - .19) / .48)
        parent[:, p] = np.maximum(parent[:, p], claim)
        claims[:, p] += claim
        if h > 5 or not stereo:
            continue
        # Suppress the stereo steering vector of the lower source. The
        # orthogonal energy measures a possible independent upper source
        # even when all of its partials coincide with the lower comb.
        v = pan[:, q, 0, None]
        remaining = .5 * (1 - v * pan[:, p, :4]
                          - np.sqrt(_clip(1 - v * v)) * corr[:, p, :4])
        fraction = np.sqrt(_clip(remaining))
        resid = fraction * amp[:, p, :4]
        audible = _clip((resid - max(.008, noise * 1.3)) / .042)
        separate = _clip((fraction - max(.026, noise * 2.8)) / .075)
        unique = _smooth(audible * separate, 1.)
        # A bright harmonic from an unrelated neighbor should not by itself
        # be taken as proof of an octave doubling.
        rescue = unique[:, :, 0] * (.44 + .56 * unique[:, :, 1:].max(axis=2))
        extra[:, p] = np.maximum(extra[:, p], claim * rescue * stereo)
        match = _clip((max(.028, noise * 2.) - fraction[:, :, 0]) / .022)
        same[:, p] = np.maximum(same[:, p], claim * match * stereo)

    strength = .87 * raw + .13 * agreement
    strength *= .54 + .46 * support
    strength -= .24 * same * _clip((.94 - raw) / .37)
    extra *= _clip(1 - (claims - parent))
    independent = _clip(.77 * extra + .36 * strength) * support
    strength = np.maximum(strength, independent)
    # A tuneful isolated fundamental can support a weak model prediction.
    clean = _clip((F - .08) / .27) * peak
    strength = np.maximum(strength, (.39 + .39 * sparse) * clean * (1 - parent * (1 - sparse)))
    score = _clip(strength) * valid[:, None]
    return Evidence(shift, raw, F, valid, score, amp, pan, parent, independent,
                    stereo, sparse, corr[:, :, 0].copy())

def _decode(score, price=1.45):
    """Two-state duration-penalized paths, one per candidate fundamental."""
    trace = np.empty_like(score)
    # A clear interruption should outweigh the lingering pitch window.
    reward = np.clip((score - .402) * np.where(score < .32, 1.6, 1.), -.63, .425)
    prior = -price
    for i, value in enumerate(reward):
        trace[i] = value + np.clip(prior, -price, 0.)
        prior = trace[i]
    active = np.zeros_like(score, dtype=bool)
    following = False
    for i in range(len(score) - 1, -1, -1):
        active[i] = trace[i] > -price * following
        following = active[i]
    return active


def _initial(e):
    active = _decode(e.score)
    notes = []
    for j, track in enumerate(active.T):
        for i, k in _runs(track):
            region = slice(i, k)
            mean = np.mean(e.score[region, j])
            if k - i < 4 or mean < .45:
                continue
            notes.append((int(i), int(k), int(j)))
    return sorted(notes)


def _envelopes(x, e):
    """Short-window amplitudes every 10 ms for independent boundary timing."""
    nfft = 2048
    n = 1 + len(x) // 80
    out = np.zeros((n, len(HZ), 6), "f")
    tuning = np.interp(np.arange(n) * .25, np.arange(len(e.shift)), e.shift)
    for i, l, r in _blocks(x, 800, 80, nfft):
        b = slice(i, i + len(l))
        freq = np.exp2(tuning[b, None, None] / 12) * HZ[None, :, None] * np.arange(1, 7)
        radius = 2.4 + .008 * freq
        lo = np.ceil((freq - radius) * (nfft / 8000)).astype(int)
        hi = np.floor((freq + radius) * (nfft / 8000)).astype(int)
        lo = np.clip(lo, 1, nfft // 2)
        hi = np.clip(hi, lo, nfft // 2)
        out[b] = _bands(np.abs(l) ** 2 + np.abs(r) ** 2, lo, hi) * (freq < 3900)
    return np.sqrt(out)


@dataclass
class Tone:
    start: float
    end: float
    midi: int
    score: float
    raw: float
    parent: float
    pan: float
    scatter: float
    strength: float


def _median(x, weight):
    idx = np.argsort(x)
    w = np.cumsum(weight[idx])
    return float(x[idx[np.searchsorted(w, w[-1] * .5)]])


def _boundary(curve, anchor):
    """Find a sustained rise nearest the putative start in a 10 ms envelope."""
    n = len(curve)
    candidates = np.arange(max(0, anchor - 10), min(n, anchor + 22))
    if not len(candidates):
        return float(anchor)
    # Penalize rises already present shortly before the candidate. A robust
    # slope still works when a quieter competing partial is already sounding.
    z = np.pad(curve.clip(0., 1.05), 12)
    p = np.r_[0., z.cumsum()]
    loc = candidates + 12
    gain = ((p[loc + 9] - p[loc + 2]) - (p[loc - 1] - p[loc - 8])) / 7
    slope = ((p[loc + 4] - p[loc]) - (p[loc] - p[loc - 4])) / 4
    gain = .62 * gain + .38 * slope
    top = int(np.argmax(gain - .00165 * (candidates - anchor - 7) ** 2))
    target = float(candidates[top])
    weight = _clip((gain[top] - .12) / .24)
    return float(weight * (target - 1.85) + (1. - weight) * (anchor + 4))


def _breaks(curve, normalized, weight, anchors, e, j, i, k, start):
    """Find physically separate attacks merged by the broad pitch posterior."""
    if k - i < 11:
        return []
    valley, _ = signal.find_peaks(-curve, distance=18, prominence=.23)
    proposed = []
    for t in valley:
        frame = round((t + start) / 4)
        if min(frame - i, k - frame) < 5 or min(t, len(curve) - t) < 17:
            continue
        before = slice(t - 17, t - 7)
        after = slice(t + 7, t + 17)
        sustained = min(np.mean(curve[before]), np.mean(curve[after]))
        if sustained < .23:
            continue
        bottom = np.mean(curve[t - 1:t + 2])
        # The surrounding ensemble may articulate a consonant or change pitch.
        # Require several harmonics of this pitch to confirm that it stopped.
        together = anchors[frame] >= 3
        limit = .54 if together else .27
        if bottom > limit * sustained:
            continue
        low = normalized[t - 1:t + 2].mean(0)
        high = np.minimum(normalized[before].mean(0), normalized[after].mean(0))
        corroborated = (low < high * (limit + .095)) & (high > .11)
        ratio = np.sum(weight * corroborated) / np.sum(weight)
        if ratio < .49 or (corroborated.sum() < 2 and bottom > .14 * sustained and
                           e.sparse < .5):
            continue
        proposed.append((bottom / sustained, frame))
    if e.stereo > .68:
        # A change of section on the same pitch can maintain total power.
        # Only trust a large, sustained pan jump in an unmasked fundamental.
        for frame in np.flatnonzero(anchors[i + 5:k - 4] >= 3) + i + 5:
            pan = e.pan[frame - 5:frame + 5, j, 0]
            if np.max(e.parent[frame - 4:frame + 4, j]) > .22:
                continue
            change = abs(np.mean(pan[:3]) - np.mean(pan[-3:]))
            if change > .195 and max(np.ptp(pan[:3]), np.ptp(pan[-3:])) < .07:
                proposed.append((1. - .55 * change, frame))
    cuts = []
    for _, frame in sorted(proposed):
        if not cuts or min(abs(frame - p) for p in cuts) >= 5:
            cuts.append(frame)
    return sorted(cuts)


def _measure(e, envelope, i, k, j, duration, anchors=None):
    """Measure a pitch using the least shared, well-supported harmonics."""
    n = len(envelope)
    h = np.arange(1, 7)
    hz = HZ[j] * h
    trim = min(3, (k - i - 2) // 3)
    core = slice(i + trim, k - trim)
    active = np.flatnonzero(e.score[core].mean(0) > .35)
    other = HZ[active[active != j]]
    if len(other):
        nearest = np.maximum(1., np.rint(hz[:, None] / other))
        delta = np.abs(hz[:, None] - nearest * other)
        compete = (h[:, None] / nearest) ** 1.8
        blur = np.exp(-.5 * (delta / (7. + .009 * hz[:, None])) ** 2) * compete
        room = 1 / (1. + 9 * blur.sum(1))
    else:
        room = np.ones(len(h))
    start, stop = max(0, i * 4 - 18), min(n, k * 4 + 18)
    amp = envelope[start:stop, j]
    body = amp[max(0, (i + trim) * 4 - start):max(1, (k - trim) * 4 - start)]
    scale = np.percentile(body, 71, axis=0) + 1.e-8
    rel = scale / np.max(scale)
    weight = room * _clip((rel - .01) / .075) * rel ** .44 / h ** .5
    if weight.sum() < 1.e-7:
        return None
    normalized = np.minimum(1.35, amp / scale)
    curve = (normalized @ weight) / weight.sum()
    if anchors is not None:
        # Rapid returns to an earlier pitch can merge through a different
        # intervening note. Recover both sides only across a sustained lull.
        intervals = []
        cursor = i
        for left, right in _runs(curve < .23):
            end = round((start + left + 5) / 4)
            begin = round((start + right - 5) / 4)
            if right - left < 10 or end - cursor < 5 or k - begin < 5:
                continue
            if left < 12 or right + 12 > len(curve):
                continue
            if min(curve[left-12:left].mean(), curve[right:right+12].mean()) < .46:
                continue
            intervals.append((cursor, end))
            cursor = begin
        if intervals:
            return [_measure(e, envelope, a, b, j, duration)
                    for a, b in intervals + [(cursor, k)]]
        cuts = _breaks(curve, normalized, weight, anchors, e, j, i, k, start)
        if cuts:
            return [_measure(e, envelope, a, b, j, duration)
                    for a, b in zip([i] + cuts, cuts + [k])]
    first = _boundary(curve, i * 4 - 2 - start)
    last = len(curve) - _boundary(curve[::-1], stop - (k * 4 - 2))
    if last - first < 9:
        return None
    a = max(0., (start + first) * .01)
    b = min(duration, (start + last) * .01)
    if b - a < .115:
        return None
    spatial = e.pan[core, j, :6].ravel()
    w = (e.amp[core, j, :6] ** .44 * weight[None, :]).ravel()
    pan = _median(spatial, w)
    scatter = _median(abs(spatial - pan), w)
    return Tone(float(a), float(b), int(PITCH[j]), float(e.score[core, j].mean()),
                float(e.raw[core, j].mean()), float(e.parent[core, j].mean()),
                pan, scatter, float(e.F[core, j].mean()))


def _tones(e, x, duration):
    envelope = _envelopes(x, e)
    initial = _initial(e)
    anchors = np.zeros(len(e.score), int)
    for i, k, j in initial:
        for center in (i + 2, k - 2):
            anchors[max(0, center - 3):center + 4] += 1
    notes = []
    for i, k, j in initial:
        result = _measure(e, envelope, i, k, j, duration, anchors)
        notes.extend(result if isinstance(result, list) else [result])
    return sorted([note for note in notes if note is not None], key=lambda t: (t.start, t.midi))


_CENTER = np.array([45., 55., 62., 70.5])
_RANGES = np.array([[31, 57], [42, 66], [50, 73], [56, 86]])


def _snapshots(notes):
    """Active pitches at each note's center, in ascending pitch order."""
    active = []
    j = 0
    for i in sorted(range(len(notes)), key=lambda k: notes[k].start + notes[k].end):
        t = .5 * (notes[i].start + notes[i].end)
        while j < len(notes) and notes[j].start < t:
            active.append(j)
            j += 1
        active = [k for k in active if notes[k].end > t]
        live = [k for k in active if min(t - notes[k].start, notes[k].end - t) > .04]
        yield i, sorted(live, key=lambda k: notes[k].midi)


def _layout(size):
    from itertools import combinations, product
    if size < 4:
        return list(combinations(range(4), size))
    return [tuple(j for j, n in enumerate(counts) for _ in range(n))
            for counts in product((1, 2), repeat=4) if sum(counts) == size]


_LAYOUTS = [_layout(n) for n in range(9)]


def _model(notes, stereo):
    """Anchor identities in spaced-out snapshots, then estimate actual seating."""
    seed = [[] for _ in range(4)]
    counts = []
    for i, live in _snapshots(notes):
        n = len(live)
        if not n or n > 8 or i not in live:
            continue
        counts.append(n)
        costs = []
        for roles in _LAYOUTS[n]:
            cost = 0.
            for pos, (j, r) in enumerate(zip(live, roles)):
                tone = notes[j]
                cost += .012 * (tone.midi - _CENTER[r]) ** 2
                if pos and roles[pos - 1] == r:
                    prev = notes[live[pos - 1]]
                    cost += .049 * (tone.midi - prev.midi) ** 2
                    cost += stereo * min(2.8, 8. * abs(tone.pan - prev.pan))
            costs.append((cost, roles))
        label = min(costs)[1][live.index(i)]
        seed[label].append((i, min(1., n / 4) ** 3))
    centers = _CENTER.copy()
    pans = np.zeros(4)
    spreads = np.ones(4)
    confidence = np.zeros(4)
    for r, group in enumerate(seed):
        if not group:
            continue
        weight = np.array([w * notes[j].score * min(.9, notes[j].end - notes[j].start)
                           for j, w in group])
        mid = np.array([notes[j].midi for j, _ in group])
        pan = np.array([notes[j].pan for j, _ in group])
        scatter = np.array([notes[j].scatter for j, _ in group])
        fit = min(.77, weight.sum() / 4)
        centers[r] += fit * np.clip(_median(mid, weight) - _CENTER[r], -6, 6)
        weight /= 1. + 4. * scatter
        pans[r] = _median(pan, weight)
        spreads[r] = max(.042, 1.53 * _median(abs(pan - pans[r]), weight)
                         + .52 * _median(scatter, weight))
        confidence[r] = min(1., weight.sum() / 2.) * (.42 + .58 * stereo)
    # Protect the register prior when the observed stereo positions coincide.
    if len(np.flatnonzero(confidence > .1)) >= 2:
        pan_span = np.ptp(pans[confidence > .1])
        confidence *= _clip(pan_span / .16)
    else:
        confidence[:] = 0.
    density = float(np.mean(np.asarray(counts) >= 5)) if counts else 0.
    return centers, pans, spreads, confidence, density


def _assign(notes, model, width=44):
    """Beam search over event-to-section assignments, including a discard option.

    Each section can hold two distinct fundamentals. Its two slots are
    interchangeable and sorted so histories with the same future coalesce.
    """
    from math import exp
    centers, pans, spreads, confidence, density = model
    split_cost = 2.68 - min(1.45, density * 2.3)
    beam = {(-1,) * 8: (0., None)}
    for i, tone in enumerate(notes):
        compact = {}
        a, b, m = tone.start, tone.end, tone.midi
        for state, best in beam.items():
            key = tuple(k if k >= 0 and notes[k].end > a - 1.45 else -1 for k in state)
            if key not in compact or best[0] > compact[key][0]:
                compact[key] = best
        spread = np.sqrt(spreads ** 2 + (.84 * tone.scatter) ** 2)
        spatial = np.minimum(3.85, 1.7 * np.log1p(.5 * ((tone.pan - pans) / spread) ** 2))
        beyond = np.maximum(0, np.maximum(_RANGES[:, 0] - m, m - _RANGES[:, 1]))
        cost = .0115 * (m - centers) ** 2 + .11 * beyond ** 2 + spatial * confidence
        quality = (1.58 + 1.69 * tone.score + 1.15 * tone.raw
                   + min(.58, b - a) - 3.5 * max(0., .29 - (b - a))
                   - .72 * tone.parent * max(0., 1. - 2.5 * tone.raw))
        options = [(q, float(quality - x)) for q, x in enumerate(cost) if x <= quality + 1.2]
        nxt = dict(compact)
        for state, (total, history) in compact.items():
            live = [(j // 2, notes[k]) for j, k in enumerate(state)
                    if k >= 0 and notes[k].end > a + .025]
            for q, value in options:
                j = 2 * q
                score = total + value
                for r, prev in live:
                    overlap = min(b, prev.end) - a
                    interval = m - prev.midi
                    factor = min(1., max(0., (overlap - .04) / .14))
                    if q == r:
                        score -= factor * (split_cost + .09 * max(0, abs(interval) - 6))
                    elif (q - r) * interval < 0:
                        score -= factor * (1.13 + .13 * abs(interval))
                best = -1.e15
                slot = None
                for pos in (j, j + 1):
                    k = state[pos]
                    if k < 0:
                        bonus = 0.
                    else:
                        prev = notes[k]
                        gap = a - prev.end
                        if gap < -min(.105, .34 * (prev.end - prev.start), .34 * (b - a)):
                            continue
                        distance = abs(m - prev.midi)
                        bonus = exp(-max(gap, 0.) / .64) * (
                            .55 - .084 * distance - .035 * max(0., distance - 5.))
                        if gap < 0.:
                            bonus += gap * 2.8
                    if bonus > best:
                        slot, best = pos, bonus
                if slot is None:
                    continue
                score += best
                state2 = state[:j] + (state[slot ^ 1], i) + state[j + 2:]
                if state2 not in nxt or score > nxt[state2][0]:
                    nxt[state2] = score, (i, q, history)
        beam = dict(sorted(nxt.items(), key=lambda kv: kv[1][0], reverse=True)[:width])
    out = []
    _, history = max(beam.values(), key=lambda v: v[0])
    while history is not None:
        i, q, history = history
        out.append((i, q))
    return out[::-1]


def _soprano_tracks(tracks):
    """Keep S above S2, including rank changes within a sustained pitch."""
    out = []
    for slot, row in enumerate(tracks):
        other = tracks[slot ^ 1]
        first = 0
        for tone in row:
            while first < len(other) and other[first]["end"] <= tone["start"]:
                first += 1
            a = tone["start"]
            label = None
            for pos in range(first, len(other)):
                v = other[pos]
                if v["start"] >= tone["end"]:
                    break
                lower = (tone["midi"], slot) < (v["midi"], slot ^ 1)
                part = "S2" if lower else "S"
                if label and label != part:
                    cut = .5 * (other[pos - 1]["end"] + v["start"])
                    out.append(dict(tone, start=a, end=cut, part=label))
                    a = cut
                label = part
            out.append(dict(tone, start=a, part=label or "S"))
    return out


def _render(notes, assigned):
    out = []
    for r in range(4):
        section = [notes[i] for i, q in assigned if q == r]
        tracks = [[], []]
        for tone in section:
            fits = [k for k, tr in enumerate(tracks) if not tr or tr[-1]["end"] <= tone.start + .075]
            if not fits:
                fits = [int(np.argmin([tr[-1]["end"] for tr in tracks]))]
            slot = min(fits)
            row = tracks[slot]
            if row:
                row[-1]["end"] = min(row[-1]["end"], tone.start)
            row.append(dict(start=tone.start, end=tone.end, midi=tone.midi, part=PART[r]))
        if r == 3:
            out.extend(_soprano_tracks(tracks))
        else:
            out.extend(tracks[0])
            out.extend(tracks[1])
    out.sort(key=lambda v: (v["start"], v["midi"], v["part"]))
    previous = {}
    for v in out:
        key = v["part"], v["midi"]
        v["start"] = round(float(v["start"]), 4)
        v["end"] = round(float(v["end"]), 4)
        if key in previous:
            previous[key]["end"] = min(previous[key]["end"], v["start"])
        previous[key] = v
    return [n for n in out if n["end"] - n["start"] > .085]


def _unisons(e, notes, model):
    """Test a missing section only when stereo supplies two independent signals."""
    centers, pans, spreads, confidence, _ = model
    reliable = (confidence > .55) & (spreads < .12)
    if e.stereo < .72 or reliable.sum() < 3:
        return []
    busy = np.zeros((len(e.score), 4), bool)
    for v in notes:
        q = min(3, PART.index(v["part"]))
        busy[int(v["start"] / DT):int(np.ceil(v["end"] / DT)), q] = True
    if np.mean(busy.sum(axis=1) == 4) < .23:
        return []
    out = []
    for v in notes:
        q = PART.index(v["part"])
        if q > 3 or not reliable[q]:
            continue
        j = v["midi"] - 32
        first, last = int(np.ceil(v["start"] / DT)), int(v["end"] / DT)
        if last - first < 5:
            continue
        sl = slice(first, last)
        pan = e.pan[sl, j, 0]
        corr = e.corr[sl, j]
        amp = e.amp[sl, j, 0]
        # Rank-one energy describes a single source with a fixed stereo pan.
        # Independent energy must persist in a clean, unmasked fundamental.
        independent = .5 * (1. - np.hypot(pan, corr))
        eligible = ((e.parent[sl, j] < .2) & (e.raw[sl, j] > .7)
                    & (independent > .00042) & (busy[sl].sum(axis=1) == 3))
        if eligible.sum() < 4:
            continue
        for r in (q - 1, q + 1):
            if not (0 <= r < 4 and reliable[r] and abs(centers[r] - v["midi"]) < 8):
                continue
            if abs(pans[q] - pans[r]) < .21:
                continue
            u, w = pans[q], pans[r]
            uq, wr = np.sqrt(1 - u*u), np.sqrt(1 - w*w)
            distance = 1 - u*w - uq*wr
            # In a direct stereo mix each projection cancels one seat. A
            # single source between the seats also needs a rank check above.
            ar = amp * np.sqrt(np.maximum(0., 1 - pan*u - corr*uq) / distance)
            aq = amp * np.sqrt(np.maximum(0., 1 - pan*w - corr*wr) / distance)
            good = (eligible & ~busy[sl, r] & (ar > .13) & (aq > .13)
                    & (ar < 1.8) & (aq < 1.8))
            if good.sum() < 4:
                continue
            # Fill brief interference nulls but never extend into another note.
            available = ~busy[sl, r]
            for lo, hi in _runs(available):
                yes = np.flatnonzero(good[lo:hi]) + lo
                if len(yes) < max(4, .53 * (hi - lo)):
                    continue
                a = max(v["start"], (first + max(lo, yes[0] - 1)) * DT)
                b = min(v["end"], (first + min(hi, yes[-1] + 2)) * DT)
                if b - a < .18:
                    continue
                out.append(dict(start=round(float(a), 4), end=round(float(b), 4),
                                part=PART[r], midi=v["midi"]))
                busy[first + lo:first + hi, r] = True
    return out


def _diagnostics(e, duration, tones, assigned, notes, model):
    """Acoustic routing evidence. Applicability is a heuristic, not a probability."""
    act = np.zeros_like(e.score, dtype=bool)
    for note in notes:
        i = int(np.ceil(note["start"] / DT))
        k = int(np.ceil(note["end"] / DT))
        act[i:k, note["midi"] - int(PITCH[0])] = True
    count = act.sum(axis=1)
    voice = count > 0
    n = max(1, int(voice.sum()))
    dense = float((count >= 3).sum() / n)
    # A change within a continuous sound is distinct from an isolated chord
    # after a silence. Suppress tiny gaps from asynchronous consonants.
    on = ndi.maximum_filter1d(voice, 3)
    connected = sum(k - i for i, k in _runs(on) if k - i >= 32)
    continuity = float(_clip(connected / n))
    # A staggered attack or release of one static chord is not a change of
    # harmony. Look for a new pitch replacing an old one within the phrase.
    changed = (np.any(act[8:] & ~act[:-8], axis=1)
               & np.any(act[:-8] & ~act[8:], axis=1))
    moving = changed & voice[8:] & voice[:-8] & ndi.minimum_filter1d(on, 9)[4:-4]
    movement = float(moving.sum() / n)
    confidence = float(np.mean([tones[i].score for i, q in assigned])) if assigned else 0.
    unresolved = sum(1 for i, q in assigned if tones[i].parent > .55 and tones[i].raw < .52)
    rating = (float(_clip((confidence - .41) / .37)) * float(_clip(dense / .48))
              * float(_clip(movement / .145)) * (.42 + .58 * continuity))
    reasons = []
    if not notes:
        reasons.append("No sustained pitched activity")
    if dense < .24:
        reasons.append("Little simultaneous three-part activity")
    if movement < .062:
        reasons.append("Little pitch movement within continuous sound")
    if continuity < .23:
        reasons.append("Mostly separated sounds")
    if confidence < .57:
        reasons.append("Weak agreement between pitch estimates and spectral peaks")
    flags = []
    if e.stereo < .35:
        flags.append("Weak stereo separation or a diffuse recording")
    if unresolved:
        flags.append("Potential overlap between overtones and fundamentals")
    if e.sparse > .5:
        flags.append("Very sparse overtone structure")
    applicable = bool(notes and rating >= .44 and dense >= .24 and movement >= .062)
    if not applicable and not reasons:
        reasons.append("Insufficient evidence for connected multi-part changes")
    return dict(applicable=applicable, applicability=round(rating, 4),
                reasons=reasons or ["Connected changing pitches with several simultaneous voices"],
                ambiguity_flags=flags, duration_s=round(duration, 4), events=len(notes),
                candidates=len(tones), active_s=round(float(voice.sum()) * DT, 3),
                mean_acoustic_score=round(confidence, 4), stereo_confidence=round(e.stereo, 4),
                connected_fraction=round(continuity, 4), moving_fraction=round(movement, 4),
                three_or_more_fraction=round(dense, 4), ambiguous_overtones=unresolved,
                sections={part: dict(center=round(float(model[0][r]), 2),
                                     pan=round(float(model[1][r]), 3))
                          for r, part in enumerate(PART[:4])})


def infer(folder):
    """Return plain JSON-compatible note events and acoustic routing diagnostics."""
    folder = Path(folder)
    x, duration = _read(folder)
    if x is None:
        return [], dict(applicable=False, applicability=0., events=0, candidates=0,
                        duration_s=round(duration, 4), active_s=0., mean_acoustic_score=0.,
                        stereo_confidence=0., connected_fraction=0., moving_fraction=0.,
                        three_or_more_fraction=0., ambiguous_overtones=0, sections={},
                        stereo_unisons=0,
                        reasons=["Silent or too short for a reliable pitch"], ambiguity_flags=[])
    e = _evidence(folder, x)
    tones = _tones(e, x, duration)
    model = _model(tones, e.stereo)
    assigned = _assign(tones, model)
    notes = _render(tones, assigned)
    unisons = _unisons(e, notes, model)
    notes.extend(unisons)
    notes.sort(key=lambda v: (v["start"], v["midi"], v["part"]))
    diagnostics = _diagnostics(e, duration, tones, assigned, notes, model)
    diagnostics["stereo_unisons"] = len(unisons)
    if unisons:
        diagnostics["ambiguity_flags"].append("Shared pitches inferred from stereo")
    return notes, diagnostics
