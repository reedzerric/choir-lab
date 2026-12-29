"""Blind stereo refinement of middle choral voices.

Run beside choir.wav, imitator_l.json, tenor_m.json, evidence.npz and
clarity.npz. pulse.npy, voice_g.json and combined_v4input.json are optional.
The two feature archives and pulse grid may instead be under v4/temp.
The file writes spatial_q.json and spatial_q_trace.json in its directory.

All classifications are self-supervised and recording-specific. The diagnostic
checks use withheld high-confidence audio hypotheses, never score labels.
"""
from pathlib import Path
from math import gcd
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.optimize import minimize
from scipy.signal import resample_poly
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
DT = .04
PARTS = ('S', 'S2', 'A', 'T', 'B')
M = np.arange(32, 85)
A, T, B = 2, 3, 4


def blur(x, sigma=3.):
    return ndi.gaussian_filter1d(np.asarray(x, dtype=np.float32), sigma, axis=0,
                                 mode='nearest')


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def at(t):
    return int(round(float(t) / DT))


def bounds(row):
    return at(row['start']), at(row['end'])


def active_notes(notes, n, step=DT):
    x = np.zeros((n, len(PARTS), len(M)), dtype=bool)
    for r in notes:
        left, right = (int(round(r[q] / step)) for q in ('start', 'end'))
        x[left:right, PARTS.index(r['part']), r['midi'] - M[0]] = True
    return x


def dense_regions(x):
    mixed = (x[:, :3].any((1, 2)) & x[:, 3:].any((1, 2))
             & (x.any(1).sum(1) >= 3))
    dense = ndi.maximum_filter1d(blur(mixed, 10) > .32, 91)
    for a, b in runs(dense):
        if b-a < 110:
            dense[a:b] = False
    return dense


def inputs(root):
    def notes(label):
        return json.loads((root / (label + '.json')).read_text(encoding='utf-8-sig'))

    def path(name):
        direct = root / name
        return direct if direct.exists() else root / 'v4/temp' / name

    seed = ([r for r in notes('imitator_l') if r['part'] in PARTS[:3]] +
            [r for r in notes('tenor_m') if r['part'] in PARTS[3:]])
    with np.load(path('evidence.npz'), allow_pickle=False) as data:
        z = {k: data[k].astype('f') for k in
             ('shift', 'raw', 'evidence', 'broad', 'peak', 'contrast', 'scale')}
    with np.load(path('clarity.npz'), allow_pickle=False) as data:
        z.update({k: data[k].astype('f') for k in
                  ('score', 'partial', 'direct', 'fundamental', 'snr', 'attack')})
    n = len(z['shift'])
    if any(v.shape != (n, len(M)) for k, v in z.items() if k != 'shift'):
        raise ValueError('Expected aligned feature arrays with MIDI 32..84 columns')
    alternatives = [active_notes(notes(name), n) for name in
                    ('voice_g', 'combined_v4input') if (root / (name+'.json')).exists()]
    tick_path = path('pulse.npy')
    ticks = (np.load(tick_path, allow_pickle=False).ravel()
             if tick_path.exists() else np.empty(0))
    if not np.all(np.isfinite(ticks)) or np.any(np.diff(ticks) <= 0):
        ticks = np.empty(0)
    return seed, z, alternatives, ticks


def measure(wav, shift):
    """Pool stereo covariance at the first eight harmonics of each pitch.

    An energy-normalized [channel difference, real cross-power, imaginary
    cross-power] vector keeps inter-channel phase. The complex coefficient
    interpolator rotates each bin to the centre of the analysis window.
    """
    fs, data = wavfile.read(wav)
    if data.ndim == 1:
        data = np.repeat(data[:, None], 2, axis=1)
    rate = 8000
    g = gcd(rate, fs)
    y = resample_poly(data[:, :2].astype('f'), rate // g, fs // g, axis=0)
    n = len(shift)
    if abs(n * DT - len(y) / rate) > .2:
        raise ValueError('Sound and features differ in length')
    size, hop, nfft = 2560, int(rate * DT), 8192
    y = np.pad(y, ((size // 2, size // 2 + 6*hop), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(y, size, axis=0)[::hop]
    win = np.hanning(size).astype('f')
    win *= 2 / win.sum()
    rotate = np.exp(2j*np.pi*(size//2)*np.arange(nfft//2+1)/nfft).astype('F')
    output = np.zeros((n, len(M), 8, 7), dtype='f')
    coeff = np.empty((n, len(M), 2), dtype='F')
    grid = 2**(np.linspace(-.65, .65, 15) / 12)
    for offset in range(0, n, 48):
        sl = slice(offset, min(n, offset+48))
        bins = 440*2**((M[None, :] + shift[sl, None] - 69)/12)*nfft/rate
        spec = rfft(frames[sl]*win, nfft, axis=-1, workers=2)*rotate
        row = np.arange(len(spec))[:, None]
        ix = bins.astype(int)
        frac = (bins-ix)[..., None]
        coeff[sl] = spec[row, :, ix]*(1-frac) + spec[row, :, ix+1]*frac
        a, b = spec[:, 0], spec[:, 1]
        pa, pb = np.abs(a)**2, np.abs(b)**2
        cross = 2*a*b.conj()
        p = pa + pb
        local = (p > np.roll(p, 1, axis=1)) & (p > np.roll(p, -1, axis=1))
        mat = np.stack([pa - pb, cross.real, cross.imag, p], axis=-1)
        for h in range(1, 9):
            center = bins[..., None]*h
            ids = np.clip(np.rint(center*grid).astype(int), 1, nfft//2)
            delta = (12*np.log2(ids/center)).astype('f')
            xx = mat[row[..., None], ids]
            smooth = np.exp(-.5*(delta/.26)**2)
            weight = xx[..., 3]*smooth
            mass = weight.sum(-1)+1e-12
            val = output[sl, :, h-1]
            val[..., :3] = (xx[..., :3]*smooth[..., None]).sum(-2)/mass[..., None]
            val[..., 3] = np.sqrt(mass/np.maximum(smooth.sum(-1), 1e-9))
            val[..., 4] = (weight*delta).sum(-1)/mass
            val[..., 5] = np.sqrt((weight*(delta-val[..., 4, None])**2).sum(-1)/mass)
            val[..., 6] = (weight*(.03+local[row[..., None], ids])).max(-1)/(weight.max(-1)+1e-12)
            val[ids[..., -1] >= nfft//2] = 0
    # Scale all amplitude floors relative to the recording, including float WAV.
    ref = np.percentile(output[:, :, 0, 3].max(1), 75)
    output[..., 3] *= 2800 / max(1e-9, ref)
    return output, phase_features(coeff)


def phase_features(coeff):
    def coherence(v, sigma):
        return np.hypot(blur(v.real, sigma), blur(v.imag, sigma))
    low = np.stack([coeff[:, :, 0], coeff[:, :, 1],
                    coeff[:, :, 0] + coeff[:, :, 1],
                    coeff[:, :, 0] - coeff[:, :, 1]], axis=-1)
    unit = low/(abs(low)+1e-9)
    out = []
    for d, h in ((12, 2), (19, 3)):
        prev = unit[:, :-d]**h
        curr = unit[:, d:].conj()
        direct = coherence(prev*curr, 5.5)
        lag = sum(coherence(np.roll(prev, k, axis=0)*curr, 5.5)
                  for k in (-4, -2, 2, 4))*.25
        sustained = coherence(prev*curr, 12)
        e, f = abs(low[:, :-d]), abs(low[:, d:])
        me, mf = blur(e, 6), blur(f, 6)
        cov = blur(e*f, 6) - me*mf
        std = np.sqrt(np.maximum(1e-10, blur(e*e, 6) - me**2) *
                      np.maximum(1e-10, blur(f*f, 6) - mf**2))
        x = np.stack([direct-lag, sustained, np.clip(cov/std, -1, 1)], axis=-1)
        out.append(np.pad(x.mean(-2), ((0, 0), (d, 0), (0, 0))))
    return out


def section_features(x, seed, z):
    """Downweight partials shared with other estimated fundamentals."""
    pan, real, imag, amp, tune, width, peak = np.moveaxis(x, -1, 0)
    f = amp[:, :, 0]
    occupied = seed.any(1) | ((z['raw'] > .7) & (z['scale'] > .8))
    amount = blur(occupied, 2.5)
    weights = np.zeros_like(amp)
    h = np.arange(1, 9)
    for d in range(-39, 40):
        if d == 0:
            continue
        order = h*2**(-d/12)
        distance = np.abs(12*np.log2(order / np.maximum(1, order.round())))
        possible = (distance < .9) & (order < 12.5)
        if not possible.any():
            continue
        key = slice(max(-d, 0), min(len(M), len(M)-d))
        other = slice(max(0, d), min(len(M), len(M)+d))
        strength = np.minimum(1., (2.2*h/order)**.9)
        kernel = np.exp(-.5*(distance/.45)**2)*possible*strength
        weights[:, key] += amount[:, other, None]*kernel
    rel = 1/(1 + 8*weights**2)
    rel *= np.minimum(1., amp/(np.maximum(f[..., None], 50)*.04 + 5))
    rel *= (.3 + .7*peak)*np.exp(-(tune/.36)**2)
    rel = blur(rel, 2)
    spatial, shape = [], []
    for v in (pan, real, imag):
        spatial.extend(blur(v[:, :, j], 4) for j in range(3))
        for low, high in ((0, 1), (1, 8), (1, 4), (4, 8)):
            w = rel[:, :, low:high]
            spatial.append(blur((v[:, :, low:high]*w).sum(2), 4)
                           / (blur(w.sum(2), 4) + .15))
        spatial.append(blur(v[:, :, 1:5].mean(2), 4))
        spatial.append(blur(v[:, :, 4:].mean(2), 4))
    ratio = np.log(np.maximum(amp, 1)) - np.log(np.maximum(f, 1))[..., None]
    for j in range(1, 6):
        shape.append(blur(ratio[:, :, j], 4))
        shape.append(blur(np.minimum(ratio[:, :, j], 1)*rel[:, :, j], 4))
    for j in range(2):
        shape += [blur(tune[:, :, j], 4), blur(abs(tune[:, :, j]), 4),
                  blur(width[:, :, j], 4)]
    shape += [blur((amp[:, :, 2:5].mean(2)+3)/(f+10), 4).clip(0, 3),
              blur(peak[:, :, 0], 4)]
    return np.stack(spatial+shape, -1)


def discriminant(x, pos, neg):
    if min(pos.sum(), neg.sum()) < 20:
        return np.zeros(pos.shape, dtype='f')
    a, b = x[pos], x[neg]
    ma, mb = a.mean(0), b.mean(0)
    cov = (np.cov(a.T) + np.cov(b.T))*.5
    ridge = np.maximum(np.diag(cov), 1e-6)
    coef = np.linalg.solve(cov + np.diag(ridge), ma-mb)
    return (x@coef.astype('f')) - .5*((ma+mb)@coef)


def auc(scores, pos, neg):
    if not pos.any() or not neg.any():
        return None
    a, b = scores[pos], np.sort(scores[neg])
    rank = .5*(np.searchsorted(b, a, side='left') + np.searchsorted(b, a, side='right'))
    return round(float(rank.mean() / len(b)), 4)


def section_models(x, seed, z, dense):
    feats = section_features(x, seed, z)
    single = (z['raw'] > .6) & (seed.sum(1) == 1)
    valid = ndi.minimum_filter1d(single, 7, axis=0) & dense[:, None]
    anchors = [valid & seed[:, part] & (M >= lo) & (M <= hi)
               for part, lo, hi in ((B, 39, 51), (T, 55, 59), (A, 60, 68))]
    result, report = {}, {}
    for key, pos, neg, pair in zip(('BT', 'TA'), anchors, anchors[1:], ((B, T), (T, A))):
        result[key] = discriminant(feats, pos, neg)
        result[key+'_spatial'] = discriminant(feats[:, :, :27], pos, neg)
        stats = {'counts': [int(pos.sum()), int(neg.sum())]}
        for name, held in (('pitch', M[None, :] % 4),
                           ('time', (np.arange(len(x))//200)[:, None] % 4)):
            mask = pos | neg
            part = np.broadcast_to(held, mask.shape)
            pred = np.zeros(mask.shape)
            for fold in range(4):
                train = part != fold
                ids = mask & ~train
                pred[ids] = discriminant(feats, pos & train, neg & train)[ids]
            stats[name+'_held_out_auc'] = auc(pred, pos, neg)
        stats['pan_auc'] = auc(feats[:, :, 0], pos, neg)
        # Compare like frequencies too. The fitting ranges exclude the
        # boundary notes for BT. TA can include one of the two labels and
        # is therefore descriptive only, never a validation measure.
        left, right = pair
        shared = seed[dense, left].any(0) & seed[dense, right].any(0)
        stats['same_midi_agreement'] = {}
        for k in np.flatnonzero(shared):
            single_note = (seed[:, :, k].sum(1) == 1) & dense
            first, second = (ndi.minimum_filter1d(single_note & seed[:, i, k], 5)
                             for i in pair)
            if min(first.sum(), second.sum()) < 20:
                continue
            stats['same_midi_agreement'][str(M[k])] = dict(
                counts=[int(first.sum()), int(second.sum())],
                events=[len(runs(first)), len(runs(second))],
                stereo_auc=auc(result[key+'_spatial'][:, k], first, second),
                combined_auc=auc(result[key][:, k], first, second))
        report[key] = stats
    return result, report


def acoustic_features(x, locks, z):
    pan, _, _, amp, tune, width, peak = np.moveaxis(x, -1, 0)
    f = amp[:, :, 0]
    lf = np.log(f+3)
    raw = blur(z['raw'], 2)
    env = blur(f, 3)/(ndi.maximum_filter1d(blur(f, 3), 21, axis=0)+20)
    nb = .5*(np.roll(f, 1, 1) + np.roll(f, -1, 1))
    sharp = lf - np.log(3+nb)
    norm = f/(ndi.maximum_filter1d(blur(f.max(1), 2), 13)[:, None]+50)
    frames = [raw, blur(z['evidence'], 2), z['peak'], z['contrast'], z['broad'],
              z['score'], z['partial'], z['direct'], z['fundamental'],
              np.log1p(z['snr']), np.log1p(20*norm), abs(tune[:, :, 0]),
              tune[:, :, 0], width[:, :, 0], peak[:, :, 0], sharp,
              .5*(np.roll(raw, 1, 1) + np.roll(raw, -1, 1)), env,
              np.roll(lf, -2, 0)-np.roll(lf, 2, 0), lf-blur(lf, 14),
              lf-np.log(1+amp[:, :, 1:].mean(2)), np.log((f+2)/(amp[:, :, 1]+2)),
              np.log1p(amp[:, :, 2]/(f+10)), abs(tune[:, :, 1]-tune[:, :, 0]),
              abs(tune[:, :, 2]-tune[:, :, 0])]
    parent = np.zeros_like(f)
    for d, lock in zip((12, 19), locks):
        par = np.roll(raw, d, 1)
        par[:, :d] = 0
        parent = np.maximum(parent, par)
        delta = abs(tune[:, :, 0] - np.roll(tune[:, :, 0], d, 1))
        frames.extend([par, par*(lf - np.roll(lf, d, 1)), par*pan[:, :, 0],
                       par*lock[:, :, 0], par*lock[:, :, 1], par*lock[:, :, 2],
                       par*delta, par*(pan[:, :, 0] - np.roll(pan[:, :, 0], d, 1)),
                       par*sharp])
    return blur(np.stack(frames+[parent], -1), 3)


def binary_model(x, pos, neg):
    if min(pos.sum(), neg.sum()) < 20:
        return np.zeros(pos.shape, dtype='f')
    samples = np.vstack([x[pos], x[neg]]).astype('d')
    y = (np.arange(len(samples)) < pos.sum()).astype('d')
    weights = np.where(y > .5, .5/pos.sum(), .5/neg.sum())
    mu = weights@samples
    sd = np.sqrt(weights@((samples-mu)**2)+1e-8)
    design = np.c_[np.ones(len(y)), (samples-mu)/sd]

    def obj(b):
        pred = design@b
        value = weights@(np.logaddexp(0, pred)-y*pred) + .0325*(b@b)
        grad = design.T@(weights*(expit(pred)-y)) + .065*b
        return value, grad

    best = minimize(obj, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not best.success:
        raise ArithmeticError('Could not fit the pitch classifier: '+best.message)
    b = best.x
    return x@(b[1:]/sd).astype('f') - float(mu@(b[1:]/sd)) + float(b[0])


def presence(x, locks, z, seed, dense, alternatives):
    """Estimate pitch support using other pitch classes as training examples."""
    feat = acoustic_features(x, locks, z)
    pitches = seed.any(1)
    seen = pitches.copy()
    for other in alternatives:
        seen |= other.any(1)
    valid = dense[:, None] & (M >= 44) & (M <= 68)
    pos = ndi.minimum_filter1d(pitches, 7, axis=0) & valid
    neg = (~ndi.maximum_filter1d(seen, 11, axis=0) & valid
           & ((z['evidence'] > .12) | (z['raw'] > .11)) & (z['scale'] > .68))
    pred = np.zeros(pos.shape, dtype='f')
    for fold in range(4):
        keep = M % 4 != fold
        pred[:, ~keep] = binary_model(feat, pos & keep, neg & keep)[:, ~keep]
    info = {'counts': [int(pos.sum()), int(neg.sum())],
            'pitch_held_out_auc': auc(pred, pos, neg)}
    return pred, info


def event(part, k, start, end):
    return dict(part=PARTS[part], midi=int(M[k]),
                start=round(float(start), 3), end=round(float(end), 3))


def rnd(x):
    return round(float(x), 3)


def ordered(rows):
    return sorted(rows, key=lambda r: (r['start'], PARTS.index(r['part']), -r['midi']))


def valid_rows(rows):
    """Catch collisions at exact event boundaries, including subframe offsets."""
    watch = [[] for _ in PARTS]
    for r in ordered(rows):
        p, k = PARTS.index(r['part']), r['midi']
        if not (r['end'] > r['start'] >= 0 and isinstance(k, int) and 0 <= k < 128):
            return False
        watch[p] = [(q, e) for q, e in watch[p] if e > r['start']+.0001]
        if any(q == k for q, e in watch[p]) or len(watch[p]) >= (1 if p < A else 2):
            return False
        watch[p].append((k, r['end']))
    return True


class Editor:
    """Conservative local changes with an immutable exterior and upper pair."""

    def __init__(self, notes, seed, z, alternatives, ticks, dense, x, locks, score, roles):
        self.base = list(notes)
        self.rows = list(notes)
        self.n = len(dense)
        self.seed = seed
        self.dense = dense
        self.z = z
        self.aux = np.mean(alternatives, axis=0) if alternatives else np.zeros_like(seed, dtype='f')
        self.ticks = ticks
        self.amp = blur(x[:, :, 0, 3], 2)
        self.pan = blur(x[:, :, 0, 0], 3)
        self.harm = x[:, :, :, 3]
        self.tune = x[:, :, :, 4]
        self.phase = locks[0][:, :, 1]
        self.roles = roles
        self.support = score
        self.log = []
        self.tests = []
        self.edges = np.array(sorted({r[k] for r in notes for k in ('start', 'end')}))
        self.period = float(np.median(np.diff(ticks))) if len(ticks) > 3 else .60
        self.sounding = seed.any(1)
        self.levels = []
        for k, m in enumerate(M):
            keep = self.sounding[:, k] & dense
            same_register = np.abs(M-m) <= 2
            pool = self.amp[:, same_register][self.sounding[:, same_register] & dense[:, None]]
            ref = np.median(pool) if len(pool) else 1e6
            self.levels.append(float(np.median(self.amp[keep, k])) if keep.sum() > 20 else ref)
        self.levels = np.maximum(self.levels, 1.)

    def line(self, part, k=None):
        return ordered([r for r in self.rows if r['part'] == PARTS[part]
                        and (k is None or r['midi'] == M[k])])

    def write(self, reason, remove, add, metrics=None):
        if any(r not in self.rows for r in remove):
            return False
        for row in remove + add:
            a, b = bounds(row)
            if (row['part'] in PARTS[:2] or not self.dense[a:b].all()
                    or not self.dense[int(np.floor(row['start']/DT + 1e-6)):
                                      int(np.ceil(row['end']/DT - 1e-6))].all()):
                return False
            if row['end'] - row['start'] < .18:
                return False
        trial = [r for r in self.rows if r not in remove] + add
        if not valid_rows(trial):
            return False
        self.rows = trial
        self.log.append(dict(reason=reason, removed=remove, added=add, evidence=metrics or {}))
        return True

    def snap(self, t, radius=.16):
        """Prefer contemporaneous entries and the measured beat grid."""
        u = float(t)
        points = []
        for times, bonus in ((self.ticks, 1.), (self.edges, 1.14)):
            for s in times[abs(times-u) <= radius]:
                beats = np.min(abs(self.ticks-s), initial=1.)
                votes = np.sum(abs(self.edges-s) < .07)
                cost = abs(s-u)/radius - .09*min(votes, 3) - .3*(beats < .08)
                points.append((cost/bonus, float(s)))
        return round(min(points, default=(0., u))[1], 3)

    def free(self, part, k, start, end, allowed=2):
        if end <= start:
            return False
        line = [r for r in self.line(part) if r['start'] < end and r['end'] > start]
        if any(r['midi'] == M[k] for r in line):
            return False
        starts = set([start] + [r['start'] for r in line if r['start'] > start])
        return all(sum(r['start'] <= u < r['end'] for r in line) < allowed for u in starts)

    def metrics(self, k, a, b):
        sl = slice(a, b)
        p = self.support[sl, k]
        f = self.amp[sl, k]
        strength = f.mean()/self.levels[k]
        prev = self.amp[max(0, a-10):a, k]
        before = np.mean(prev) if len(prev) else 0.
        slope = np.linspace(-.5, .5, len(f))
        decay = slope@np.log(f+1.)/max(slope@slope, .01)
        parent = np.zeros(b-a, dtype=bool)
        for d in (12, 19, 24):
            if k >= d:
                parent |= self.sounding[sl, k-d]
        return dict(support=rnd(p.mean()), peak_support=rnd(p.max()),
                    raw=rnd(self.z['raw'][sl, k].mean()),
                    direct=rnd(self.z['fundamental'][sl, k].mean()),
                    contrast=rnd(self.z['contrast'][sl, k].mean()),
                    level=rnd(strength), before_ratio=rnd(before/(f.mean()+1.)),
                    slope=rnd(decay), pan=rnd(self.pan[sl, k].mean()),
                    parent=rnd(parent.mean()), lock=rnd(self.phase[sl, k].mean()),
                    auxiliary=rnd(self.aux[sl, :, k].max(1).mean()),
                    bass_vs_tenor=rnd(self.roles['BT'][sl, k].mean()),
                    tenor_vs_alto=rnd(self.roles['TA'][sl, k].mean()))

    def boundary_roles(self):
        """Only transfer an entire note group when both estimates agree."""
        for src, dst, sign in ((T, B, 1), (B, T, -1)):
            for k in np.flatnonzero((M >= 52) & (M <= 55)):
                line = self.line(src, k)
                groups = []
                for r in line:
                    if not groups or groups[-1][-1]['end']+.08 < r['start']:
                        groups.append([])
                    groups[-1].append(r)
                for group in groups:
                    start, end = group[0]['start'], group[-1]['end']
                    a, b = at(start), at(end)
                    if b-a < 12 or not self.dense[a:b].all():
                        continue
                    full = sign*self.roles['BT'][a:b, k].mean()
                    image = sign*self.roles['BT_spatial'][a:b, k].mean()
                    if full < 2.6 or image < 1.15:
                        continue
                    context = active_notes(self.rows, self.n)[a:b]
                    if src == T:
                        available = context[:, T].sum(1) == 2
                    else:
                        available = context[:, B].sum(1) == 2
                    if available.mean() < .60:
                        continue
                    old = list(group)
                    revised = [dict(r, part=PARTS[dst]) for r in group]
                    # A decaying former vowel can briefly occupy a third slot.
                    # Trim only a measured drop under an independently entering note.
                    for r in self.line(dst):
                        if not (r['start'] < start < r['end'] < end):
                            continue
                        if r['end']-start > 1.5*self.period:
                            continue
                        aa, bb = bounds(r)
                        j = r['midi']-M[0]
                        if (context[:bb-a, dst].sum(1) < 2).all():
                            continue
                        if a <= aa:
                            continue
                        pre = self.amp[max(aa, a-12):a, j].mean()
                        tail = self.amp[a:bb, j].mean()
                        if tail < .44*pre and bb-a > 4:
                            old.append(r)
                            revised.append(dict(r, end=start))
                    self.write('section transfer supported by stereo and timbre',
                               old, revised, dict(discriminant=rnd(full), stereo=rnd(image),
                                                  midi=int(M[k])))

    def duplicates(self):
        """Prefer one tracked voice where a second label merely copies a turn."""
        for r in self.line(T):
            a, b = bounds(r)
            k = r['midi']-M[0]
            if not self.dense[a:b].all() or M[k] < 60:
                continue
            alto = self.seed[a:b, A, k].mean()
            second = (self.seed[a:b, T].sum(1) == 2).mean()
            if alto < .7 or second < .70:
                continue
            info = self.metrics(k, a, b)
            # A higher voice approaching by step with much weaker evidence
            # of a separate tenor deserves priority. Keep possible unisons
            # whenever the competing hypotheses also contain that tenor.
            agree = self.aux[a:b, T, k].mean()
            if info['tenor_vs_alto'] > -.25 or agree > .4:
                continue
            if not any(abs(x['end']-r['start']) < .22 and
                       1 <= abs(x['midi']-r['midi']) <= 4 for x in self.line(A)):
                continue
            self.write('single upper turn over a continuing tenor', [r], [], info)

    def semitone_turns(self):
        """Detect a sung step obscured by a broad neighboring pitch."""
        for r in self.line(T):
            a, b = bounds(r)
            k = r['midi']-M[0]
            if b-a < 34 or not self.dense[a:b].all():
                continue
            for j in (k-1, k+1):
                if self.z['scale'][a:b, j].mean() < .72:
                    continue
                diff = self.support[:, j] - self.support[:, k]
                # Compare multiple harmonics because a single peak can wander.
                ratios = np.log2((self.harm[:, j, :3]+10)/(self.harm[:, k, :3]+10))
                quality = blur(np.median(ratios, 1), 1.3)
                plausible = ((self.support[:, j] > 1.4) & (diff > 1.0)
                             & (quality > .26) & ~self.sounding[:, j])
                for u, v in runs(plausible[a:b]):
                    u, v = a+u, a+v
                    if v-u < 8 or u-a < 9 or b-v < 9:
                        continue
                    if self.support[u:v, k].min() > -.35 or diff[u:v].mean() < 2.7:
                        continue
                    if self.amp[u:v, j].mean() < .48*self.levels[j]:
                        continue
                    left = self.snap((u-2)*DT, .17)
                    right = self.snap((v+2)*DT, .17)
                    if right-left < .27 or min(left-r['start'], r['end']-right) < .27:
                        continue
                    changes = [dict(r, end=left), event(T, j, left, right), dict(r, start=right)]
                    self.write('temporary semitone step at several harmonics', [r],
                               changes, self.metrics(j, u, v))
                    break

    def bridges(self):
        """A separated chord member can continue under a moving neighbor."""
        for part in (A, T):
            for k in np.flatnonzero((M >= 52) & (M <= 67)):
                line = self.line(part, k)
                for r, s in zip(line, line[1:]):
                    if r not in self.rows or s not in self.rows:
                        continue
                    start, end = r['end'], s['start']
                    a, b = at(start), at(end)
                    if not 7 <= b-a <= 80 or not self.dense[a:b].all():
                        continue
                    if self.sounding[a:b, k].mean() > .13 or not self.free(part, k, start, end):
                        continue
                    info = self.metrics(k, a, b)
                    left = self.amp[max(0, a-10):a, k]
                    right = self.amp[b:b+10, k]
                    center = self.amp[a:b, k]
                    retained = center.mean()/max(1., .5*(left.mean()+right.mean()))
                    neighbor = self.seed[a:b, :, [k-1, k+1]].any(1).any(1).mean()
                    if neighbor > .22:
                        continue
                    if (info['support'] < .52 or info['direct'] < .72 or retained < .50
                            or info['level'] < .49 or center.min() < .36*center.mean()):
                        continue
                    # A brief trough between louder notes is consistent with
                    # two separate attacks and reverberation in the middle.
                    if (info['before_ratio'] > 1.45 and b-a < 18
                            and center.min() < .52*min(left.mean(), right.mean())):
                        continue
                    if info['parent'] > .5 and info['support'] < 1.2:
                        if info['auxiliary'] < .74 or info['lock'] > .35:
                            continue
                    info['retained_level'] = rnd(retained)
                    # Preserve a true second onset if there is a new attack.
                    rise = self.z['attack'][max(b-3, 0):b+4, k].max(initial=0)
                    if rise > .46:
                        self.write('sustain under another line until next attack', [r],
                                   [dict(r, end=end)], info)
                    else:
                        self.write('stereo-supported sustain across divisi', [r, s],
                                   [dict(r, end=s['end'])], info)

    def add_span(self, part, k, a, b, reason, info, occupied, allow_divisi):
        """Place a candidate on measured boundaries without losing subsections."""
        if b-a < 8:
            return False
        start, end = self.snap(a*DT), self.snap(b*DT)
        if end - start < .29:
            return False
        left = [r for r in self.line(part, k) if abs(r['end']-start) < .23]
        right = [r for r in self.line(part, k) if abs(r['start']-end) < .23]
        previous = min(left, key=lambda r: abs(r['end']-start)) if left else None
        following = min(right, key=lambda r: abs(r['start']-end)) if right else None
        if previous:
            start = previous['end']
        if following:
            end = following['start']
        # Match the exact end or start of a neighboring event if 40 ms
        # rasterization would create an accidental sliver of overlap.
        for r in self.line(part):
            if abs(r['end'] - a*DT) <= .024:
                start = r['end']
            if abs(r['start'] - b*DT) <= .024:
                end = r['start']
        if end-start < .28:
            return False
        if not self.free(part, k, start, end, 2 if allow_divisi else 1):
            return False
        if occupied[at(start):at(end), :, k].any(1).mean() > .1:
            return False
        old = []
        if previous:
            old.append(previous)
            start = previous['start']
        if following:
            old.append(following)
            end = following['end']
        return self.write(reason, old, [event(part, k, start, end)], info)

    def advance(self, k, a, b, info):
        """A moving tenor can start under a momentary upper duplicate."""
        if info['parent'] > .35 or info['support'] < .75:
            return False
        if info['before_ratio'] > .70 or info['direct'] < .77:
            return False
        following = [r for r in self.line(T, k) if abs(r['start']-b*DT) < .1]
        if not following:
            return False
        r = following[0]
        for s in self.line(T):
            if abs(s['end']-r['start']) > .08 or abs(s['start']-a*DT) > .18:
                continue
            aa, bb = bounds(s)
            j = s['midi']-M[0]
            if self.seed[aa:bb, A, j].mean() < .73:
                continue
            if self.roles['TA'][aa:bb, j].mean() > .2:
                continue
            if self.write('earlier tenor onset beneath a separate alto tone',
                          [r, s], [dict(r, start=s['start'])], info):
                return True
        return False

    def context_match(self, k, a, b):
        """Find other measured versions of the lower chord with this pitch.

        Exclude the candidate itself and all higher octave multiples from the
        comparison. Require a nonlocal match and similar channel balance.
        """
        keep = (M >= 38) & (M <= 60) & (M != M[k])
        for d in (12, 19, 24):
            keep &= M != M[k]+d
        ref = self.seed[:, T, k] & self.dense
        radius = max(1, round(1.6/DT))
        ref[max(0, a-radius):b+radius] = False
        if ref.sum() < 8:
            return 0.
        f = self.amp[:, keep]
        scale = np.maximum(np.percentile(f[self.dense], 90, axis=0), 100.)
        frame = np.minimum(f/scale, 1.)*.4 + self.z['raw'][:, keep]*.6
        frame *= self.z['scale'][:, keep]
        frame = blur(frame, 5)
        frame /= np.maximum(.2, np.linalg.norm(frame, axis=1, keepdims=True))
        gain = np.log(10+self.amp[:, k])
        delta = abs(gain[a:b, None] - gain[ref][None, :])
        pan = abs(self.pan[a:b, k, None] - self.pan[ref, k][None, :])
        match = frame[a:b]@frame[ref].T
        fit = match - .16*delta - .13*pan
        return float(np.mean(fit.max(1)))

    def octave_line(self, k, a, b, info, occupied):
        """Recover a long, octave-masked tenor with a comparable audible chord."""
        if (b-a < 36 or info['parent'] < .65 or info['direct'] < .76
                or info['level'] < .63 or info['raw'] < .26 or info['support'] < .04
                or info['peak_support'] < 1.15 or info['lock'] > .31
                or info['bass_vs_tenor'] > 1.35):
            return False
        if info['before_ratio'] > 1.38 or info['slope'] < -.79:
            return False
        if self.seed[a:b, B, k-12].mean() < .6:
            return False
        info['matched_chord'] = rnd(self.context_match(k, a, b))
        if info['matched_chord'] < .67:
            return False
        # A short breath or change of harmony may split the same masked note.
        free = occupied[:, T].sum(1) < 2
        changed = False
        for u, v in runs(free[a:b]):
            lo, hi = a+u, a+v
            if hi-lo < 24:
                continue
            if self.support[lo:hi, k].mean() < .03:
                continue
            changed |= self.add_span(T, k, lo, hi, 'sustained octave with repeated lower chord',
                                     dict(info), occupied, True)
        return changed

    def alto_line(self, k, a, b, info, occupied):
        # Filling a silent inner line and adding a second simultaneous alto
        # require different amounts of evidence. An empty slot alone is weak.
        free = ~occupied[:, A].any(1)
        if free[a:b].mean() > .48:
            for u, v in runs(free[a:b]):
                lo, hi = a+u, a+v
                if hi-lo < 10:
                    continue
                left = [r for r in self.line(A) if 0 <= lo*DT-r['end']+.025 < 1.4]
                right = [r for r in self.line(A) if 0 <= r['start']-hi*DT+.025 < 1.4]
                if not left or not right:
                    continue
                distance = min(abs(r['midi'] - M[k]) for r in left+right)
                fit = self.metrics(k, lo, hi)
                if fit['level'] < .35 or fit['direct'] < .71 or distance > 5:
                    continue
                if fit['support'] < -.48 or fit['peak_support'] < .60:
                    continue
                if fit['before_ratio'] > 1.6 and fit['slope'] < -.65:
                    continue
                if fit['parent'] > .5:
                    if fit['level'] < .66 or fit['lock'] > .38:
                        continue
                    if fit['support'] < .1 and fit['auxiliary'] < .28:
                        continue
                if fit['support'] < .05 and fit['auxiliary'] < .25:
                    continue
                if fit['tenor_vs_alto'] > 1.5 and fit['auxiliary'] < .48:
                    continue
                if fit['slope'] > 1.65:
                    # Discard the quiet interval before the actual entrance.
                    level = self.amp[lo:hi, k]
                    start = np.flatnonzero(level > .27*np.quantile(level, .85))
                    if len(start):
                        lo = min(hi-9, lo+int(start[0]))
                if self.add_span(A, k, lo, hi, 'interior alto gap with a direct peak',
                                 fit, occupied, False):
                    return True
        if (b-a < 17 or info['parent'] > .35 or info['support'] < .9
                or info['direct'] < .82 or info['level'] < .25
                or info['before_ratio'] > 1.12 or info['slope'] < -1.0):
            return False
        if info['auxiliary'] < .25 and info['support'] < 1.8:
            return False
        if info['tenor_vs_alto'] > .75 or info['raw'] < .28:
            return False
        return self.add_span(A, k, a, b, 'independent upper partials under alto divisi',
                             info, occupied, True)

    def candidates(self, occupied):
        """Hysteresis for starts and endings, with a small tolerance for dips."""
        present = occupied.any(1)
        for k in np.flatnonzero((M >= 52) & (M <= 67)):
            likely = blur(self.support[:, k], 1.5)
            weak = ((likely > -.90) & (self.amp[:, k] > .22*self.levels[k])
                    & (self.z['scale'][:, k] > .64))
            body = ndi.binary_closing(weak, structure=np.ones(12))
            body &= self.dense & ~present[:, k]
            for a, b in runs(body):
                if b-a < 10 or np.sum(likely[a:b] > .05) < 6:
                    continue
                yield int(k), int(a), int(b)

    def clear_notes(self):
        """Inspect pitches within each free portion of a divisi line.

        A strong unresolved fundamental can begin before a slot becomes
        available, or the salience track can include the preceding vowel.
        The channel evidence must be strong inside the accessible span.
        """
        occupied = active_notes(self.rows, self.n)
        for part, lo, hi in ((A, 59, 68), (T, 52, 61)):
            for k in np.flatnonzero((M >= lo) & (M <= hi)):
                available = occupied[:, part].sum(1) < (1 if part == A else 2)
                clear = available & ~occupied[:, :, k].any(1) & self.dense
                if part == T and M[k] >= 59:
                    clear &= occupied[:, A].any(1)
                support = blur(self.support[:, k], 1.4)
                candidate = ((support > -.25) & (self.z['scale'][:, k] > .64)
                             & (self.amp[:, k] > .16*self.levels[k]))
                body = ndi.binary_closing(candidate, structure=np.ones(9)) & clear
                for a, b in runs(body):
                    if b-a < 9 or support[a:b].max() < 1.7:
                        continue
                    # Remove the sparse part of a dying or entering note.
                    level = self.amp[a:b, k]
                    keep = np.flatnonzero((level > .26*np.quantile(level, .85))
                                          & (support[a:b] > .38))
                    if len(keep) < 7:
                        continue
                    a, b = max(a, a+keep[0]-2), min(b, a+keep[-1]+3)
                    if b-a < 9:
                        continue
                    m = self.metrics(k, a, b)
                    if m['support'] < 1.19 or m['raw'] < .43 or m['direct'] < .56:
                        continue
                    if m['level'] < .30 or m['before_ratio'] > 1.36:
                        continue
                    if m['slope'] < -1.18 and m['before_ratio'] > .75:
                        continue
                    adjacent = occupied[a:b, :, [k-1, k+1]].any((1, 2)).mean()
                    if adjacent > .24 and m['support'] < 2.65:
                        continue
                    # A measured partial of a continuing lower pitch must
                    # show independent motion, or unusually strong evidence.
                    if m['parent'] > .60 and m['support'] < 2.2:
                        if (m['lock'] > .38 or m['before_ratio'] > 1.0
                                or m['raw'] < .57 or m['level'] < .48):
                            continue
                    if part == T and m['bass_vs_tenor'] > 1.65:
                        if (occupied[a:b, B].sum(1) >= 2).mean() < .50:
                            continue
                    if part == A and M[k] <= 61 and m['tenor_vs_alto'] > 1.6:
                        continue
                    accept = self.add_span(part, k, a, b, 'direct peak in an available line',
                                           m, occupied, part == T)
                    if accept:
                        occupied = active_notes(self.rows, self.n)
                    self.tests.append(dict(midi=int(M[k]), part=PARTS[part],
                                           start=rnd(a*DT), end=rnd(b*DT),
                                           accepted=bool(accept), evidence=m,
                                           decision='accepted' if accept else 'boundary conflict'))

    def inner_unisons(self):
        """A second alto may be audible while two outer tracks coincide."""
        occupied = active_notes(self.rows, self.n)
        for k in np.flatnonzero((M >= 60) & (M <= 68)):
            duplicate = ((occupied[:, A] & occupied[:, T]).any(1)
                         | (occupied[:, 0] & occupied[:, 1]).any(1))
            support = blur(self.support[:, k], 1.3)
            candidate = (support > .15) & (self.z['scale'][:, k] > .64)
            body = (ndi.binary_closing(candidate, structure=np.ones(5))
                    & self.dense & ~occupied[:, :, k].any(1))
            for a, b in runs(body):
                if b-a < 14 or duplicate[a:b].mean() < .50:
                    continue
                if occupied[a:b, :, [k-1, k+1]].any((1, 2)).mean() > .15:
                    continue
                m = self.metrics(k, a, b)
                vote = self.aux[a:b, A, k].mean()
                if (m['support'] < 1.05 or m['raw'] < .28 or m['direct'] < .85
                        or m['level'] < .25 or m['peak_support'] < 1.8
                        or m['before_ratio'] > 1.15 or m['slope'] < -1.1
                        or m['tenor_vs_alto'] > -.40 or vote < .3):
                    continue
                if m['parent'] > .35 and (vote < .60 or m['lock'] > .29):
                    continue
                m['coincident_tracks'] = rnd(duplicate[a:b].mean())
                m['alto_vote'] = rnd(vote)
                if self.add_span(A, k, a, b, 'independent alto peak under coincident tracks',
                                 m, occupied, True):
                    occupied = active_notes(self.rows, self.n)

    def additions(self):
        occupied = active_notes(self.rows, self.n)
        for k, a, b in self.candidates(occupied):
            info = self.metrics(k, a, b)
            accepted = False
            reason = 'insufficient independent support'
            adjacent = occupied[a:b, :, [k-1, k+1]].any((1, 2)).mean()
            if adjacent > .22:
                reason = 'neighboring semitone can explain this peak'
            elif info['slope'] < -.8 and info['before_ratio'] > 1.3:
                reason = 'fading previous vowel'
            elif M[k] >= 59:
                accepted = self.alto_line(k, a, b, info, occupied)
            elif M[k] <= 57:
                accepted = self.advance(k, a, b, info)
                if not accepted:
                    accepted = self.octave_line(k, a, b, info, occupied)
                if (not accepted and info['support'] > .9 and info['raw'] > .45
                        and info['parent'] < .3 and info['level'] > .55
                        and info['before_ratio'] < .93 and info['slope'] > -.78
                        and info['bass_vs_tenor'] < 1.5):
                    accepted = self.add_span(T, k, a, b, 'independent tenor attack',
                                             info, occupied, True)
            if accepted:
                occupied = active_notes(self.rows, self.n)
            self.tests.append(dict(midi=int(M[k]), start=rnd(a*DT), end=rnd(b*DT),
                                   accepted=bool(accepted), evidence=info,
                                   decision='accepted' if accepted else reason))
        self.clear_notes()
        self.inner_unisons()


def decode(notes, z, alternatives, ticks, wav):
    """Return ordered event dictionaries and a JSON-compatible audit report."""
    if not valid_rows(notes):
        raise ValueError('Invalid initial event boundaries or duplicate voices')
    n = len(z['shift'])
    seed = active_notes(notes, n)
    dense = dense_regions(seed)
    x, locks = measure(wav, z['shift'])
    roles, stats = section_models(x, seed, z, dense)
    score, info = presence(x, locks, z, seed, dense, alternatives)
    editor = Editor(notes, seed, z, alternatives, ticks, dense, x, locks, score, roles)
    editor.boundary_roles()
    editor.duplicates()
    editor.semitone_turns()
    editor.bridges()
    editor.additions()
    for edit in editor.log:
        info0 = edit['evidence']
        if 'discriminant' not in info0:
            continue
        control = stats['BT']['same_midi_agreement'].get(str(info0['midi']))
        if (not control or min(control['events']) < 3
                or min(control['combined_auc'], control['stereo_auc']) < .60):
            edit['caution'] = 'Few or inconsistent same-pitch B/T examples. Check the section assignment.'
    result = ordered(editor.rows)
    if not valid_rows(result):
        raise ValueError('Part collision in final output')
    upper = lambda rows: [r for r in ordered(rows) if r['part'] in PARTS[:2]]
    if upper(result) != upper(notes):
        raise ValueError('Upper voices must remain unchanged')
    frame_delta = active_notes(result, 2*n, DT/2) != active_notes(notes, 2*n, DT/2)
    if frame_delta[~np.repeat(dense, 2)].any():
        raise ValueError('Edit outside a dense region')
    report = dict(
        method='stereo harmonic covariance, pitch-class cross-fitting and constrained local transcription',
        control=('AUC measures agreement with audio-derived labels. Only the held-out '
                 'tests exclude training examples. None measures score accuracy.'),
        hop_seconds=DT,
        dense_intervals=[[rnd(a*DT), rnd(b*DT)] for a, b in runs(dense)],
        section_classifier=stats,
        fundamental_classifier=info,
        input_count=len(notes), output_count=len(result),
        changed_seconds={p: rnd(frame_delta[:, i].any(1).sum()*DT/2)
                         for i, p in enumerate(PARTS)},
        edits=editor.log,
        candidates=editor.tests)
    return result, report


def main(root=ROOT):
    root = Path(root)
    result, report = decode(*inputs(root), root/'choir.wav')
    data = json.dumps(result, indent=2, allow_nan=False)
    diagnostic = json.dumps(report, indent=2, allow_nan=False)
    (root/'spatial_q.json').write_text(data+'\n', encoding='utf-8')
    (root/'spatial_q_trace.json').write_text(diagnostic+'\n', encoding='utf-8')
    print(f"{len(result)} notes, {len(report['edits'])} adjustments, "
          f"changed seconds {report['changed_seconds']}")


if __name__ == '__main__':
    main()
