"""Refine the times of an audio transcription without a reference or supplied pulse.

Reads choir.wav from a directory. The only optional cache is the tuning
trajectory named shift in evidence.npz (40 ms frames, in semitones).
Usage: python clock_ar.py FOLDER --input attacked.json --out OUTPUT_DIRECTORY
or:    from clock_ar import variants; results = variants(notes, folder)
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.optimize import isotonic_regression
from scipy.signal import resample_poly


DT = .01
MODES = ('arc', 'phrase', 'vowel', 'turn', 'free')


def _clip(x):
    return np.clip(x, 0., 1.)


def _smooth(x, s):
    return smooth(x, s, axis=0, mode='nearest')


def _power(folder):
    """Stereo power + an envelope emphasizing the noisy consonant band."""
    sr, a = wavfile.read(folder / 'choir.wav')
    if a.ndim == 1:
        a = a[:, None]
    duration = len(a) / sr
    if duration <= 0:
        raise ValueError('empty choir.wav')
    rate = 12000
    y = resample_poly(a.astype('f'), rate, sr, axis=0)
    del a
    y /= max(1.e-12, np.max(abs(y)))
    width, nfft = 1920, 2048
    win = np.hanning(width).astype('f')
    pad = np.pad(y, ((width//2, width//2), (0, 0)))
    bank = np.lib.stride_tricks.sliding_window_view(pad, width, axis=0)[::round(DT*rate)]
    freqs = np.fft.rfftfreq(nfft, 1./rate)
    top = np.searchsorted(freqs, 3650)
    out = np.empty((len(bank), top), dtype='f')
    noise = np.empty(len(bank), dtype='f')
    for j in range(0, len(bank), 100):
        ft = rfft(win * bank[j:j+100], nfft, workers=1)
        p = (ft.real**2 + ft.imag**2).mean(1)
        out[j:j+len(ft)] = p[:, :top]
        noise[j:j+len(ft)] = np.log(p[:, top:]+1.e-14).mean(1)
    out[:, freqs[:top] < 48] = 0.
    out = _smooth(out, 1.65)
    noise = _smooth(noise, 1.75)
    shift = np.zeros(1)
    if (folder / 'evidence.npz').exists():
        with np.load(folder / 'evidence.npz') as evidence:
            if 'shift' in evidence and len(evidence['shift']):
                shift = np.nan_to_num(evidence['shift'].astype(float))
    return out, freqs[:top], noise, shift, duration


def _period(x):
    """Dominant near-neighbor period. Use times of distinct note proposals."""
    t, c = np.unique(x, return_counts=True)
    grid = np.arange(.27, 1.131, .005)
    if len(t) < 3:
        return float(np.clip(np.median(np.diff(t)), .27, 1.13)) if len(t) == 2 else .6
    i = np.arange(len(t))
    j = i[:, None] + np.arange(1, min(7, len(t)))
    i, k = np.where(j < len(t))
    j = j[i, k]
    d = t[j]-t[i]
    w = (c[i]*c[j])**.32 / (1+.65*k)
    keep = (d > .21) & (d < 2.5)
    if not keep.any():
        return .6
    d, w = d[keep], w[keep]
    density = np.zeros_like(grid)
    for a in range(0, len(w), 2048):
        ratio = np.log(d[a:a+2048, None]/grid)
        density += w[a:a+2048] @ (np.exp(-.5*(ratio/.127)**2)
                     + .29*np.exp(-.5*((ratio-np.log(2.))/.118)**2))
    return float(grid[np.argmax(density)])


def _groups(t, midi, beat):
    """Group near-coincident starts while retaining real subdivisions."""
    order = np.argsort(t, kind='stable')
    groups = []
    for i in order:
        if not groups or t[i]-t[groups[-1][0]] > min(.24, .35*beat):
            groups.append([i])
        else:
            groups[-1].append(i)
    centers = []
    for g in groups:
        # One vote per distinct start and pitch, including unisons.
        z = np.unique(np.column_stack((t[g], midi[g])), axis=0)[:, 0]
        centers.append(.55*np.median(z)+.45*z.mean())
    return np.array(centers), [np.asarray(g, int) for g in groups]


def _crossings(x, levels, blur=.013):
    """Posterior densities of a sustained change for each independent band.

    x is a dimensionless observation where 0 and 1 correspond to the local
    left and right vowels. A threshold is tested against all frames on both
    sides using a bounded loss. A solitary spike rarely survives this test.
    """
    x = np.clip(x, -.15, 1.15)
    t = np.arange(len(x), dtype='f')[:, None]
    area = np.cumsum(x, axis=0) - .5*x
    out = []
    for q in levels:
        score = (t*q-area)*(DT/blur)
        like = np.exp(np.maximum(-24., score-score.max(0)))
        out.append(like/(like.sum(0)+1.e-20))
    return np.stack(out, axis=0)


def _weighted(density, weight, softcap=1.):
    """Integrate evidence within a pitch before combining simultaneous voices."""
    total = weight.sum()
    if total < 1.e-7:
        return np.zeros(density.shape[:-1])
    return np.sum(density*weight, axis=-1)/(total+softcap)


def _sample(x, off):
    return x[np.clip(np.arange(len(x))+off, 0, len(x)-1)]


def _novelty(p, noise, beat):
    """Pooled change of vowel spectrum and lift following an unvoiced sound."""
    lag = int(np.clip(round(.145*beat/DT), 5, 12))
    amp = _smooth(np.sqrt(p+1e-10), 2.8)
    power = np.sum(amp**2, axis=1)
    db = 10*np.log10(power+1.e-10)
    voice = _clip((db-np.percentile(db, 78)+43)/24)
    # Root compression lets changes in weaker formants matter. Use bands
    # wider than a single FFT bin to reject frequency jitter inside vowels.
    n = p.shape[1]//4
    bands = np.sqrt(amp[:, :n*4].reshape(len(p), n, 4).sum(2)+1.e-8)
    bands /= np.linalg.norm(bands, axis=1, keepdims=True)+1.e-7
    l, r = _sample(bands, -lag), _sample(bands, lag)
    dist = np.sum((r-l)**2, axis=1)
    left = np.sum((l-_sample(bands, -3*lag))**2, axis=1)
    right = np.sum((r-_sample(bands, 3*lag))**2, axis=1)
    color = _clip((dist-.27*(left+right)-.014)/.18)
    rebound = _clip((_sample(db, lag)-_sample(db, -lag)+.5)/10)
    fall = _clip((_sample(db, -3*lag)-_sample(db, -lag)+.5)/9)
    hiss = _clip((_sample(noise, -lag)-_sample(noise, lag)-.5)/3.3)
    e = .39*color+.29*rebound+.20*rebound*fall+.12*hiss
    return _smooth(e*_sample(voice, lag), 2.2)


def _templates(p, freq, f0):
    """Harmonic masks, with loss of ownership for shared or adjacent partials."""
    h = np.arange(1, 10)
    f = (f0[:, None]*h).ravel()
    width = np.hypot(4.3, .015*f)
    # Samples from an incomplete harmonic at Nyquist must not borrow
    # energy from the last complete one.
    active = f < freq[-1] - width
    centers = np.rint(f/freq[1]).astype(int)
    offsets = np.arange(-int(np.ceil(np.max(width[active], initial=5)*2.4/freq[1])),
                        int(np.ceil(np.max(width[active], initial=5)*2.4/freq[1]))+1)
    bins = np.clip(centers[:, None]+offsets, 0, len(freq)-1)
    mask = np.exp(-.5*((freq[bins]-f[:, None])/width[:, None])**2)
    mask *= active[:, None]
    mask = mask.astype('f')
    mask[mask < .05] = 0
    # Track how much of each partial is uniquely explained by this pitch.
    overlap = np.bincount(bins.ravel(), weights=mask.ravel(), minlength=len(freq))
    responsibility = np.exp(-1.65*np.maximum(0., overlap[bins]-mask))
    own = (mask*responsibility).sum(1)/(mask.sum(1)+1.e-7)
    mask *= .24+.76*responsibility
    mat = np.zeros((len(f), len(freq)), dtype='f')
    mat[np.arange(len(f))[:, None], bins] = mask
    amp = np.sqrt(np.maximum(0., p@mat.T) + 1.e-12)
    return amp, own, np.tile(h, len(f0))


def _event(audio, novelty, c, beat, gap0, gap1, before, after, start_pitches):
    """Measure births, withdrawals, vowel color changes, and repeated vowels."""
    power, freq, _, shift, _ = audio
    radius = int(np.clip(round(.64*beat/DT), 20, 53))
    t = np.arange(-radius, radius+1)
    ix = np.clip(round(c/DT)+t, 0, len(power)-1)
    time = (round(c/DT)+t)*DT
    left = max(.105, min(.51*beat, .55*gap0))
    right = max(.105, min(.51*beat, .55*gap1))
    a = (t*DT < -.55*left) & (t*DT > -1.23*left)
    b = (t*DT > .52*right) & (t*DT < 1.20*right)
    if not a.any():
        a[:3] = True
    if not b.any():
        b[-3:] = True
    mids = np.array(sorted(before | after | start_pitches))
    tuning = np.interp(c/.04, np.arange(len(shift)), shift)
    f0 = 440*2**((mids+tuning-69)/12)
    amp, own, h = _templates(power[ix], freq, f0)
    notes = np.repeat(mids, len(h)//len(mids))
    rise = np.isin(notes, list(after-before))
    fall = np.isin(notes, list(before-after))
    repeated = np.isin(notes, list(start_pitches & before & after))
    u, v = np.median(amp[a], axis=0), np.median(amp[b], axis=0)
    hi = np.maximum(u, v)
    # Local floor and contrast suppress unvoiced and intermittent leakage.
    floor = max(1.e-5, hi.max()*.013)
    contrast = np.abs(v-u)/(v+u+floor)
    salience = _clip((hi/floor-.62)/5.2)
    weight = (.16+.84*own)*salience/h**.66
    ratio = _clip((contrast-.11)/.56)
    quality = weight*ratio
    move = (rise & (v > u)) | (fall & (v < u))
    sign = np.where(v >= u, 1., -1.)
    x = sign[None, :]*(amp-u)/(np.abs(v-u)+floor*.05)
    cand = _crossings(x, (.26, .52, .76))
    attack = np.zeros(cand.shape[:2])
    release = np.zeros_like(attack)
    vowel = np.zeros_like(attack)
    for m in mids:
        row = notes == m
        if m in after-before:
            attack += _weighted(cand, quality*row*move, .71)
        elif m in before-after:
            release += _weighted(cand, quality*row*move, .71)
        elif m in start_pitches:
            # Timbre can move in either direction on a repeated pitch.
            vowel += _weighted(cand, quality*row, 1.05)
    # A repeated vowel may have identical spectra on each side. Measure an
    # amplitude minimum followed by a durable recovery within the same band.
    lag = int(np.clip(round(.145*beat/DT), 5, 12))
    z = amp/(np.minimum(u, v)+floor)
    valley = _clip((.86-_sample(z, -lag))/.72)
    lift = _clip((_sample(z, lag)-_sample(z, -lag)-.06)/.79)
    settled = _clip(_sample(z, 2*lag)/.69)
    seen = _clip((np.minimum(u, v)/floor-.66)/4.5)
    dip = _weighted(valley*lift*settled, seen*weight*repeated, .58)
    dip = _smooth(dip, 2.3)
    # Suppress a second event entering the search area on short subdivisions.
    outer = np.minimum(.79*beat, np.where(t < 0, gap0, gap1)*.60)
    decay = np.exp(-.5*(np.maximum(0., abs(t)*DT-outer)/.045)**2)
    return dict(time=time, attack=attack*decay, release=release*decay,
                color=vowel*decay, dip=dip*decay, novelty=novelty[ix]*decay)


def _records(notes, folder):
    start = np.array([r['start'] for r in notes], float)
    end = np.array([r['end'] for r in notes], float)
    midi = np.array([r['midi'] for r in notes], float)
    part = np.array([r['part'] for r in notes])
    if not np.isfinite(np.c_[start, end, midi]).all() or np.any(start < 0) or np.any(end <= start):
        raise ValueError('expected finite, ordered, nonnegative note times')
    beat = _period(start)
    c, groups = _groups(start, midi, beat)
    audio = _power(folder)
    novelty = _novelty(audio[0], audio[2], beat)
    if end.max() > audio[-1]+.5:
        raise ValueError('note bounds exceed the recording by over 0.5 s')
    records = []
    gaps = np.r_[beat, np.diff(c), beat]
    for j, g in enumerate(groups):
        l = c[j]-min(.34*beat, .45*gaps[j])
        r = c[j]+min(.34*beat, .45*gaps[j+1])
        before = set(midi[(start < l) & (end >= l)])
        after = set(midi[(start < r) & (end >= r)])
        rec = _event(audio, novelty, c[j], beat, gaps[j], gaps[j+1],
                     before, after, set(midi[g]))
        records.append(rec)
    # Independent releases need their own evidence at the old pitch. A
    # release exactly joined to a same-part start is tied at projection.
    heads = set(zip(part, start))
    cutoffs = {}
    for t in sorted({t for p, t in zip(part, end) if (p, t) not in heads}):
        before = set(midi[(start < t-.25*beat) & (end >= t-.25*beat)])
        after = set(midi[(start < t+.25*beat) & (end >= t+.25*beat)])
        if not before-after:
            cutoffs[t] = t
            continue
        rec = _event(audio, novelty, t, beat, beat, beat, before, after, set())
        offset = rec['time']-t
        p = (.72*rec['release'][1]+.28*rec['release'][2])
        p *= np.exp(-.5*(offset/(.24*beat))**2)
        cutoffs[t] = t + np.dot(p, offset)/(.24+p.sum())
    return dict(centers=c, groups=groups, beat=beat, duration=audio[-1],
                start=start, end=end, midi=midi, part=part, records=records,
                cutoffs=cutoffs)


def _phase_offsets(time, scores, centers, beat):
    """Learn relative delays among cues using well-supported joint changes."""
    kinds = scores.shape[1]
    radius = np.clip(.32*beat, .11, .25)
    z = scores*np.exp(-.5*((time[:, None, :]-centers[:, None, None])/radius)**2)
    strength = z.sum(2)
    mean = ((time-centers[:, None])[:, None, :]*z).sum(2)/(strength+1.e-8)
    # Pairwise robust differences allow two cues to be calibrated even if
    # they usually occur at different events, by way of the pooled novelty.
    eq = np.eye(kinds)
    eq[0, 0] = 1.e4
    rhs = np.zeros(kinds)
    for a in range(kinds):
        for b in range(a):
            w = _clip(strength[:, a]/.38)*_clip(strength[:, b]/.38)
            d = mean[:, a]-mean[:, b]
            for _ in range(3):
                m = np.dot(w, d)/(1.e-7+w.sum())
                w = w / np.hypot(1., (d-m)/.083)
            u = np.eye(kinds)[a]-np.eye(kinds)[b]
            eq += w.sum()*np.outer(u, u)
            rhs += u*np.dot(w, d)
    return np.linalg.solve(eq, rhs).clip(-.12, .12)


def _local_phase(time, birth, centers, beat):
    """Leave-one-out phase prior from nearby, unambiguous births.

    Previous event proposals can sit on a mixture of consonants, vowel rises,
    or chord changes. Learn how these relate to the target sound locally.
    """
    offsets = time-centers[:, None]
    p = birth*np.exp(-.5*(offsets/(.36*beat))**2)
    support = p.sum(1)
    p = p/(support[:, None]+1.e-10)
    mu = (p*offsets).sum(1)
    sigma = np.sqrt((p*(offsets-mu[:, None])**2).sum(1))
    trust = _clip(support/.58)*_clip((.22*beat-sigma)/(.11*beat))
    background = (trust@mu)/(3.+trust.sum())
    drift = np.zeros_like(mu)
    for i, t in enumerate(centers):
        lo, hi = np.searchsorted(centers, [t-28*beat, t+28*beat])
        w = trust[lo:hi]*np.exp(-.5*((centers[lo:hi]-t)/(8*beat))**2)
        w[i-lo] = 0.
        drift[i] = (w@mu[lo:hi]+2.*background)/(w.sum()+2.)
    return drift


def _emissions(ctx, mode):
    records, centers, beat = ctx['records'], ctx['centers'], ctx['beat']
    # Crossing choices differ by which sound event the mode follows. The
    # time shifts are estimated from paired cues on this recording.
    ia, ir, ic, coherence, weights = {
        'arc':    (1, 2, 1, .75, [1.30, .54, .69, .79, .76]),
        'phrase': (1, 1, 1, .46, [1.05, .70, .76, .60, .75]),
        'vowel':  (2, 2, 2, .86, [1.36, .44, .48, .94, .65]),
        'turn':   (0, 1, 1, .52, [1.10, .71, .76, .65, .85]),
        'free':   (1, 1, 1, .36, [1.54, .40, .63, .78, 1.0]),
    }[mode]
    time = np.stack([r['time'] for r in records])
    x = np.stack([np.stack([r['attack'][ia], r['release'][ir],
                            r['color'][ic], r['dip']*.39,
                            np.maximum(0., r['novelty']-.043)*.103]) for r in records])
    phase = _phase_offsets(time, x, centers, beat)*coherence
    rad = int(np.clip(round(.49*beat/DT), 17, 39))
    positions = centers[:, None] + np.arange(-rad, rad+1)*DT
    energy = np.zeros_like(positions)
    for k, w in enumerate(weights):
        v = x[:, k]
        obs = np.array([np.interp(p+phase[k], t, s, left=0., right=0.)
                        for p, t, s in zip(positions, time, v)])
        # A cue can be absent. Its influence then vanishes smoothly instead
        # of turning an arbitrary local maximum into a certain observation.
        energy += w*np.log1p(obs/.0125)
    # Independent errors in releases and voiced attacks make their joint
    # evidence less precise than multiplying two sharp likelihoods suggests.
    strength, spread = {
        'arc': (1.07, .219), 'phrase': (.83, .262), 'vowel': (1.17, .234),
        'turn': (1.09, .212), 'free': (1.49, .225),
    }[mode]
    blend = {'arc': .63, 'phrase': .89, 'turn': .41, 'vowel': .35, 'free': .15}[mode]
    prior = centers+blend*_local_phase(time, x[:, 0], centers, beat)
    bias = -.5*((positions-prior[:, None])/(beat*spread))**2
    obs = energy*strength + bias
    obs[(positions < 0) | (positions > ctx['duration'])] = -100
    likelihood = np.exp(obs-obs.max(1, keepdims=True))
    return positions, likelihood, phase


def _intervals(delta, velocities, beat, width, skip):
    """Mixture over ordinary, skipped and half pulses, plus phrase breaks."""
    steps = np.arange(-width+1, width, dtype='f')*DT
    dist = np.asarray(delta[:, None, None], 'f')+steps[None, None, :]
    per = np.asarray(velocities[None, :, None], 'f')
    units = dist/per
    k = np.maximum(np.rint(units), 1.)
    half = np.maximum(np.rint(units-.5)+.5, .5)
    q = np.clip(.008+skip*per, .011, .089)
    def law(n):
        z = np.maximum(0., n-1)
        sd = q*np.sqrt(1+.56*z+.14*z*z)
        err = (dist-n*per)/sd
        return (1+err*err/7)**-4 * np.exp(-.43*z)*q/sd
    prob = law(k) + .103*law(half)
    # Shift to a broad distribution at long gaps or an abrupt caesura.
    escape = .008 + .15*_clip((delta/beat-2.7)/2.)**2
    prob += np.asarray(escape, 'f')[:, None, None]
    prob *= _clip((dist-.13*beat)/(.18*beat))
    return np.maximum(prob, 1.e-15)


def _posterior(centers, obs, beat, mode):
    """Sum over local tempo and timing hypotheses, in both directions."""
    n, d = obs.shape
    if n < 2:
        return obs/obs.sum(1, keepdims=True)
    # Tempo diffusion per transition and local timing flexibility.
    drift, flex = {
        'arc': (.067, .065), 'phrase': (.037, .031), 'vowel': (.064, .066),
        'turn': (.058, .058), 'free': (.12, .125)
    }[mode]
    speed = np.arange(-11, 15)*.039
    v = beat*np.exp(speed)
    p0 = np.exp(-.5*(speed/.195)**2)
    p0 /= p0.sum()
    delta = np.diff(centers)
    spans = _intervals(delta, v, beat, d, flex)
    # The velocity grid has a robust transition tail and weak mean reversion.
    dev = (speed[None, None, :]-.949*speed[None, :, None])
    sigma = drift*np.sqrt(np.clip(delta/beat, .88, 4.))[:, None, None]
    trans = (1+(dev/sigma)**2/5)**-3
    trans /= trans.sum(2, keepdims=True)
    restart = (.015+.65*_clip((delta/beat-2.9)/2.6))[:, None, None]
    trans = ((1-restart)*trans + restart*p0).astype('f')
    obs = obs.astype('f')
    fwd = np.empty((n, len(v), d), dtype='f')
    fwd[0] = p0[:, None]*obs[0]
    fwd[0] /= fwd[0].sum()
    # Each interval matrix is Toeplitz. The indexed lag representation
    # saves materializing one copy for every tempo and every event.
    lag = d-1+np.arange(d)[None, :]-np.arange(d)[:, None]
    for i in range(n-1):
        mat = spans[i][:, lag]
        work = trans[i].T @ fwd[i]
        nxt = np.einsum('vp,vpq->vq', work, mat)*obs[i+1]
        fwd[i+1] = nxt/max(nxt.sum(), 1.e-30)
    post = np.empty_like(obs)
    post[-1] = fwd[-1].sum(0)
    beta = np.ones_like(fwd[0])
    for i in range(n-2, -1, -1):
        mat = spans[i][:, lag]
        step = np.einsum('vpq,vq->vp', mat, beta*obs[i+1])
        beta = trans[i] @ step
        beta /= max(beta.sum(), 1.e-30)
        post[i] = (fwd[i]*beta).sum(0)
    post = post.astype(float)
    return post/np.maximum(post.sum(1, keepdims=True), 1.e-20)


def _estimate(ctx, mode):
    c, beat = ctx['centers'], ctx['beat']
    pos, obs, phase = _emissions(ctx, mode)
    post = _posterior(c, obs, beat, mode)
    # The posterior median resists ambiguous beat counts at phrase changes.
    median = np.array([np.interp(.5, np.cumsum(p)-p/2, row) for row, p in zip(pos, post)])
    mean = np.sum(post*pos, axis=1)
    target = .65*median+.35*mean
    spread = np.sqrt(np.sum(post*(pos-mean[:, None])**2, 1))
    return target, spread, phase


def _project(notes, ctx, target, sd, mode):
    """Preserve tied boundaries and the ordering of all divisi knots."""
    start, end, part = ctx['start'], ctx['end'], ctx['part']
    centers, beat = ctx['centers'], ctx['beat']
    duration = ctx['duration']
    proposed = np.empty_like(start)
    strength = np.empty_like(start)
    for i, g in enumerate(ctx['groups']):
        # A wide cluster admits some section-level asynchrony.
        offset = start[g]-centers[i]
        amount = {'arc': .0, 'phrase': .0, 'turn': .08, 'vowel': .10, 'free': .28}[mode]
        proposed[g] = target[i]+amount*offset*_clip(abs(offset)/(.12*beat))
        strength[g] = 1./(1+(sd[i]/(.17*beat))**2)
    out = [dict(n) for n in notes]
    for p in np.unique(part):
        ids = np.flatnonzero(part == p)
        knots = np.unique(np.r_[start[ids], end[ids]])
        dest = knots.copy()
        weights = np.ones_like(knots)
        for j, t in enumerate(knots):
            heads = ids[start[ids] == t]
            if len(heads):
                dest[j] = proposed[heads[0]]
                weights[j] = 3.+3.*strength[heads[0]]
            else:
                # An independent cutoff follows the nearest chord only for
                # an overlapping or closely following onset in another part.
                i = int(np.argmin(abs(centers-t)))
                dist = abs(t-centers[i])
                follow = _clip((.36-dist/beat)/.24)
                heard = ctx['cutoffs'][t]
                dest[j] = heard + follow*(target[i]-heard)
        floor = np.r_[0., np.cumsum(np.minimum(.34*np.diff(knots), .12))]
        if floor[-1] > duration:
            floor *= duration/floor[-1]*.95
        z = isotonic_regression(dest-floor, weights=weights).x
        z = np.clip(z, 0., duration-floor[-1])+floor
        rounded = np.round(z, 6)
        if np.all(np.diff(rounded)>0.) and rounded[-1] <= duration:
            z = rounded
        for i in ids:
            out[i]['start'] = float(z[np.searchsorted(knots, start[i])])
            out[i]['end'] = float(z[np.searchsorted(knots, end[i])])
    return out


def _refine(notes, ctx, mode):
    target, sd, phase = _estimate(ctx, mode)
    out = _project(notes, ctx, target, sd, mode)
    delta = np.array([n['start'] for n in out])-ctx['start']
    if any(n['end'] <= n['start'] for n in out):
        raise ArithmeticError('timing projection produced a nonpositive duration')
    stats = dict(mode=mode, count=len(out), groups=len(target),
                 period_s=round(ctx['beat'], 4),
                 change_ms_p10_p50_p90=np.round(np.percentile(delta, [10, 50, 90])*1000, 1).tolist(),
                 cue_delay_ms=np.round(phase*1000, 1).tolist(),
                 posterior_sd_ms=round(float(np.median(sd))*1000, 1))
    return out, stats


def variants(notes, folder, modes=MODES):
    """Return a dict mapping mode names to (same-order rows, diagnostics)."""
    modes = tuple(modes)
    if not set(modes).issubset(MODES):
        raise ValueError('unknown mode')
    if not notes:
        return {m: ([], dict(mode=m, count=0)) for m in modes}
    ctx = _records(notes, Path(folder))
    return {m: _refine(notes, ctx, m) for m in modes}


def adjust(notes, folder, mode='arc'):
    return variants(notes, folder, [mode])[mode]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--input', type=Path, default=Path('attacked.json'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--modes', choices=MODES, nargs='+', default=MODES)
    args = ap.parse_args()
    rows = json.loads((args.folder/args.input).read_text(encoding='utf-8-sig'))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (result, diagnostics) in variants(rows, args.folder, args.modes).items():
        clean = [{k: row[k] for k in ('part', 'midi', 'start', 'end')} for row in result]
        (args.out/('ar_'+name+'.json')).write_text(json.dumps(clean, indent=1)+'\n', encoding='utf-8')
        print(json.dumps(diagnostics))
