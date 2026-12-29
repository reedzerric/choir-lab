"""Stereo harmonic source evidence for audio-only choir proposals.

analyze(folder) extracts a reusable bank from choir.wav. The optional
evidence.npz supplies only estimated semitone tuning, at 40 ms intervals.
The [time, pitch] maps have pitch columns 32..84 and contain bounded
acoustic scores, not calibrated posterior probabilities. infer() never
uses the singer assignment and neither alters nor reorders kept notes.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

DT = .04
PITCH = np.arange(32, 85)
_RATE = 10000
_BASE = 20
_BINS = 96
_FUND = PITCH - _BASE

def _clip(x):
    return np.clip(x, 0., 1.)

def _avg(x, seconds):
    return gaussian_filter1d(x, seconds / DT, axis=0, mode='nearest')

def _db(x, ref):
    return 10.*np.log10((x+1.e-12)/(ref+1.e-12)+1.e-10)

def _bands(folder):
    """Peak energy, normalized stereo vectors, and local spectral curvature."""
    try:
        fs, x = wavfile.read(folder / 'choir.wav', mmap=True)
    except ValueError:  # Packed 24-bit WAV cannot use a memory map.
        fs, x = wavfile.read(folder / 'choir.wav')
    if x.ndim == 1:
        x = x[:, None]
    if x.dtype.kind == 'u':
        x = x.astype('f')-float(1 << (8*x.itemsize-1))
    if len(x) == 0:
        raise ValueError('empty input audio')
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    y = resample_poly(x[:, :2].astype('f'), _RATE, fs, axis=0)
    y /= max(1.e-8, float(np.max(np.abs(y))))
    nwin = 3600
    block = np.lib.stride_tricks.sliding_window_view(
        np.pad(y, ((nwin//2, nwin//2), (0, 0))), nwin, axis=0)[::round(_RATE*DT)]
    win = np.hanning(nwin).astype('f')
    shifts = np.zeros(len(block), 'f')
    if (folder / 'evidence.npz').exists():
        with np.load(folder / 'evidence.npz') as z:
            if 'shift' in z:
                s = z['shift']
                if len(s):
                    shifts = s[np.minimum(np.arange(len(shifts)), len(s)-1)]
    stats = np.zeros((10, len(block), _BINS), 'f')
    for start in range(0, len(block), 64):
        b = block[start:start+64]
        l, r = np.moveaxis(rfft(b*win, _RATE, axis=-1, workers=2)[:, :, :4000], 1, 0)
        power = np.abs(l)**2+np.abs(r)**2
        # Spectral flatness is measured separately in logarithmic bands,
        # making the broadband test less sensitive to microphone colour.
        for ib, (low,high) in enumerate(zip((70,170,400,900,1800),(170,400,900,1800,3500))):
            q = power[:,low:high]+1.e-13
            stats[9,start:start+len(b),ib] = np.exp(np.mean(np.log(q),1))/np.mean(q,1)
        t, k = np.where((power[:, 1:-1] > power[:, :-2]) &
                        (power[:, 1:-1] > power[:, 2:]) &
                        (power[:, 1:-1] > power.max(axis=1, keepdims=True)*1.e-5))
        k += 1
        take = (k > 40) & (k < power.shape[1]-5)
        t, k = t[take], k[take]
        H = power[t, k]
        lp, lc, lr = [np.log(power[t, k+d]+1.e-15) for d in (-1, 0, 1)]
        offset = _clip(.5 + .5*(lp-lr)/(lp+lr-2*lc-1.e-10))-.5
        midi = 69+12*np.log2((k+offset)/440.)-shifts[t+start]
        m = np.rint(midi).astype(int)
        bins = (m-_BASE)+_BINS*t
        delta = midi-m
        weight = H*np.exp(-.5*(delta/.33)**2)
        L, R = l[t, k], r[t, k]
        pan = (np.abs(L)**2-np.abs(R)**2)/H
        cross = L*np.conj(R)*2/H
        side = np.abs(L-R)/np.sqrt(H*2)
        # A local sinusoid in a Hann window has a narrow, sharply curved top.
        # Nearby resolved peaks increase energy on its shoulders.
        shoulder = (power[t, k-4]+power[t, k+4])/H
        sharp = _clip((lc-(lp+lr)*.5-.06)/.09)*_clip((.84-shoulder)/.65)
        center = np.exp(-.5*(side/.12)**2)
        for ch, v in enumerate((1., delta, delta**2, pan, cross.real, cross.imag,
                                side, sharp, center)):
            stats[ch, start:start+len(b)] = np.bincount(
                bins, weights=weight*v, minlength=len(b)*_BINS).reshape(len(b), _BINS)
    return stats

def _maps(stats):
    spectrum = stats[0]
    energy = _avg(spectrum, .08)
    den = energy+1.e-9
    def mean(k):
        return _avg(stats[k], .08)/den
    pitch_mean = mean(1)
    spread = np.sqrt(np.maximum(mean(2)-pitch_mean**2, 0.))
    # The mean direction of the stereo unit vectors has magnitude one
    # for a fixed stereo image, and decreases as sources move or overlap.
    coherence = np.sqrt(sum(mean(k)**2 for k in (3, 4, 5)))
    sharp = stats[7]/(spectrum+1.e-9)
    centered = mean(8)
    tuned = np.exp(-.5*(pitch_mean/.10)**2)
    broadband = _clip((_avg(np.quantile(stats[9,:,:5],.28,axis=1),.08)-.29)/.25)
    rigid = _clip((.12-spread)/.09)*_clip((coherence-.74)/.23)
    stationary = _clip((sharp*.28+.52*rigid+.20*tuned-.38)/.54)
    reference = np.percentile(spectrum.max(1), 90)
    floor = max(1.e-8, float(reference)*.001)
    peak = np.maximum(_avg(spectrum[:, _FUND].max(1), .16), floor)
    # Broad analysis ranges, independent of the key and voice assignments.
    lo, split, hi = np.rint(69+12*np.log2(np.array([92.,785.,2640.])/440.)).astype(int)
    band = slice(lo-_BASE, split-_BASE)
    bright = slice(split-_BASE, hi-_BASE)
    def mix(x, region=band, time=.14):
        return _avg((x[:,region]*spectrum[:,region]).sum(1),time)/(
            _avg(spectrum[:,region].sum(1),time)+1.e-9)
    fixed = mix(stationary)
    close = mix(centered)
    upper_close = mix(centered, bright)
    mid_energy = _avg(spectrum[:,band].sum(1),.12)
    high_energy = _avg(spectrum[:,bright].sum(1),.12)
    active = _clip((_db(mid_energy, reference)+49)/16) * (mid_energy > 1.e-9)
    # Find evidence for a recurrent rigid layer in the recording before
    # enabling source-specific vetoes. Smooth choir tones alone are weak evidence.
    use = active > .45
    rigidity = float(np.quantile(fixed[use], .90)) if np.any(use) else 0.
    profile = float(_clip((rigidity-.31)/.24))
    stereo = float(stats[6].sum(dtype=float)/max(1.e-8,spectrum.sum(dtype=float)))
    stereo_ok = float(_clip((stereo-.025)/.085))
    # High, changing partials can mark an ensemble even when the low end
    # is monopolized by a sustained electric bass or piano.
    bright_vocal = _clip((_db(high_energy, mid_energy)+15.)/11.)*_clip(
        (.32-mix(stationary,bright))/.27)
    isolated = _clip((fixed-.46)/.25)*_clip((mix(tuned)-.66)/.16)
    isolated *= (1.-stereo_ok*_clip((close-.18)/.25))*(1.-.90*bright_vocal)
    isolated = _avg(isolated,.13)
    vocal_mix = active*(1.-isolated)*(1.-broadband)
    lead_mix = stereo_ok * _clip((.62*close+.38*upper_close-.15)/.37)*vocal_mix
    ensemble_mix = vocal_mix*(1.-lead_mix)
    # Evaluate each event against its own fundamental. A strong second
    # harmonic without fundamental evidence is poor grounds for a veto.
    stability = _avg(stationary*spectrum,.08)/den
    h = _FUND[:,None]+np.array([12,19,24,28])
    f = energy[:,_FUND]
    harmonics = energy[:,h]
    loud = _clip((_db(f,peak[:,None])+29.)/20.)
    harmonics_db = _db(harmonics,peak[:,None,None])
    part_level = _clip((harmonics_db+32.)/21.)
    harm_close = (centered[:,h]*part_level).sum(2)/(part_level.sum(2)+.12)
    harm_dynamic = ((1.-stability[:,h])*part_level).sum(2)/4.
    center = centered[:,_FUND]
    fixed_pitch = stability[:,_FUND]
    # Tightly aligned upper partials, or several harmonics fluctuating
    # together above a stable fundamental, guard a sustained vowel.
    # Account for the exact just-intonation offsets of h3 and h5.
    deviation = pitch_mean[:,h]-pitch_mean[:,_FUND,None]
    deviation -= (12.*np.log2(np.arange(2,6))-np.array([12,19,24,28]))[None,None,:]
    aligned = np.exp(-.5*(deviation/.018)**2)
    relative = _clip((_db(harmonics,f[:,:,None])+28.)/14.)
    locked = (aligned*relative).mean(2)
    rich = _clip((harm_dynamic-.54)/.27)*_clip((part_level.mean(2)-.52)/.26)
    # In dense chords unrelated notes can land near almost every
    # partial. In that case require the spectrum to be independently
    # well explained by this harmonic family before rescuing the note.
    share = (f+harmonics.sum(2))/(energy.sum(1,keepdims=True)+1.e-9)
    specificity = _clip((share-.16)/.39)
    vowel = np.maximum(_clip((locked-.54)/.22),rich*(1.-.49*stereo_ok))*loud
    vowel *= (.15+.85*specificity)
    continuing = _avg(vowel,.13)
    direct = _clip((.66*center+.34*harm_close-.16)/.52)
    lead = stereo_ok*direct*(.45+.55*lead_mix[:,None])*(.30+.70*loud)
    # A low, tightly centered bass line does not establish a lead vocalist.
    frequency = 440.*2**((PITCH-69)/12.)
    bass = _clip((150.-frequency)/60.)[None,:]
    lead *= (1.-.88*bass)*(1.-.82*fixed_pitch*_clip((.17-part_level.mean(2))/.13))
    # A kick produces several simultaneous, nearly centered sub-bass
    # peaks, which are poor evidence of independent sung fundamentals.
    # Restrict the transient test to the low-frequency band below 115 Hz.
    low = slice(0, int(np.ceil(69+12*np.log2(115./440.)-_BASE)))
    sub = energy[:,low]
    sublevel = np.maximum(sub.max(1),floor)
    close_low = (centered[:,low]>.64)&(sub>.047*sublevel[:,None])
    count = close_low.sum(1)
    cluster = _clip((count-2.)/2.)*_clip((_db(sublevel,peak)+20.)/11.)
    transient = _avg(cluster,.075)[:,None] * bass * _clip((center-.25)/.46)
    # Separate direct low bass energy from a sung bass vowel using the
    # alignment and directness of the upper harmonics.
    electrical = bass * _clip((center-.56)/.36)*stereo_ok * loud
    electrical *= _clip((.64-harm_close)/.32)*_clip((.45-locked)/.32)
    electrical *= (.72+.28*fixed_pitch)*profile
    keyboard = fixed_pitch*(1.-.74*lead)*(1.-.27*harm_dynamic)*profile
    instrument = np.maximum(keyboard,isolated[:,None]*profile)
    instrument = np.maximum(instrument, np.maximum(electrical, transient))
    instrument = np.maximum(instrument*(1.-.75*_clip((continuing-.10)/.68)),broadband[:,None])
    vocal = vocal_mix[:,None] * _clip(.11+.64*loud+.37*harm_dynamic)
    vocal *= 1.-.84*instrument
    vocal = np.maximum(np.maximum(vocal,lead*.94),continuing*active[:,None]*.90)
    vocal *= 1.-broadband[:,None]
    ensemble = vocal*(1.-lead)
    return dict(dt=DT, profile=profile, rigidity=rigidity, stereo=stereo,
                center=center, stationary=fixed_pitch, strength=loud, partials=harm_dynamic,
                level_db=_db(f, peak[:,None]), energy=f, vowel=continuing,
                transient=transient, electrical=electrical, locked=locked,
                lead=lead, vocal=vocal, ensemble=ensemble, instrument=instrument,
                frames=dict(vocal=vocal_mix, lead=lead_mix, ensemble=ensemble_mix,
                            instrument=np.maximum(isolated*profile,broadband), stationary=fixed, center=close,
                            broadband=broadband, percussive=cluster))

def analyze(folder):
    """Analyze once, then reuse this bank with different note proposals."""
    return _maps(_bands(Path(folder)))

def _round(x):
    return round(float(x), 4)

def infer(notes, folder, mode='conservative', bank=None):
    """Return edited proposals plus a JSON-safe trace in original input order."""
    if mode not in ('conservative','high','observe'):
        raise ValueError('expected conservative, high, or observe')
    if bank is None:
        bank = analyze(folder)
    frames = bank['frames']
    size = len(frames['vocal'])
    trace = dict(mode=mode, profile=_round(bank['profile']), rigidity=_round(bank['rigidity']),
                 stereo=_round(bank['stereo']), events=[], frames=dict(dt=DT))
    trace['frames'].update({k:np.round(x.astype(float),4).tolist() for k,x in frames.items()})
    out = []
    for note in notes:
        a = max(0,round(note['start']/DT))
        b = min(size,max(a+1,round(note['end']/DT)))
        j = int(note['midi'])-int(PITCH[0])
        rec = dict(keep=True,reason='outside',vocal=0.,lead=0.,ensemble=0.,instrument=0.)
        if 0 <= j < len(PITCH) and a < b:
            sl = slice(a,b)
            w = np.sqrt(bank['energy'][sl,j]+1.e-12)
            weight = .7*w/w.sum()+.3/len(w)
            def avg(k):
                return float(weight@bank[k][sl,j])
            for k in ('vocal','lead','ensemble','instrument','center','stationary','strength','partials','vowel','transient','electrical','locked'):
                rec[k] = _round(avg(k))
            pure = np.mean(frames['instrument'][sl])
            rec['isolated'] = _round(pure)
            active = bank['vocal'][sl,j]
            dynamic = np.sum(active>.53)*DT
            rec['vocal_seconds'] = _round(dynamic)
            reason = 'retained'
            broad = float(np.mean(frames['broadband'][sl]))
            rec['broadband'] = _round(broad)
            cluster = float(np.mean(frames['percussive'][sl]))
            if ((b-a)*DT > .44 and rec['strength'] < .10 and rec['partials'] < .08
                    and dynamic < .08 and (cluster > .12 or bank['profile'] > .52)):
                reason = 'unsupported_transient'
            elif broad > .70 and dynamic < .16:
                reason = 'broadband_noise'
            elif rec['transient'] > .55 and rec['vowel'] < .16 and dynamic < .12:
                reason = 'percussive_cluster'
            elif bank['profile'] < .52:
                reason = 'no_rigid_layer'
            elif (rec['vowel'] > .42 or
                  (rec['partials'] > .57 and rec['strength'] > .78 and
                   rec['stationary'] < .72 and pure < .8 and rec['transient'] < .05)):
                reason = 'retained'
            elif pure > .59 and rec['lead'] < .28 and dynamic < .20:
                reason = 'isolated_accompaniment'
            elif rec['electrical'] > .64 and rec['lead'] < .19 and dynamic < .22:
                reason = 'direct_bass'
            elif rec['instrument'] > .73 and rec['lead'] < .25 and dynamic < .16:
                reason = 'stationary_line'
            elif mode == 'high' and rec['instrument'] > .49 and rec['vocal'] < .39 and dynamic < .28:
                reason = 'likely_instrument'
            rec['reason'] = reason
            rec['keep'] = mode == 'observe' or reason in ('retained','no_rigid_layer')
        trace['events'].append(rec)
        if rec['keep']:
            out.append(dict(note))
    trace['removed'] = len(notes)-len(out)
    return out, trace
