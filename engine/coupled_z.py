"""Audit the lower layer of audio-detected convergences.

The edit families can be evaluated independently. Calibration uses pulses in
the preceding imitation, where the estimated lower chord either stays put or
changes. Their ranks are descriptive, not probabilities of a syllable.
"""
from collections import Counter
from pathlib import Path
import json

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.signal import resample_poly


LOW = ('B', 'T')
UPPER = ('S', 'S2', 'A')
BASE = 32  # pitch axis origin in clarity and evidence
DT = .04


def db(x):
    return 10 * np.log10(np.maximum(1e-16, x))


def q(x):
    return round(float(x), 3)


def span(lo, hi):
    return slice(round(lo / DT), round(hi / DT))


def pitches(row):
    return {(part, int(m)) for part, ms in zip(LOW, row[1:]) for m in ms}


def harmonic_power(folder, lo, hi, top, width, shift):
    """Stereo low partial power, allowing for ensemble tuning and vibrato."""
    sr, y = wavfile.read(folder / 'choir.wav', mmap=True)
    rate, dt, nfft = 4000, .02, 8192
    times = np.arange(round(lo / dt), round(hi / dt)) * dt
    start, end = round((times[0] - 1) * sr), round((times[-1] + 1) * sr)
    block = y[max(0, start):min(len(y), end)].astype('f')
    if block.ndim == 1:
        block = block[:, None]
    block = np.pad(block, ((max(0, -start), max(0, end - len(y))), (0, 0)))
    x = resample_poly(block, rate, sr, axis=0)
    x /= max(float(abs(x).max()), 1e-12)
    tuning = np.interp(times, np.arange(len(shift)) * DT, shift)
    m = np.arange(BASE, top + 1)
    size = 2 * round(rate * width / 2)
    frames = np.lib.stride_tricks.sliding_window_view(x, size, axis=0)
    frames = frames[np.arange(len(times)) * round(dt * rate) + rate - size // 2]
    win = np.hanning(size).astype('f') / size
    h = 440 * 2 ** ((m[:, None, None] - 69) / 12) * np.arange(1, 9)[None, :, None]
    h = h * 2 ** (np.linspace(-.38, .38, 11) / 12)
    power = np.empty((len(times), len(m), 8, x.shape[1]), 'f')
    bands = np.empty((len(times), x.shape[1], 4), 'f')
    for k in range(0, len(times), 64):
        rows = frames[k:k + 64]
        block = abs(rfft(rows * win, nfft, axis=-1)) ** 2
        block[:, :, 0] = 0
        for j, (left, right) in enumerate(((56, 108), (108, 147), (147, 187), (187, 229))):
            bands[k:k + len(rows), :, j] = block[:, :, round(left*nfft/rate):round(right*nfft/rate)].sum(-1)
        bins = np.rint(h * 2 ** (tuning[k:k + len(rows), None, None, None] / 12) * nfft/rate).astype('i')
        bins[bins >= block.shape[-1]] = 0
        power[k:k + len(rows)] = block[np.arange(len(rows))[:, None, None, None], :, bins].mean(-2)
    return times, power, bands


class Context:
    def __init__(self, folder, notes, seg, tail, control, width):
        self.notes, self.seg, self.tail = notes, seg, tail
        self.unit = float(tail['beat'])
        self.top = tail['incoming']
        self.start = min(tail['starts'].values())
        self.lo, self.hi = seg['lo'], seg['hi']
        self.pulse = np.load(folder / 'pulse.npy')
        with np.load(folder / 'clarity.npz') as c, np.load(folder / 'evidence.npz') as e:
            self.raw, self.score, self.F, self.tune = e['raw'], c['score'], c['F'], c['tune']
            shift = e['shift']
        self.upper = [r for r in notes if r['part'] in UPPER]
        self.lower = [r for r in notes if r['part'] in LOW and BASE <= r['midi'] < self.top]
        self.events = [r for r in tail['events'] if r['part'] in UPPER and self.start <= r['start'] < self.hi]
        top = max([self.top] + [r['midi'] for r in notes if r['part'] in LOW and self.start <= r['start'] < self.lo])
        self.tm, self.power, self.bands = harmonic_power(folder, control - 1, self.hi + self.unit, top, width, shift)
        self.held, self.motion, self.controls = [], [], []
        for j in range(max(1, self.pulse.searchsorted(control)), min(len(self.pulse)-1, self.pulse.searchsorted(self.start))):
            a = self.pulse[j]
            u = (self.pulse[j + 1] - self.pulse[j - 1]) / 2
            before, after = [self.active(a + off*u) for off in (-.4, .4)]
            if len(after) < 2:
                continue
            if after - before:
                self.motion.append(self.attack(a, u, after)['score'])
            elif before == after and not any(abs(r['start'] - a) < .3*u for r in self.lower):
                self.held.append(self.attack(a, u, after)['score'])
                self.controls.append((a,u,sorted(after)))
        self.ok = len(self.held) >= 8 and len(self.motion) >= 4 and np.max(self.power) > 0

    def active(self, a):
        return {r['midi'] for r in self.lower if r['start'] < a < r['end']}

    def timing(self, a):
        j = int(np.argmin(abs(self.pulse - a)))
        if 0 < j < len(self.pulse)-1:
            return float(self.pulse[j+1]-self.pulse[j-1]) / 2
        return self.unit

    def partials(self, m, a, u, intervals):
        z = db(np.vstack([self.power[i:j, m-BASE].sum(-1).mean(0) for i, j in intervals]))
        other = [x['midi'] for x in self.upper if x['start'] < a+.60*u and x['end'] > a-.55*u]
        harmonics = 12 * np.log2(np.arange(1, 9))
        old, valley, new = z[:2].mean(0), z[2:4].min(0), z[-2:].mean(0)
        good = (np.maximum(new, old) > -77.) & (m + harmonics < 94.5)
        if other:
            masked = np.ravel(np.asarray(other)[:, None] + harmonics)
            good &= np.min(abs(m + harmonics[:, None] - masked), axis=-1) > .58
        good[0] = True
        dip, rise, delta = np.minimum(old, new)-valley, new-valley, new-old
        return [rise[0], dip[0], np.mean(np.clip(rise[good]-2, 0, 12)),
                np.mean(np.clip(dip[good], 0, 12)), np.std(np.clip(delta[good], -12, 12))]

    def attack(self, a, u, ms):
        edges = np.array([-.52, -.33, -.15, .035, .22, .40, .59])
        ix = np.rint(round((a-self.tm[0])/.02) + u/.02*edges).astype(int)
        intervals = list(zip(ix, ix[1:]))
        v = np.array([self.partials(m, a, u, intervals) for m in sorted(ms)])
        b = db(np.array([self.bands[i:j].mean((0, 1)) for i, j in intervals]))
        new, old, valley = b[-2:].mean(0), b[:2].mean(0), b[2:4].min(0)
        z = np.mean(.40*np.clip(v[:, 0], -4, 12) + .13*np.clip(v[:, 1], -4, 8)
                    + .22*v[:, 2] + .16*v[:, 3] + .09*v[:, 4])
        score = .7*z + .3*np.mean(.75*(new-valley)+.25*(np.minimum(new, old)-valley))
        return dict(score=q(score), rebound_db=q(v[:, 0].mean()), dip_db=q(v[:, 1].mean()),
                    partial_rise=q(v[:, 2].mean()), partial_dip=q(v[:, 3].mean()), change=q(v[:, 4].mean()))

    def measure(self, a, ms):
        result = self.attack(a, self.timing(a), ms)
        result['held_rank'] = q(np.mean(np.array(self.held) < result['score'])) if self.held else None
        return result

    def calibration(self):
        def summary(x):
            return {'n': len(x), 'median': q(np.median(x)) if x else None}
        return dict(held=summary(self.held), motion=summary(self.motion),
                    pairwise_order=q(np.mean(np.array(self.motion)[:, None] > np.array(self.held))) if self.ok else None,
                    description='Earlier lower chord pulses. Motion versus unchanged estimates, without syllable labels.')

    def level(self, m, a, b):
        i, k = span(a, b), m - BASE
        return dict(raw=q(self.raw[i, k].mean()), salience=q(self.score[i, k].mean()),
                    power_db=q(db(np.mean(self.F[i, k]**2))))


def tie(rows, part, m, a, lo, hi):
    before = next((r for r in rows if r['part']==part and r['midi']==m and r['start']>=lo and abs(r['end']-a)<.002), None)
    after = next((r for r in rows if r['part']==part and r['midi']==m and r['end']<=hi and abs(r['start']-a)<.002), None)
    if before and after:
        before['end'] = after['end']
        rows.remove(after)
        return True
    return False


def match_event(c, a):
    nearby = [(abs(event[key]-a), event['part'], key) for event in c.events for key in ('start','end')]
    if nearby:
        error, part, where = min(nearby)
        if error <= .24 * c.unit:
            return part, where
    return None


def seam_edits(c, rows, seam, octave, changes, join=False):
    """Match an existing chord through the approach, preserving its original onset."""
    lead = [r for r in c.lower if r['start'] <= c.start < r['end']]
    first = pitches(c.seg['pattern'][0])
    common = [(r['part'], r['midi']) for r in lead if (r['part'], r['midi']) in first]
    if len(common) < 2:
        return {}
    begin = min(r['start'] for r in lead if (r['part'], r['midi']) in common)
    low = [r for r in c.lower if r['start']>=begin and r['end']<=c.lo and (r['part'],r['midi']) in common]
    endings = [r['end'] for r in low if c.lo-2*c.unit <= r['end'] < c.lo-.4*c.unit]
    if not endings:
        return {}
    release, count = Counter(endings).most_common(1)[0]
    if count < 2 or release-begin < 2*c.unit:
        return {}
    info = dict(begin=begin, release=release, notes=common, boundaries=[], shared=[])
    for a in sorted(set(r['start'] for r in low if c.start < r['start'] < release)):
        same = {(r['part'], r['midi']) for r in low if r['start']==a} & {(r['part'],r['midi']) for r in low if r['end']==a}
        if len(same) < 2:
            continue
        signal = c.measure(a, {m for _,m in same})
        event = match_event(c, a)
        info['boundaries'].append(dict(at=a, upper=event, **signal))
        if (join and event and signal['held_rank'] < .5 and signal['rebound_db'] < .5
                and signal['partial_rise'] < .8 and signal['dip_db'] < .5):
            for part, m in sorted(same):
                if tie(rows, part, m, a, begin, c.lo):
                    changes.append(dict(family='seam', action='tie', part=part, midi=m, at=a))
    # An extra lower subdivision after the group releases requires an independent tone.
    for r in list(rows):
        part, m, a, b = r['part'], r['midi'], r['start'], r['end']
        if part not in LOW or a < begin or b > c.lo:
            continue
        if (part, m) in common and a < release < b:
            past = c.level(m, release-(b-release), release)
            now = c.level(m, release, b)
            drop = q(past['power_db']-now['power_db'])
            info['release_evidence'] = dict(midi=m, drop_db=drop, **now)
            if seam and drop>5 and now['raw']<.24 and now['salience']<.5:
                r['end'] = release
                changes.append(dict(family='seam', action='release', part=part, midi=m, at=b, new=release))
        if part!='T' or m < c.top or b-a < .3*c.unit or a < c.start:
            continue
        peers = [u for u in c.upper if u['midi']==m and u['start']<b and u['end']>a]
        if not peers:
            continue
        t = np.arange(a,b,.02)
        covered = np.any([(u['start']<=t)&(t<u['end']) for u in peers], axis=0).mean()
        x = c.power[c.tm.searchsorted(a):c.tm.searchsorted(b), m-BASE]
        if x.shape[-1]<2 or len(x)<4:
            continue
        # Check both the fundamental pair and third/fourth partials when a
        # simultaneous upper unison colors the fundamental.
        p = x[:max(2,len(x)//2)].mean(0)
        pan = db(p[:,0])-db(p[:,1])
        pan_pairs = [q(np.mean(pan[:2])), q(np.mean(pan[2:4]))]
        coincident = any(abs(u['start']-a)<.28*c.unit for u in peers)
        seats = [e['pan'] for e in c.events if e['part'] in {u['part'] for u in peers}]
        aligned = any(abs(side-seat)<2 and abs(side)>2 for side in pan_pairs for seat in seats)
        renewal = c.measure(a, {m})['rebound_db']
        info['shared'].append(dict(at=a,midi=m,covered=q(covered),pan_db=pan_pairs,
                                   matches_upper=bool(aligned),rebound_db=renewal))
        if seam and covered>=.68 and aligned and (coincident or renewal<2.5):
            rows.remove(r)
            changes.append(dict(family='seam', action='remove_upper_copy', part=part, midi=m, at=a))
    missing = first - set(common)
    for part, m in sorted(missing):
        if part!='T' or ('B', m-12) not in common or any(r['part']==part and r['midi']==m and r['start']<release and r['end']>begin for r in rows):
            continue
        i, k = span(begin,release), m-BASE
        diff = c.tune[i,k]-c.tune[i,k-12]
        tune = q(np.sqrt(np.mean(diff**2)))
        power = q(db(np.mean(c.F[i,k]**2))-db(np.mean(c.F[i,k-12]**2)))
        info['octave'] = dict(midi=m, rms_semitones=tune, octave_ratio_db=power,
                              caution='A strong second harmonic can resemble this octave.')
        if octave and power>6 and tune>.18 and c.score[i,k].mean()>.35:
            rows.append(dict(part=part, midi=m, start=begin, end=release))
            changes.append(dict(family='octave',action='restore_candidate',part=part,midi=m,at=begin,end=release))
    return info


def chord_edits(c, rows, enabled, changes):
    """Test isolated inner changes against the crossing of two salience curves."""
    trials = []
    pattern = c.seg['pattern']
    for left, right in zip(pattern, pattern[1:]):
        a = right[0]
        old, new = pitches(left), pitches(right)
        if len(old-new)!=1 or len(new-old)!=1:
            continue
        part, m = next(iter(old-new))
        to_part, n = next(iter(new-old))
        if part != to_part or not BASE <= min(m,n) or max(m,n)>=c.top:
            continue
        u = c.timing(a)
        k = np.arange(round((a-.56*u)/DT), round((a+.56*u)/DT)+1)
        z = .55*c.raw[k][:,[m-BASE,n-BASE]] + .45*c.score[k][:,[m-BASE,n-BASE]]
        diff = z[:, 1]-z[:, 0]
        crossing = np.where((diff[:-1]<=0)&(diff[1:]>0))[0]
        if not len(crossing):
            continue
        j = int(crossing[np.argmax(diff[crossing+1]-diff[crossing])])
        b = round(float((k[j]-diff[j]/(diff[j+1]-diff[j]))*DT), 2)
        earlier = c.level(m,b-.48*u,b-.10*u)
        later = c.level(n,b+.10*u,b+.48*u)
        rise = q(later['power_db']-c.level(n,b-.48*u,b-.10*u)['power_db'])
        fall = q(earlier['power_db']-c.level(m,b+.10*u,b+.48*u)['power_db'])
        before = next((r for r in rows if r['part']==part and r['midi']==m and r['end']==a and c.lo<=r['start']<b-.20*u),None)
        after = next((r for r in rows if r['part']==part and r['midi']==n and r['start']==a and b+.20*u<r['end']<=c.hi),None)
        trials.append(dict(at=a,part=part,old=m,new=n,crossing=b,arrival_db=rise,departure_db=fall,
                           before=earlier['salience'],after=later['salience']))
        if (enabled and before and after and .24*u<abs(b-a)<.51*u and rise>5 and fall>1
                and min(earlier['salience'], later['salience'])>.43):
            before['end'] = after['start'] = b
            changes.append(dict(family='chords',action='retime',part=part,midi=n,at=a,new=b))
    # Check the last short repetition of a pitch immediately before its group rests.
    for left, right, following in zip(pattern, pattern[1:], pattern[2:]):
        a,b = right[0], following[0]
        if b-a > 1.3*c.unit or b-a < .45*c.unit:
            continue
        for part,m in sorted((pitches(left)&pitches(right))-pitches(following)):
            if any(p==part for p,_ in pitches(following)):
                continue
            before, now = c.level(m,a-(b-a),a), c.level(m,a,b)
            fall = q(before['power_db']-now['power_db'])
            trials.append(dict(at=a, part=part, terminal=m, fall_db=fall, **now))
            current = next((r for r in rows if r['part']==part and r['midi']==m and r['end']==b and c.lo<=r['start']<=a), None)
            if enabled and current and now['salience']<.35 and now['raw']<.12 and fall>4:
                if current['start']==a:
                    rows.remove(current)
                else:
                    current['end']=a
                changes.append(dict(family='chords',action='release',part=part,midi=m,at=b,new=a))
    return trials


def syllable_edits(c, rows, enabled, changes):
    pattern = c.seg['pattern']
    trials = []
    # These measurements use the original detected chord templates, so enabling
    # inner-voice retiming cannot alter the evidence for a tied syllable.
    for left,right in zip(pattern,pattern[1:]):
        old, new = pitches(left), pitches(right)
        a = right[0]
        same = sorted(old & new)
        if len(same)<2 or len(new)<2:
            continue
        event = match_event(c,a)
        signal = c.measure(a, {m for _,m in new})
        trials.append(dict(at=a, shared=same, upper=event, motion=old!=new, **signal))
    for trial in trials:
        event, a = trial['upper'], trial['at']
        if not event:
            continue
        peers = [v for v in trials if v['upper']==event and v['shared']==trial['shared'] and not v['motion']]
        # Same-chord attacks can be masked by upper pickups. For a borderline
        # pulse require the same absence of renewal in another matching pickup.
        weak = (trial['held_rank']<=.4 and trial['rebound_db']<.5 and trial['dip_db']<.5
                and trial['partial_rise']<.8)
        repeated = (len(peers)>1 and max(v['held_rank'] for v in peers)<.76
                    and min(v['held_rank'] for v in peers)<.4 and
                    all(v['dip_db']<.5 and v['partial_rise']<.8 and v['partial_dip']<.85
                        and v['rebound_db']<2.5 for v in peers))
        trial['supported_tie'] = bool((weak or repeated) and
            (not trial['motion'] or trial['held_rank']<.15 and trial['rebound_db']<0))
        if enabled and trial['supported_tie']:
            for part,m in trial['shared']:
                if tie(rows,part,m,a,c.lo,c.hi):
                    changes.append(dict(family='syllables',action='tie',part=part,midi=m,at=a))
    return trials


def color(c, a, u, ms):
    """Look for vowel changes even when there is no dip in the fundamental.

    Three nearby windows reduce the influence of a single vibrato cycle.
    Exclude a wider band around upper harmonics here because the partials
    used for tone color can be weak relative to a neighboring upper vowel.
    """
    ms = np.asarray(ms,dtype=int)
    harm = 12*np.log2(np.arange(1,9))
    values = []
    for offset in (-.10, 0, .10):
        t = a + offset*u
        i,j,k,l = np.rint((t + u*np.array([-.66,-.16,.15,.65])-c.tm[0])/.02).astype(int)
        stereo = np.array([c.power[i:j,ms-BASE].mean(0),c.power[k:l,ms-BASE].mean(0)])
        energy = db(stereo.mean(-1))
        side = db(stereo[...,0])-db(stereo[...,-1])
        upper = [r['midi'] for r in c.upper if r['start']<t+.65*u and r['end']>t-.66*u]
        h = ms[:,None]+harm
        clean = (energy.max(0)>-80)&(h<94.5)
        if upper:
            masked = np.ravel(np.asarray(upper)[:,None]+harm)
            clean &= np.min(abs(h[:,:,None]-masked),axis=-1)>.91
        clean[:,0]=True
        d = energy[1]-energy[0]
        tilt = [np.median(y[ok][1:]-y[0]) if sum(ok)>1 else 0 for y,ok in zip(d,clean)]
        values.append(np.column_stack((d[:,0],side[1,:,0]-side[0,:,0],tilt)))
    v = np.median(values,axis=0)
    return dict(f0_db=q(np.median(v[:,0])),pan_db=q(np.median(abs(v[:,1]))),
                tilt_db=q(np.median(v[:,2])), profiles=[[int(m),*[q(h) for h in row]] for m,row in zip(ms,v)])


def split(rows, family, part, midi, a, lo, hi, u, changes):
    note = next((r for r in rows if r['part']==part and r['midi']==midi and lo<=r['start']
                 and r['start']+.56*u<a<r['end']-.56*u and r['end']<=hi),None)
    if note:
        rows.append(dict(note,start=a))
        note['end']=a
        changes.append(dict(family=family,action='repeat',part=part,midi=midi,at=a))


def renewals(c, rows, approach, seam_repeats, repeats, changes):
    null = [color(c,a,u,ms) for a,u,ms in c.controls]
    tilt = np.array([v['tilt_db'] for v in null])
    pan = np.array([v['pan_db'] for v in null])
    bounds = dict(held=len(null),tilt_p05=q(np.quantile(tilt,.05)),pan_p75=q(np.quantile(pan,.75)),
                  profile_columns=['midi','F0 change dB','left minus right change dB','upper partials relative to F0 change dB'])
    before, during = [], []
    if approach:
        begin, end = approach['begin'], approach['release']
        low = [(r['part'],r['midi']) for r in rows if r['part'] in LOW and
               r['start']==begin and BASE<=r['midi']<c.top]
        # Allow comparison with the octave hypothesis even if that option is off.
        for p,m in sorted(pitches(c.seg['pattern'][0])):
            if p=='T' and ('B',m-12) in low and (p,m) not in low:
                low.append((p,m))
        ms = sorted({m for p,m in low})
        if len(ms)>=3:
            for t in c.pulse[(c.pulse>begin+.65*c.unit)&(c.pulse<end-.65*c.unit)]:
                a = q(t)
                val = color(c,a,c.timing(a),ms)
                count = sum(any(r['part']==p and r['midi']==m and abs(r['start']-a)<.01 for r in rows) for p,m in low)
                val.update(at=a,starts=count,pan_rank=q(np.mean(pan<val['pan_db'])))
                before.append(val)
            # The common existing attack and an independent event within a
            # long preceding chord are distinct hypotheses. Restrict new
            # attacks to pitches with their own change in F0 stereo position.
            for v in before:
                a = v['at']
                strong = {m for m,_,d,_ in v['profiles'] if abs(d)>=np.quantile(pan,.68)}
                consensus = v['starts']>=2
                inside = (min(a-begin,end-a)>1.8*c.unit and v['pan_rank']>=.70 and
                          len(strong)>=.67*len(ms) and v['f0_db']>=-.5 and
                          all(v['pan_db']>=w['pan_db'] for w in before if abs(w['at']-a)<1.35*c.unit))
                v['candidates'] = [m for m in ms if m in strong and (consensus or inside)]
                v['consensus'] = bool(consensus)
                if seam_repeats and (seam_repeats!='consensus' or consensus):
                    for part,m in sorted(low):
                        if m in v['candidates']:
                            split(rows,'seam_repeats',part,m,a,begin,c.lo,c.unit,changes)
    # Group matching chord pulses by their offset from the onset. Require
    # agreement in the direction of the tilt change and a rising fundamental.
    pattern = c.seg['pattern']
    for left,right in zip(pattern,pattern[1:]+[[c.hi,[],[]]]):
        chord = sorted(pitches(left))
        if len(chord)<3:
            continue
        ms = sorted({m for p,m in chord})
        pulses = c.pulse[(c.pulse>left[0]+.55*c.unit)&(c.pulse<right[0]-.55*c.unit)]
        for phase, t in enumerate(pulses,1):
            a = q(t)
            val = color(c,a,c.timing(a),ms)
            val.update(at=a,chord=chord,phase=phase,tilt_rank=q(np.mean(tilt<val['tilt_db'])))
            val['candidate'] = (val['tilt_rank']<=.08 and val['f0_db']>.5 and
                                sum(h[3]<-2 for h in val['profiles'])>=.65*len(ms))
            during.append(val)
    # An extended feature change can affect two consecutive pulses. Keep
    # only the deeper change within the same uninterrupted chord.
    for v in during:
        if v['candidate'] and any(h['candidate'] and h['chord']==v['chord'] and
                                  abs(v['at']-h['at'])<1.4*c.unit and h['tilt_db']<v['tilt_db']
                                  for h in during):
            v['candidate'] = False
    for v in during:
        if not v['candidate']:
            continue
        same = [h for h in during if h['chord']==v['chord'] and h['phase']==v['phase'] and h['candidate']]
        v['matched'] = [h['at'] for h in same if h is not v]
        if repeats and len(same)>1:
            for part,m in v['chord']:
                split(rows,'repeats',part,m,v['at'],c.lo,c.hi,c.unit,changes)
    return dict(calibration=bounds,approach=before,recurring=during)


def infer(notes, folder, seam=True, chords=True, syllables=False, octave=False, width=.28,
          *, seam_pitches=None, seam_syllables=False, seam_repeats=False, repeats=False):
    """Preserve upper voices and the postlude.

    seam_pitches defaults to the seam flag. Explicit seam_syllables and syllables
    test joins before and inside the recurring chords. Both default off.
    octave tries the missing sustained octave. seam_repeats tests an extra
    articulation in the approach and adds the consensus cut on the octave.
    seam_repeats='consensus' tests only the latter. repeats tests new
    syllables inside recurring lower chords.
    """
    if seam_pitches is None:
        seam_pitches = seam
    folder = Path(folder)
    read = lambda name: json.loads((folder/(name+'.json')).read_text(encoding='utf-8-sig'))
    decisions, tails = read('decisions'), read('chorus_r_trace').get('tails', [])
    rows = [dict(r) for r in notes]
    changes = []
    trace = dict(options=dict(seam=seam, chords=chords, syllables=syllables,
                              octave=octave, width=width, seam_pitches=seam_pitches,
                              seam_syllables=seam_syllables, seam_repeats=seam_repeats,
                              repeats=repeats), groups=[], changes=changes)
    for seg in decisions.get('lower_chords', []):
        if not seg.get('pattern'):
            continue
        matching = [t for t in tails if t.get('starts') and t.get('beat',0)>0
                    and min(t['starts'].values()) < seg['lo'] and t['end']>=seg['hi']]
        if not matching:
            continue
        tail = max(matching, key=lambda t:min(t['starts'].values()))
        start = min(tail['starts'].values())
        history = [x for x in decisions.get('accompaniment', []) if x['start']<start and x['end']<=start+tail['beat']]
        if not history:
            continue
        previous = max(history,key=lambda x:x['end'])
        c = Context(folder,notes,seg,tail,previous['start'],width)
        group = dict(lo=c.lo,hi=c.hi,calibration=c.calibration())
        trace['groups'].append(group)
        if not c.ok:
            group['skipped'] = 'insufficient prior pulses or muted signal'
            continue
        group['seam'] = seam_edits(c,rows,seam_pitches,octave,changes,seam_syllables)
        group['chords'] = chord_edits(c,rows,chords,changes)
        group['syllables'] = syllable_edits(c,rows,syllables,changes)
        group['renewal'] = renewals(c,rows,group['seam'],seam_repeats,repeats,changes)
    if changes:
        rows.sort(key=lambda x:x['start'])
    return rows,trace
