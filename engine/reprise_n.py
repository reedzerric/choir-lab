"""Recover repeated sung syllables in octaves and imitative statements.

Only recording-derived information is used. Each independent, sparsely
sung statement gets a vote for a syllable boundary. Mirror parts sharing
the same audio count once. Non-melodic input rows are left untouched.
"""
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
from scipy import fft, signal, ndimage as ndi
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
STEP = .02


def load(name):
    return json.loads((ROOT / (name + '.json')).read_text(encoding='utf-8-sig'))


def inputs():
    pulse_file = ROOT / 'pulse.npy'
    if not pulse_file.exists():
        pulse_file = ROOT / 'v4' / 'temp' / 'pulse.npy'
    pulse = np.load(pulse_file) if pulse_file.is_file() else np.empty(0)
    base = [r for r in load('upper_i') if r['part'] in ('S', 'S2', 'A')]
    base += [r for r in load('octave_j') if r['part'] in ('T', 'B')]
    trace = load('upper_i_trace') if (ROOT / 'upper_i_trace.json').is_file() else {}
    attacks = load('attacks_k') if (ROOT / 'attacks_k.json').is_file() else []
    return base, trace.get('template') or [], attacks, pulse


def runs_by_part(base, pulse):
    """Keep every input index to enable exact restoration of unmatched rows."""
    by_part = defaultdict(list)
    period = np.median(np.diff(pulse))
    for i, r in sorted(enumerate(base), key=lambda pair: pair[1]['start']):
        track = by_part[r['part']]
        same = next((s for s in reversed(track) if s['midi'] == r['midi']
                     and s['end'] >= r['start'] - .22 * period), None)
        if same:
            same['end'] = max(same['end'], r['end'])
            same['rows'].append(i)
        else:
            track.append(dict(r, rows=[i]))
    return by_part



def get_paths(template, runs, min_nodes=4):
    """Local alignment over compatible onset pairs.

    Change octave only between statements. Allow short gaps from missed
    pitches and penalize abrupt changes of pace. Work per part so imitative
    entries can overlap. Index pairs refer to notes, never score positions.
    """
    result = []
    source = np.array([r['start'] for r in template])
    pt = np.array([r['midi'] for r in template], int)
    dref = np.array([r['end']-r['start'] for r in template])
    for part, track in runs.items():
        start = np.array([r['start'] for r in track])
        pa = np.array([r['midi'] for r in track], int)
        dur = np.array([r['end']-r['start'] for r in track])
        trans = pa[None, :] - pt[:, None]
        candidates = []
        for offset in np.unique(trans[trans % 12 == 0]):
            paths = {}
            for ti, rj in zip(*np.where(trans == offset)):
                ti, rj = int(ti), int(rj)
                length_cost = min(1.8, 1.5*abs(np.log(dur[rj]/dref[ti])))
                reward = 2.35 - length_cost
                best, prev = 0., []
                for i in range(max(0, ti-5), ti):
                    for j in range(max(0, rj-6), rj):
                        if (i, j) not in paths:
                            continue
                        prev_score, seq = paths[i, j]
                        scale = (start[rj]-start[j])/(source[ti]-source[i])
                        if not .46 < scale < 1.95:
                            continue
                        time_cost = 1.35*abs(np.log(scale))
                        gap_cost = .95*((ti-i-1)+(rj-j-1))
                        value = prev_score-time_cost-gap_cost
                        if value > best:
                            best, prev = value, seq
                seq = prev + [(ti, rj)]
                paths[ti, rj] = (best+reward, seq)
                if len(seq) >= min_nodes:
                    candidates.append((best+reward, part, int(offset), seq))
        occupied = set()
        for quality, v, transpose, seq in sorted(candidates, reverse=True):
            if quality < 7. or any(j in occupied for i, j in seq):
                continue
            occupied.update(j for i, j in seq)
            result.append((quality, v, transpose, seq))
    return sorted(result, reverse=True)


def db(x):
    return 10 * np.log10(np.maximum(1e-15, x))


def smooth(x, sigma=1.5):
    return ndi.gaussian_filter1d(x, sigma, axis=0, mode='nearest')


def frame(t):
    return round(t / STEP)


def spectrum():
    """Separate high-frequency consonants from a harmonic spectrum.

    The short window is used only for consonants. The longer window has
    enough frequency resolution for descending half steps in the lower parts.
    """
    rate, wav = wavfile.read(ROOT / 'choir.wav', mmap=True)
    norm = 1. / np.iinfo(wav.dtype).max if wav.dtype.kind == 'i' else 1.
    x = wav.astype(np.float32) * norm
    hop = round(rate * STEP)
    half = round(.03 * rate)
    signal_pad = np.pad(x, ((half, half), (0, 0)))
    blocks = np.lib.stride_tricks.sliding_window_view(signal_pad, 2*half, axis=0)[::hop]
    hf = np.empty((len(blocks), 2))
    level = np.empty(len(blocks))
    window = np.hanning(2 * half).astype('float32') / half
    bins = fft.rfftfreq(2 * half, 1/rate)
    band = (bins > 5000) & (bins < 13500)
    for i in range(0, len(blocks), 160):
        chunk = blocks[i:i+160]
        power = np.abs(fft.rfft(chunk * window, axis=2, workers=2))**2
        hf[i:i+len(chunk)] = db(np.median(power[:, :, band], axis=2))
        level[i:i+len(chunk)] = db(power.sum(axis=2).mean(axis=1))
    del signal_pad, blocks
    # Anti-alias before reducing the working sample rate.
    divisor = max(1, rate // 12000)
    low_rate = signal.resample_poly(x, 1, divisor, axis=0)
    del x
    rate = rate / divisor
    hop, half = round(rate * STEP), round(.082 * rate)
    blocks = np.lib.stride_tricks.sliding_window_view(
        np.pad(low_rate, ((half, half), (0, 0))), 2 * half, axis=0)[::hop]
    fftsize = 4096
    window = np.hanning(2 * half).astype('float32') / half
    bins = fft.rfftfreq(fftsize, 1 / rate)
    cap = np.searchsorted(bins, 3600)
    out = np.empty((len(blocks), cap), dtype='float32')
    for i in range(0, len(blocks), 96):
        chunk = blocks[i:i+96]
        amp = fft.rfft(chunk * window, n=fftsize, axis=2, workers=2)
        out[i:i+len(chunk)] = (np.abs(amp[:, :, :cap])**2).mean(axis=1)
    size = min(len(out), len(hf))
    return bins[:cap], out[:size], smooth(hf[:size], 1.2), smooth(level[:size], 1.9)


def estimate_tuning(freq, power, pulse):
    # Estimate a slowly varying circular mean in semitones from spectral
    # peaks. A peak at an octave of the note votes for the same phase.
    ix = np.argmax(power[:, 1:], axis=1) + 1
    ip = ix.clip(1, len(freq)-2)
    k = np.arange(len(ix))
    slope = db(power[k, ip+1]) - db(power[k, ip-1])
    width = 2 * db(power[k, ip]) - db(power[k, ip-1]) - db(power[k, ip+1])
    mid = freq[ip] + np.clip(.5*slope/np.maximum(width,.01), -.5, .5)*freq[1]
    offset = 12*np.log2(mid / 440.)
    z = np.exp(2j*np.pi*offset)
    sigma = 3.5*np.median(np.diff(pulse)) / STEP
    z = smooth(z.real, sigma) + 1j * smooth(z.imag, sigma)
    angle = np.unwrap(np.angle(z)) / (2*np.pi)
    return angle - np.rint(np.median(angle))


class Recording:
    def __init__(self, pulse, base):
        freq, power, hf, self.level = spectrum()
        self.pulse = pulse
        self.period = float(np.median(np.diff(pulse)))
        self.dt = np.gradient(pulse)
        self.df = freq[1]
        self.times = np.arange(len(power)) * STEP
        self.tuning = estimate_tuning(freq, power, pulse)
        self.power = ndi.gaussian_filter1d(power, .9, axis=1)
        self.full = smooth(db(power.sum(axis=1)), 1.5)
        # A consonant is a brief, relatively loud broadband burst in the
        # high-frequency floor. Detect it in each channel before combining.
        noise = ndi.percentile_filter(hf, 30, size=(51, 1))
        baseline = ndi.percentile_filter(self.level, 75, size=91)
        gain = np.maximum(hf - noise, 0.)
        norm = hf - baseline[:, None]
        self.hf = smooth(gain * np.clip((norm+77)/10, 0., 1.), .9)
        self.cache = {}
        active = defaultdict(lambda: np.zeros(len(power), dtype=bool))
        for r in base:
            active[r['midi']][frame(r['start']):frame(r['end'])] = True
        self.density = smooth(np.sum(list(active.values()), axis=0).astype(float), 3.)

    def beat(self, time):
        return int(np.abs(self.pulse-time).argmin())

    def beat_time(self, time, shift):
        # Continuous phase avoids an entire beat of error at midpoint ties.
        grid = np.arange(len(self.pulse))
        count = np.interp(time, self.pulse, grid)
        phase = count + shift - .67*np.sin(2*np.pi*count)/(2*np.pi)
        return float(np.interp(phase, grid, self.pulse))

    def harmonics(self, midi):
        if midi not in self.cache:
            f0 = 440. * 2.**((midi+self.tuning-69.)/12.)
            count = min(10, int((self.power.shape[1]-3)*self.df/(f0.max()*1.045)))
            harmonics = np.arange(1, count+1)
            t = np.arange(len(self.times))[:, None]
            center = f0[:, None] * harmonics / self.df
            # Use nearby bins for the individual overtones. The narrow
            # window keeps one note's partials out of adjacent semitones.
            stripe = np.zeros_like(center)
            for detune in (-.28, -.14, 0., .14, .28):
                n = center * 2.**(detune/12)
                lo = n.astype(int)
                weight = n-lo
                stripe += self.power[t, lo] * (1.-weight) + self.power[t, lo+1] * weight
            vol = smooth(db(stripe / 5.), 1.25)
            # A log-relative scale lets a quieter second harmonic matter
            # when the vowel makes a broad fundamental nearly ambiguous.
            rel = np.clip((vol[:, :5] - self.full[:, None] + 43.)/34., 0., 1.15)
            weights = 1. / np.arange(1, rel.shape[1]+1)**.67
            tone = (rel * weights).sum(axis=1) / weights.sum()
            shape = np.maximum(vol, vol.max(axis=1, keepdims=True) - 45.)
            shape = smooth(shape, 2.6)
            delta = np.roll(shape, -9, axis=0) - np.roll(shape, 9, axis=0)
            color = .55*np.std(delta, axis=1) + .45*np.std(delta[:, :5], axis=1)
            self.cache[midi] = (tone, color, vol, rel)
        return self.cache[midi]


def statements(template, base, rec, aligned=None):
    if aligned is None:
        runs = runs_by_part(base, rec.pulse)
        paths = get_paths(template, runs)
    else:
        runs, paths = aligned
    statements = []
    for fit, part, transpose, path in paths:
        events = {}
        for i, j in path:
            r = runs[part][j].copy()
            r['original'] = (r['start'], r['end'])
            events[i] = r
        states = np.concatenate([rec.density[frame(r['start']):frame(r['end'])]
                                 for r in events.values()])
        sparse = np.median(states) < 1.5
        statements.append(dict(part=part, transpose=transpose, events=events,
                               fit=fit, sparse=bool(sparse)))
    return statements


def cuts_in_run(notes, r, period):
    a, b = r['original']
    return sorted(n['start'] for n in notes if
                  n['part'] == r['part'] and n['midi'] == r['midi']
                  and a+.40*period < n['start'] < b-.40*period)


def learn_cues(statements, attacks, rec):
    """Vote once per independently sung unison, not once per score part.

    A change of vowel quality alone is insufficient. A transfer needs a
    corresponding articulation in an independently performed statement.
    Measure offsets in pulses so extra sustained beats are tolerated.
    """
    examples = defaultdict(dict)
    for voice in statements:
        if not voice['sparse']:
            continue
        for i, r in voice['events'].items():
            a, b = r['original']
            key = (a, b, r['midi'])
            if key in examples[i]:
                continue
            observations = []
            for cut in cuts_in_run(attacks, r, rec.period):
                x, y = frame(cut), frame(a)
                prev = rec.level[max(y, x-22):x]
                core = rec.level[max(y, x-51):x-14]
                restart = (len(core) > 3 and
                           np.percentile(core, 70)-np.percentile(prev, 25) > 12.)
                noise = rec.hf[max(y, x-round(.47*rec.period/STEP)):x+1].mean(axis=1)
                sibilant = bool(len(noise) and np.max(noise) > 9.)
                observations.append(dict(time=cut, fraction=(cut-a)/(b-a),
                                         fricative=sibilant,
                                         lead=(cut-a)/rec.dt[rec.beat(a)],
                                         tail=(b-cut)/rec.dt[rec.beat(b)],
                                         restart=restart))
            examples[i][key] = observations
    cues = defaultdict(list)
    for i, by_line in examples.items():
        lines = list(by_line.values())
        if len(lines) < 2:
            continue
        # Start from the most conservative articulation and look for the
        # same cut, in sequence, in each alternative performance.
        ref = min(lines, key=len)
        used = set()
        for c in ref:
            votes = []
            selected = []
            for k, line in enumerate(lines):
                options = []
                for j, other in enumerate(line):
                    if (k,j) in used:
                        continue
                    dist = min(abs(other['lead']-c['lead']),
                               abs(other['tail']-c['tail']),
                               4*abs(other['fraction']-c['fraction']))
                    options.append((dist, j, other))
                if options:
                    dist, j, other = min(options)
                    if dist < .67:
                        votes.append(other)
                        selected.append((k,j))
            if len(votes) < 2:
                continue
            used.update(selected)
            fraction = np.median([o['fraction'] for o in votes])
            if .44 < fraction < .61 and len(ref) == 1:
                # In short two-syllable holds the second syllable is close
                # to halfway even when local rubato adds a little time.
                rule = ('middle', .5)
            else:
                field = 'lead' if fraction < .61 else 'tail'
                rule = (field, max(1, round(float(np.median([o[field] for o in votes])))))
            cues[i].append(dict(rule=rule, rest=all(o['restart'] for o in votes),
                                fricative=any(o['fricative'] for o in votes),
                                examples=[o['time'] for o in votes]))
    return dict(cues)


def fundamental_change(rec, a, b, old, new):
    """Local evidence of a handoff; reflection tails decay gradually."""
    ids = np.arange(frame(a), frame(b)+1).clip(6, len(rec.times)-9)
    old_tone, _, _, old_strength = rec.harmonics(old)
    new_tone, _, _, new_strength = rec.harmonics(new)
    tone = .66 * (new_tone-old_tone) + .34 * (new_strength[:,0]-old_strength[:,0])
    step = (tone[ids+8] - tone[ids-6])
    rise = new_tone[ids+7] - new_tone[ids-5]
    return ids, .55*step + .45*rise


def recover_missing(voice, template, rec):
    """Insert a skipped pitch only if its own sustained overtone stack
    supports the hypothesis. The neighbors define time and octave.
    """
    events = voice['events']
    if not voice['sparse']:
        return
    anchors = sorted(events)
    for p, q in zip(anchors, anchors[1:]):
        if not 1 < q-p <= 3:
            continue
        left, right = events[p], events[q]
        if abs(left['end']-right['start']) > .33*rec.period:
            continue
        a, b = left['start'], right['start']
        src = template[p]['start']
        scale = (b-a) / (template[q]['start']-src)
        if not .68 < scale < 1.42:
            continue
        inserts = {}
        last = left
        for i in range(p+1, q):
            predicted = a+scale*(template[i]['start']-src)
            midi = template[i]['midi'] + voice['transpose']
            span = scale*(template[i]['end']-template[i]['start'])
            rad = min(.46*span, .36*rec.period)
            ids, score = fundamental_change(rec, predicted-rad, predicted+rad,
                                            last['midi'], midi)
            score -= .105*((ids*STEP-predicted)/rad)**2
            ix = int(ids[np.argmax(score)])
            t = round(ix*STEP, 2)
            post = slice(ix+2, min(frame(b), ix+round(.75*span/STEP)))
            if post.stop-post.start < 5 or t-last['start'] < .36*rec.period:
                break
            tone, _, _, strengths = rec.harmonics(midi)
            prev = rec.harmonics(last['midi'])[0]
            # Both the fundamental and at least one upper partial must
            # support a new note. Reject coincidental background peaks.
            upper = strengths[post, 1:4].max(axis=1)
            if (np.mean(tone[post]) < .37 or
                    np.mean(strengths[post, 0]) < .56 or
                    np.mean(upper) < .33 or
                    np.mean(tone[post]-prev[post]) < -.15 or
                    score.max() < .075):
                break
            last = inserts[i] = dict(start=t, end=b, midi=midi,
                                     part=voice['part'], rows=[], original=(t,b))
        if len(inserts) == q-p-1:
            events.update(inserts)
            for i in range(p, q):
                events[i]['end'] = events[i+1]['start']


def nearest_time(t):
    return round(float(t)/STEP)*STEP


def valid_joint(left, right, dt):
    return abs(left['end']-right['start']) <= .22*dt


def adjust_joint(left, right, time, dt):
    if not valid_joint(left, right, dt):
        return
    if left['start']+.43*dt < time < right['end']-.43*dt:
        left['end'] = right['start'] = round(nearest_time(time), 2)


def retime(voice, cues, attacks, rec):
    """Retain established anchors unless local evidence justifies a move."""
    events = voice['events']
    for i in sorted(events):
        if i-1 not in events:
            continue
        left, current = events[i-1], events[i]
        here = current['start']
        step = rec.beat(here)
        dt = rec.dt[step]
        if not valid_joint(left, current, dt):
            continue
        delta = rec.pulse[step] - here
        ix = frame(here)
        # On a crowded entry, the next pitch can already be present in a
        # different section. Check whether the current note is short one
        # entire syllable relative to the independent unisons.
        previous_cues = cues.get(i-1, [])
        if (previous_cues and
                here-left['start'] < .69*(len(previous_cues)+1)*dt and
                current['end']-here > 2.45*dt):
            holds = [x for x in attacks if x['part'] == voice['part']
                     and x['midi'] == left['midi']
                     and x['start'] <= here+.3*dt and x['end'] >= here+.68*dt]
            if holds:
                after = max(x['end'] for x in holds)
                if after-here < 1.6*dt:
                    _, _, _, strength = rec.harmonics(left['midi'])
                    new_tone = rec.harmonics(current['midi'])[0]
                    high = np.mean(strength[ix:frame(here+.65*dt), 0])
                    new = np.mean(new_tone[frame(after):frame(after+.35*dt)])
                    if high > .68 and new > .31:
                        goal = .55*after + .45*rec.beat_time(here, 1)
                        adjust_joint(left, current, goal, dt)
                        continue
        ids, change = fundamental_change(rec, here-.5*dt, here+.5*dt,
                                         left['midi'], current['midi'])
        peak = int(ids[np.argmax(change)])
        near = float(change[np.argmin(abs(ids-ix))])
        shift = STEP*(peak-ix)
        if voice['sparse']:
            # In a single-pitch unison a decisive change of harmonic stack
            # can overrule the incoming boundary, even in a slow cadence.
            if (change.max() > .29 and change.max()-near > .105 and
                    abs(shift) > .135*dt and
                    (abs(delta-shift) < .25*dt or change.max()-near > .23)):
                adjust_joint(left, current, here + .80*shift, dt)
            continue
        # Repeated soft syllables following a fricative can present as one
        # stable pitch. The consonant and grid can identify its first onset.
        if len(cues.get(i, [])) > 1:
            lo = max(0, ix-round(.84*dt/STEP))
            if lo >= ix:
                continue
            burst = rec.hf[lo:ix].mean(axis=1)
            burst_time = STEP*(lo+int(burst.argmax()))
            onset = burst_time + .20*dt
            # Anchor to the consonant itself before looking up the pulse.
            # A late vowel estimate can be nearer the following beat.
            nearby = rec.pulse[rec.beat(onset)]
            if (burst.max() > 9. and abs(onset-nearby) < .22*dt
                    and .22*dt < here-onset < .62*dt):
                adjust_joint(left, current, .55*onset + .45*nearby, dt)
                continue
        if change.max() > .17 and abs(shift) < .46*dt:
            gain = np.clip((change.max()-near-.045)/.095, 0., 1.)
            gain *= np.exp(-.5*((delta-shift)/(.21*dt))**2)
            gain *= min(1., abs(delta)/(.15*dt))
            if gain > .18:
                adjust_joint(left, current, here+gain*(.62*shift+.20*delta), dt)


def expected_boundary(rule, r, rec):
    kind, offset = rule
    a, b = r['start'], r['end']
    if kind == 'lead':
        return rec.beat_time(a, offset)
    if kind == 'tail':
        return rec.beat_time(b, -offset)
    return a + offset*(b-a)


def measure_boundary(r, cue, sparse, attacks, rec):
    """Constrain the acoustically measured attack to its local subdivision."""
    a, b, m = r['start'], r['end'], r['midi']
    goal = expected_boundary(cue['rule'], r, rec)
    local = rec.dt[rec.beat(goal)]
    low = max(a+.40*local, goal-.36*local)
    high = min(b-.40*local, goal+.36*local)
    if low > high:
        return None
    ids = np.arange(frame(low), frame(high)+1).clip(0, len(rec.times)-1)
    next_id = np.minimum(ids+8, len(rec.times)-1)
    tone, color, _, _ = rec.harmonics(m)
    # In dense passages a neighboring part can produce a stronger articulation
    # than this one. The pulse and unison timing then receive more weight.
    timing = ((ids*STEP-goal) / (.245*local))**2
    timbre = np.clip((color[ids]-2.) / 4., 0., 1.4)
    brightness = np.clip((tone[next_id]-tone[np.maximum(0, ids-5)])/.24, 0., 1.)
    lead = round(.2*local/STEP)
    hiss = np.clip((rec.hf[np.maximum(0, ids-lead)].mean(axis=1)-4.) / 11., 0., 1.35)
    known = np.zeros(len(ids))
    for cut in cuts_in_run(attacks, r, rec.period):
        known = np.maximum(known, np.exp(-.5*((ids*STEP-cut)/(.13*local))**2))
    if cue['rest']:
        fresh = np.clip((rec.level[next_id]-rec.level[np.maximum(0, ids-2)]-4.)/12., 0., 1.)
    else:
        fresh = np.zeros(len(ids))
    auditory = .52*timbre + .23*brightness + .73*hiss + 1.10*fresh
    if sparse:
        score = auditory + .55*known - .40*timing
    else:
        score = .65*auditory + .35*known - .69*timing
    # Average nearby plausible attacks; two singers may begin the same
    # syllable a few frames apart. A hard maximum would jump between them.
    weights = np.exp((score-score.max())/.16)
    candidate = float(np.average(ids*STEP, weights=weights))
    # A millisecond-scale release of a fricative can supply a more precise
    # time than the midpoint of two voiced vowels. Only do this when the
    # isolated performances also demonstrated the corresponding sound.
    if cue['fricative'] and cue['rule'][0] == 'middle':
        left = frame(max(a+.15*local, goal-.81*local))
        right = frame(min(b-.55*local, goal+.44*local))
        noise = rec.hf[left:right].mean(axis=1)
        if len(noise) and noise.max() > 10.:
            peak = (left + np.argmax(noise)) * STEP
            direct = peak + .20*local
            adjusted = .80*direct + .20*candidate
            if a+.42*local < adjusted < b-.42*local:
                candidate = adjusted
    return round(nearest_time(candidate), 2)


def sparse_release(r, start, stop, attacks, rec):
    """Shorten a note only for a sustained decay or a lower-octave handover."""
    target = [x for x in attacks if x['part'] == r['part'] and
              x['midi'] == r['midi'] and x['start'] < start+.6*rec.period and
              x['end'] > start+.95*rec.period and 0 < stop-x['end'] < 2*rec.period]
    if not target:
        return stop
    end = max(x['end'] for x in target)
    earlier = rec.level[frame(max(start, end-1.7*rec.period)):frame(end)]
    later = rec.level[frame(end):frame(stop)]
    if len(earlier) < 3 or len(later) < 3:
        return stop
    if np.percentile(earlier, 75)-np.percentile(later, 40) > 6:
        return end
    if any(x['start'] == end and x['midi'] == r['midi']-12 for x in attacks):
        return end
    return stop


def articulate(voice, cues, attacks, rec):
    rows = []
    for i, r in sorted(voice['events'].items()):
        a, b = r['start'], r['end']
        cuts = []
        for cue in cues.get(i, []):
            cut = measure_boundary(r, cue, voice['sparse'], attacks, rec)
            if cut is not None and (not cuts or cut-cuts[-1] > .39*rec.period):
                cuts.append(cut)
        points = [a]+cuts+[b]
        for x, y in zip(points, points[1:]):
            stop = y
            if voice['sparse'] and y-x > 2.3*rec.period:
                stop = sparse_release(r, x, y, attacks, rec)
            rows.append(dict(start=x, end=stop, midi=r['midi'], part=r['part']))
    return rows


def refine(base, template, attacks, pulse, verbose=False):
    def unchanged(reason):
        if verbose:
            print(f"No articulation transfer ({reason}). Preserved {len(base)} input rows.")
        return sorted(base, key=lambda r: (r['start'], r['part'], r['midi'], r['end']))

    if not base or not attacks or not template or len(template) < 4:
        return unchanged('no usable melody template or attack list')
    pulse = np.asarray(pulse, dtype=float)
    if (pulse.ndim != 1 or len(pulse) < 4 or not np.isfinite(pulse).all()
            or np.any(np.diff(pulse) <= 0)):
        return unchanged('insufficient pulse track')
    if (any(n['end'] <= n['start'] or n['start'] < 0 for n in base+template)
            or any(r['start'] >= s['start'] for r, s in zip(template, template[1:]))):
        return unchanged('non-positive or unordered template timing')
    runs = runs_by_part(base, pulse)
    paths = get_paths(template, runs)
    time_spans = {(runs[part][seq[0][1]]['start'], runs[part][seq[-1][1]]['end'])
                  for _, part, _, seq in paths}
    if len(time_spans) < 2:
        return unchanged('fewer than two independent melody statements')
    # Check file duration without allocating a complete spectrum. A short
    # excerpt should preserve existing estimates rather than invent repeats.
    rate, data = wavfile.read(ROOT / 'choir.wav', mmap=True)
    duration = len(data) / rate
    if duration < max(4*np.median(np.diff(pulse)), 2.) or data.ndim != 2 or data.shape[1] != 2:
        return unchanged('short excerpt or non-stereo recording')
    if duration + STEP < max(n['end'] for n in base):
        return unchanged('note times exceed the available audio')
    del data
    rec = Recording(pulse, base)
    voices = statements(template, base, rec, aligned=(runs, paths))
    cues = learn_cues(voices, attacks, rec)
    if not cues:
        return unchanged('no independently repeated syllable boundaries')
    untouched = set(range(len(base)))
    out = []
    for voice in voices:
        for ev in voice['events'].values():
            for j in ev['rows']:
                untouched.remove(j)
        original_count = len(voice['events'])
        recover_missing(voice, template, rec)
        retime(voice, cues, attacks, rec)
        new_notes = articulate(voice, cues, attacks, rec)
        out.extend(new_notes)
        if verbose:
            print(f"{voice['part']:>2} {new_notes[0]['start']:6.2f}s, "
                  f"{original_count:2d} matches, "
                  f"{len(voice['events'])-original_count} restored, "
                  f"{len(new_notes)-len(voice['events'])} syllable breaks")
    out.extend(base[i] for i in sorted(untouched))
    out.sort(key=lambda r: (r['start'], r['part'], r['midi'], r['end']))
    assert all(r['start'] < r['end'] for r in out)
    assert all(base[i] in out for i in untouched)
    if verbose:
        print(f"{len(base)} input, {len(untouched)} unmatched rows preserved, "
              f"{len(out)} output, {sum(map(len,cues.values()))} shared cues")
    return out



if __name__ == '__main__':
    notes = refine(*inputs(), verbose=True)
    (ROOT / 'reprise_n.json').write_text(json.dumps(notes, indent=2)+'\n', encoding='utf-8')
