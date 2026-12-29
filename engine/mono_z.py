"""Recover a delayed upper entry when a mono restatement changes key interval.

Uses the unaltered upper_i estimates for this input and the existing imitator_l
decoder. Only a rejected, already staggered entrance is eligible. A second
phrase in another interval must add independent pitched attacks at the same
delay. The timing refinements use local mono vowel transitions and pulse
spacing. There are no stored melodies, onset labels, or reference tracks.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.io.wavfile import read as read_wave


def _engine(folder, name='imitator_l'):
    # Use private module globals so that a worker for a different cache, or
    # concurrent calls on another recording, cannot change the source path.
    code = Path(__file__).resolve().with_name(name+'.py')
    if not code.is_file():
        code = Path(__file__).resolve().parent/'v4'/'engine'/(name+'.py')
    if not code.is_file():
        from importlib import import_module
        code = Path(import_module(name).__file__)
    spec = importlib.util.spec_from_file_location('_local_imitation',code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = Path(folder) if folder is not None else code.parent
    return module


def _mono(folder):
    _, samples = read_wave(Path(folder)/'choir.wav',mmap=True)
    if samples.ndim==1 or samples.shape[1]==1:
        return True
    return all(np.array_equal(samples[:,0], samples[:,i]) for i in range(1,samples.shape[1]))


def _triplet(raw, pitch, start, gap):
    """Verify a direct, independently renewed pitch before the fitted pair."""
    y = raw[:,pitch-32]
    peaks = []
    for offset in (-1,0,1):
        center = start+offset*gap
        lo,hi = int(round(center-.12*gap)),int(round(center+.58*gap))
        if not 0<=lo<hi<=len(y):
            return None
        i = lo+int(np.argmax(y[lo:hi]))
        if y[i]<.62:
            return None
        peaks.append(i)
    if min(np.diff(peaks))<.66*gap or max(np.diff(peaks))>1.35*gap:
        return None
    drops = [min(y[a],y[b])-np.min(y[a:b]) for a,b in zip(peaks,peaks[1:])]
    if min(drops)<.35:
        return None
    return dict(peaks=[int(i) for i in peaks],trough_contrast=[round(float(x),3) for x in drops])


def recover_start(seg, motif, sal, atk, d, upper=None):
    """Backtrack only a mono pair's leading notes, in place, before refinement.

    Call on a raw upper_i.detect segment for a known mono source. Keep its
    original lag, suffix, and full-phrase checks. If the early path does not
    rejoin the old path at consecutive boundaries, return without editing.
    """
    up = _engine(None,'upper_i') if upper is None else upper
    old = seg['items']
    start, lag = old[0][1],seg['lag']
    if not lag or len(old)<9 or len(seg.get('checks',[]))<2:
        return None
    peaks = _triplet(d['raw'],old[0][0],start,lag)
    if not peaks:
        return None
    # A room tail can elongate a weak pickup in the original template. Test
    # the phrase's own short duration against all candidate lag fits.
    widths = np.array([n['end']-n['start'] for n in motif])
    short = float(np.median(widths[widths<=np.median(widths)]))
    adjusted = [dict(motif[0],end=motif[0]['start']+min(short,widths[0]))]+motif[1:]
    offsets,curve,back = up.align_pairs(adjusted,sal,atk,old[-1][2])
    span = min(8,max(4,round(len(motif)*.20)))
    def prefix(seq,gap):
        levels = []
        for p,b,c in seq[:span]:
            b,c = b+2*gap,c+2*gap
            if b<0 or b>=c or c>len(sal):
                return 0.
            levels.append(sal[b:c,p-32].mean())
        return float(np.mean(levels))
    base = prefix(old,lag)
    choices = []
    for k in np.argsort(-curve):
        if curve[k]<curve.max()-.015:
            break
        gap,seq = int(offsets[k]),back(k)
        shift = start-seq[0][1]
        if not .62*lag<shift<1.40*lag or abs(gap-lag)>.25*lag:
            continue
        if not all(-.13*gap<=t-seq[0][1]-j*gap<=.65*gap for j,t in enumerate(peaks['peaks'])):
            continue
        if min(np.mean([d['evidence'][b+off:c+off,p-32].mean() for p,b,c in seq])
               for off in (0,gap))<.67:
            continue
        # The first pair can be nearly tied in both alignments. The extra
        # prefix is independent evidence for the earlier interpretation.
        third = prefix(seq,gap)
        if third<.70 or third-base<.12:
            continue
        choices.append((float(curve[k])+.08*third,int(k),seq,third))
    if not choices:
        return None
    _,k,seq,third = max(choices,key=lambda x:x[0])
    gap = int(offsets[k])
    checks = []
    for left,right in ((0,len(motif)//2),(len(motif)//2,len(motif))):
        opts,score,_ = up.align_pairs(adjusted[left:right],sal,atk,seq[right-1][2])
        best = int(np.argmax(score))
        if score[best]-score[0]<.04 or abs(opts[best]-gap)>.30*gap:
            return None
        checks.append(dict(first_index=left,num_notes=right-left,
                           delay_seconds=float(opts[best]/up.FPS),
                           gain_over_shortest_delay=round(float(score[best]-score[0]),4)))
    if len(seq)!=len(old):
        return None
    close = np.array([abs(a[1]-b[1])<.33*lag for a,b in zip(old,seq)])
    join = np.flatnonzero(close[:-1]&close[1:])
    if not len(join) or not 2<=join[0]<=len(old)*.5:
        return None
    j = int(join[0])
    last = seq[j-1]
    if old[j][1]-last[1]<.5*(last[2]-last[1]):
        return None
    prefix_items = seq[:j-1]+[(last[0],last[1],old[j][1])]
    updated = prefix_items+old[j:]
    retained = prefix(updated,lag)
    if retained<.70 or retained-base<.12:
        return None
    seg['items']=updated
    return dict(initial_start=float(start/up.FPS),start=float(seq[0][1]/up.FPS),
                lag=float(lag/up.FPS),alternative_lag=float(gap/up.FPS),changed_prefix=j,
                restored_checks=checks,retained_prefix=round(retained,3),
                pickup_peaks=[round(t/up.FPS,2) for t in peaks['peaks']],
                trough_contrast=peaks['trough_contrast'],joint_deficit=round(float(curve.max()-curve[k]),5),
                former_third_prefix=round(base,3),third_prefix=round(third,3))


def upper_infer(notes, combined=None, folder=None):
    """Optional drop-in upper_i.infer for delayed mono phrases."""
    up = _engine(folder,'upper_i')
    if not _mono(up.ROOT):
        return up.infer(notes,combined)
    original = up.detect
    audit = []
    def detect(motif,sal,atk,d):
        segments = original(motif,sal,atk,d)
        for seg in segments:
            test = recover_start(seg,motif,sal,atk,d,up)
            if test:
                audit.append(test)
        return segments
    up.detect = detect
    rows,trace = up.infer(notes,combined)
    if audit:
        trace['mono_backtrack'] = audit
    return rows,trace


def _backtrack_if_needed(engine, notes, trace, voice_g):
    """Also handle existing upper_i caches from before the optional refit."""
    if trace is None:
        trace = engine.read('upper_i_trace')
    if trace.get('mono_backtrack') or not trace.get('template'):
        return notes,trace
    delayed = [h for h in trace['repetitions'] if h['delay_seconds']>0]
    if not delayed or not (engine.ROOT/'combined_v4input.json').is_file():
        return notes,trace
    with np.load(engine.ROOT/'evidence.npz') as evidence:
        raw = evidence['raw']
    p = trace['template'][0]['midi']
    if any(_triplet(raw,p,engine.frame(h['start']),engine.frame(h['delay_seconds'])) for h in delayed):
        base = engine.read('voice_g') if voice_g is None else voice_g
        alternative,report = upper_infer(base,engine.read('combined_v4input'),engine.ROOT)
        if report.get('mono_backtrack'):
            return alternative,report
    return notes,trace


def _regions(route):
    """Measure coherent interval runs without treating shared notes as attacks."""
    k = 0
    out = []
    while k<len(route):
        interval = route[k][0]
        end = k+1
        while end<len(route) and route[end][0]==interval:
            end += 1
        if interval is not None and end-k>=4:
            notes = np.array([row[1] for row in route[k:end]])
            gain, novelty, isolated, salience, overlap = notes[:,3:].T
            out.append(dict(start=k,end=end,interval=int(interval),
                            reward=round(float(gain.sum()),3),level=round(float(salience.mean()),3),
                            attacks=int(np.sum((novelty>.45)&(overlap<.65))),
                            independent=int(np.sum((isolated>.45)&(overlap<.65)))))
        k = end
    return out


def _fallback(engine, sound, meter, notes, info):
    """Test a changed interval while retaining the original delay peak."""
    if not meter.delay or info['detected'] or not info['groups']:
        return None,info
    lag = info['best_delay_beats']
    scores = info['sweep']
    peak = max(v for _,v in scores)
    margin = peak-max((v for t,v in scores if abs(t-lag)>=.9),default=0.)
    checks = meter.seg.get('phrase_checks',[])
    # Check the leader and first follower in separate parts of the phrase.
    if (len(checks)<2 or any(abs(h['delay_seconds']-meter.seg['delay_seconds'])>.42*meter.pulse
                              or h['gain_over_shortest_delay']<=0 for h in checks)
            or margin<=1.7 or info['novel_attacks']<2):
        return None,info
    occ,on = engine.occupancy([n for n in notes if n['part'] in ('S','S2')],sound)
    route = engine.voiced_segments(sound,meter,occ,on,lag)
    regions = _regions(route)
    audit = dict(original_groups=info['groups'],original_attacks=info['novel_attacks'],
                 delay_margin=round(margin,3),regions=regions,accepted=False)
    info['mono_test'] = audit
    if len(regions)<2:
        return None,info
    first = regions[0]
    if first['start']!=0 or first['interval']!=0 or first['attacks']<2 or first['independent']<2:
        return None,info
    # A partial imitation can leave a short gap in the hearing of a unison.
    # Do not let an unrelated later harmony justify an earlier entrance.
    following = next((q for q in regions[1:] if q['interval']!=0 and
                      q['start']-first['end']<=2 and q['attacks']>=2 and q['independent']>=2),None)
    if not following:
        return None,info
    pair = [first,following]
    distinct = sum(q['attacks'] for q in pair)
    support = sum(q['end']-q['start'] for q in pair)
    # A new transposition costs one state change in the original decoder.
    reward = sum(q['reward'] for q in pair)-1.1
    audit.update(reward=round(reward,3),independent_attacks=distinct)
    if (reward<=3.3 or min(q['reward'] for q in pair)<1.0 or min(q['level'] for q in pair)<.68
            or support<8 or distinct<4):
        return None,info
    audit['accepted']=True
    info.update(detected=True,groups=[(q['start'],q['end']) for q in pair],
                novel_attacks=distinct,transpositions=[q[0] for q in route])
    return route,info


def _release(engine, sound, nov, before, after, predicted, pulse):
    """Set a cadence boundary from the end of the outgoing vowel.

    The next vowel may already be present in the leading part. Favor the
    measured loss of the preceding pitch when the entry is a unison.
    """
    at = after['start']
    if before['midi']==after['midi'] or abs(before['end']-at)>.05:
        return None
    if not .18*pulse < predicted-at < pulse:
        return None
    left = max(at-.48*pulse,predicted-.75*pulse,before['start']+.42*pulse)
    right = min(at+1.19*pulse,predicted+.72*pulse,after['end']-.42*pulse)
    index = np.arange(max(6,engine.frame(left)),min(sound.n-6,engine.frame(right)+1))
    if not len(index):
        return None
    p,q = before['midi']-engine.BASE,after['midi']-engine.BASE
    def level(pitch, offset):
        return sound.sal[index[:,None]+np.arange(offset-1,offset+2),pitch].mean(1)
    loss = level(p,-4)-level(p,4)
    gain = level(q,4)-level(q,-4)
    onset = sound.onset[index,q]
    seconds = index/engine.FPS
    score = (1.1*loss+.6*gain+.23*onset+.06*nov[index,q]
             -.25*((seconds-predicted)/pulse)**2-.14*((seconds-at)/pulse)**2)
    j = int(score.argmax())
    if (loss[j]<.33 or level(q,4)[j]<.45 or gain[j]<-.20
            or seconds[j]-at<.18*pulse or score[j]<.35):
        return None
    return dict(at=at,new=engine.time(index[j]),predicted=round(float(predicted),3),
                previous_drop=round(float(loss[j]),3),next_level=round(float(level(q,4)[j]),3))


def _cadence(engine, notes, report, sound):
    grid = engine.read_pulses()
    if len(grid)<3:
        return
    nov = None
    for entry in report['entries']:
        if not entry.get('mono_test',{}).get('accepted') or not entry.get('tail'):
            continue
        starts = entry['tail']['starts']
        if not all(k in starts for k in ('S','S2','A')):
            continue
        if nov is None:
            nov = engine.syllables(sound)[0]
        anchor = np.argmin(abs(grid-starts['S']))
        fixes = []
        for part,lag in [('S2',entry['following_offset_beats']),('A',entry['best_delay_beats'])]:
            if anchor+lag>len(grid)-1:
                continue
            expected = float(np.interp(anchor+lag,np.arange(len(grid)),grid))
            fitted = entry['line']
            if part=='A' and (len(fitted)<2 or not fitted[-1] or not fitted[-2]):
                continue
            at = starts[part] if part=='S2' else fitted[-1]['start']
            seq = engine.sounding(notes,part)
            pair = next(((b,a) for b,a in zip(seq,seq[1:]) if abs(a['start']-at)<.005),None)
            if not pair:
                continue
            before,after = pair
            cut = _release(engine,sound,nov,before,after,expected,entry['pulse_seconds'])
            if not cut:
                continue
            old = before['end']
            before['end']=after['start']=cut['new']
            if part=='S2':
                starts[part]=cut['new']
            else:
                fitted[-2]['end']=fitted[-1]['start']=cut['new']
            # The cut report keeps a copy of the original pre-division note.
            for change in report['cuts']:
                n = change['note']
                if n['part']==part and n['midi']==before['midi'] and n['end']==old:
                    n['end']=cut['new']
            fixes.append(dict(part=part,**cut))
        entry['mono_test']['cadence']=fixes
    notes.sort(key=lambda n:(n['start'],n['part'],n['midi']))


def run(notes=None,trace=None,voice_g=None,folder=None):
    """Drop-in equivalent of imitator_l.run with a mono-only fallback."""
    engine = _engine(folder)
    if not _mono(engine.ROOT):
        return engine.run(notes,trace,voice_g)
    notes,trace = _backtrack_if_needed(engine,notes,trace,voice_g)
    original = engine.find_entry
    def entry(sound,meter,prior):
        route,info = original(sound,meter,prior)
        if route is not None:
            return route,info
        return _fallback(engine,sound,meter,prior,info)
    engine.find_entry = entry
    rows,report,sound = engine.run(notes,trace,voice_g)
    _cadence(engine,rows,report,sound)
    if trace.get('mono_backtrack'):
        report['mono_backtrack']=trace['mono_backtrack']
    return rows,report,sound
