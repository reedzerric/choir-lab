"""Refine shared choral pitches using stereo consonants and sung partials.

The estimates and spectral arrays are derived from the same user recording.
Only local events meeting an acoustic test are edited. Times are seconds.
No external audio, weights, pitch sequences or alignment are used.
"""
import json
from math import gcd
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import ndimage as ndi, signal
from scipy.fft import rfft
from scipy.io.wavfile import read as read_wave

ROOT = Path(__file__).resolve().parent
UPPER = ('S', 'S2', 'A')
LOWER = ('T', 'B')
PARTS = UPPER + LOWER
FPS = 25
START = 32

def read(name):
    return json.loads((ROOT/(name+'.json')).read_text(encoding='utf-8-sig'))

def feature(name):
    path=ROOT/name
    return path if path.exists() else ROOT/'v4/temp'/name

def initial():
    return [r for name,keys in [('imitator_l',UPPER),('tenor_m',LOWER)]
            for r in read(name) if r['part'] in keys]

def fr(sec): return int(round(FPS*sec))
def sec(i): return round(float(i)/FPS,2)
def quant(x): return round(float(x),3)

def interval(l,r): return slice(max(0,fr(l)),fr(r))
def segment(notes,part):
    return sorted([n for n in notes if n['part']==part],key=lambda n:(n['start'],-n['midi']))

def event(part,pitch,start,end):
    return dict(start=quant(start),end=quant(end),midi=int(pitch),part=part)

def smooth(data,width):
    return ndi.gaussian_filter1d(data,width,axis=0,mode='nearest')

def db(data):
    return 10*np.log10(np.maximum(data,1.e-9))

def segments(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)

def collect_frames(data,length,hop,count):
    pad=((length//2,max(length,(count+1)*hop+length-len(data))),(0,0))
    return np.lib.stride_tricks.sliding_window_view(np.pad(data,pad),length,axis=0)[::hop][:count]

def consonants(sr,wav,n):
    """Use the median across FFT bins to distinguish breath noise from vowel tones.

    The early stereo balance is less affected by diffuse room reflections.
    Use dB differences within each frequency band, combining across bands.
    """
    hop=round(sr/(2*FPS))
    width=3*hop
    frames=collect_frames(wav,width,hop,2*n)
    bands=[(3200,5000),(5000,8000),(8000,12000)]
    freq=np.fft.rfftfreq(width,1/sr)
    spans=[slice(*np.searchsorted(freq,[a,b])) for a,b in bands]
    window=np.hanning(width).astype('f')
    window*=2/window.sum()
    energy=np.zeros((2*n,len(spans),2),dtype='f')
    for start in range(0,len(frames),128):
        band=slice(start,start+128)
        power=abs(rfft(frames[band]*window,axis=2,workers=2))**2
        for k,sl in enumerate(spans):
            if sl.start<sl.stop:
                energy[band,k]=np.median(power[:,:,sl],axis=2)
    values=db(smooth(energy,1.1))
    hiss=values[:,1:].mean(axis=(1,2))
    pan=values[:,:,0]-values[:,:,1]
    peaks,props=signal.find_peaks(hiss,prominence=6.,distance=15,wlen=60)
    result=[]
    for k,prom in zip(peaks,props['prominences']):
        onset=pan[max(0,k-3):k+2].mean(axis=0)
        result.append(dict(t=round(float(k)/(2*FPS),2),rise=quant(prom),level=quant(hiss[k]),
                           spectral_pan=[quant(x) for x in onset],
                           pan=quant(np.average(onset,weights=[.27,.45,.28]))))
    return result,hiss

def partials(sr,wav,shift):
    """Local stereo energy in narrow bands following performance tuning."""
    rate=8000
    g=gcd(rate,sr)
    y=signal.resample_poly(wav.astype('f'),rate//g,sr//g,axis=0)
    n=len(shift)
    width,nfft=2080,4096
    frames=collect_frames(y,width,round(rate/FPS),n)
    window=np.hanning(width).astype('f')
    window*=2/window.sum()
    hz=440*2**((np.arange(START,85)[None,:]-69+shift[:,None])/12)
    bins=hz[:,:,None]*np.arange(1,9)*nfft/rate
    spread=np.maximum(2.,.031*bins)
    lo=np.clip(np.rint(bins-spread).astype(int),0,nfft//2)
    hi=np.clip(np.rint(bins+spread).astype(int),0,nfft//2)
    out=np.zeros((*bins.shape,2),'f')
    for start in range(0,n,96):
        sl=slice(start,start+96)
        power=abs(rfft(frames[sl]*window,nfft,axis=-1,workers=2))**2
        total=np.cumsum(power,axis=2,dtype='d')
        ix=np.arange(len(power))[:,None,None]
        out[sl]=np.maximum(1.e-9,total[ix,:,hi[sl]]-total[ix,:,lo[sl]])
    return smooth(out,1.)

class Recording:
    def __init__(self):
        with np.load(feature('evidence.npz')) as d:
            self.raw,self.ev,self.shift,self.scale=[d[k] for k in ('raw','evidence','shift','scale')]
        with np.load(feature('clarity.npz')) as d:
            self.direct,self.score,self.onset,self.tune=[d[k] for k in
                ('direct','score','attack','tune')]
        self.n=len(self.raw)
        self.pulses=np.load(feature('pulse.npy'))
        self.period=float(np.median(np.diff(self.pulses)))
        sr,wav=read_wave(ROOT/'choir.wav',mmap=True)
        if wav.ndim<2:
            wav=np.repeat(wav[:,None],2,axis=1)
        self.peaks,self.hiss=consonants(sr,wav[:,:2],self.n)
        self.power=partials(sr,wav,self.shift)
        self.level=db(self.power.mean(axis=3))
        self.pan=db(self.power[:,:,:,0])-db(self.power[:,:,:,1])
        self.local=self.level[:,:,0].max(axis=1)
        self.threshold=float(np.percentile(self.hiss,75))

    def strength(self,midi,l,r):
        sl=interval(l,r)
        i=midi-START
        enough=np.clip((self.level[sl,i,0]-self.local[sl]+25)/16,0,1)
        return float(np.mean(.34*enough+.33*self.ev[sl,i]+.33*self.score[sl,i]))

    def pan_at(self,midi,l,r,harmonics):
        sl=interval(l,r)
        stereo=self.power[sl,midi-START][:,harmonics].mean(axis=0)
        return float(np.median(db(stereo[:,0])-db(stereo[:,1])))

def learn_seating(rec,start,end,delay,count):
    # Panning must come from the performance. Look for regularly displaced
    # consonants on the already matched canon and take a robust median.
    points=[p for p in rec.peaks if start<p['t']<end and p['level']>=rec.threshold and p['rise']>8.]
    samples=[]
    for p in points:
        seq=[]
        for i in range(count):
            delta=p['t']+i*delay
            best=min(points,key=lambda q:abs(q['t']-delta))
            if abs(best['t']-delta)>.24*delay: break
            seq.append(best)
        if len(seq)==count:
            samples.append([q['pan'] for q in seq])
    if len(samples)<2: return None
    return np.median(samples,axis=0)

def pair_features(rec,p,q,peak,beat):
    """Look for a lower pickup before a new vowel on a sustained pitch.

    A vowel's upper partials can change by tens of dB at an entrance
    even if the fundamental is almost constant from the other singers.
    """
    t=peak['t']
    a=interval(t-.70*beat,t+.03)
    b=interval(t+.17,t+.96*beat)
    k,j=p-START,q-START
    strength=rec.strength(p,t-.7*beat,t+.03)
    tone=rec.strength(q,t+.17,t+.96*beat)
    f0=(rec.level[a,k,0]-rec.local[a]).mean()
    pickup=rec.level[:,k]
    prior=interval(t-1.55*beat,t-.98*beat)
    ascent=(np.mean(pickup[a,:3],axis=0)-np.mean(pickup[prior,:3],axis=0))
    gain=np.mean(rec.level[b,j,1:5],axis=0)-np.mean(rec.level[a,j,1:5],axis=0)
    return dict(peak,pickup=quant(strength),tone=quant(tone),relative_db=quant(f0),
                entering_pan=quant(rec.pan_at(p,t-.7*beat,t,[0,1,2])),
                destination_pan=quant(rec.pan_at(q,t+.13,t+.85*beat,[1,2,3])),
                onset_db=quant(np.median(ascent)),vowel_db=quant(np.median(gain)))

def approach(rec,peak,p,q,beat):
    # The consonant immediately precedes the opening of the new vowel.
    # Place the onset close to the upward change of the first few partials.
    t=peak['t']
    g=np.arange(fr(t),fr(t+.32)+1)
    c=rec.level[:,q-START,:4]
    rise=(c[g+3]-c[g-1]).clip(-5,14)
    qscore=rise@np.array([.18,.34,.29,.19])-.20*(g-fr(t+.12))**2
    change=int(g[np.argmax(qscore)])
    # Period changes matter near a cadence. Accept a pickup spanning two
    # pulses only when there is a separate, earlier acoustic onset.
    grid=np.arange(change-round(2.65*beat*FPS),change-round(.49*beat*FPS))
    k=p-START
    strength=rec.level[:,k,:3]@np.array([.54,.28,.18])
    rise=(strength[grid+4]-strength[grid-2]).clip(-6,16)
    ahead=rec.level[grid+5,k,0]-rec.local[grid+5]
    merit=.1*rise+rec.onset[grid+2,k]*.65+.35*np.clip((ahead+20)/13,0,1)
    d=(change-grid)/(beat*FPS)
    cost=np.minimum(5*(d-1)**2,.85+2*(d-2)**2)
    intact=np.minimum.accumulate(strength[grid+3][::-1])[::-1]
    cost+=np.maximum(strength[grid+3]-intact-8,0)*.12
    start=int(grid[np.argmax(merit-cost)])
    return sec(start),sec(change)

def line_order(events,seats,beat):
    # The earlier imitation supplies the order. A missed entry or a switch
    # of order is possible but requires stronger spatial evidence.
    y=np.array([[e['pan'],e['entering_pan'],e['destination_pan']] for e in events])
    diff=y[:,None,:]-seats[None,:,None]
    score=-(np.minimum((diff / np.array([2.4,4.,4.]))**2,5.)@np.array([1.,.45,.65]))
    count=len(seats)
    j=np.arange(count)
    expected=(j[:,None]+1)%count==j[None,:]
    repeat=(j[:,None]==j[None,:])
    values=score[0]
    prev=[]
    for i,e in enumerate(events[1:],1):
        gap=(e['t']-events[i-1]['t'])/beat
        regular=np.clip((7.-gap)/2.,0,1.)
        costs=values[:,None]+regular*(1.65*expected-.85*repeat)
        parent=costs.argmax(axis=0)
        prev.append(parent)
        values=score[i]+costs[parent,j]
    route=[int(np.argmax(values))]
    for parent in prev[::-1]:
        route.append(int(parent[route[-1]]))
    return route[::-1]

def recurring_order(events,keys,beat,starts):
    """A mono recording has timing and timbre, but no left/right cues.

    Require a well-supported, repeated cycle of independent pickups
    and a consistent return order. This infers the section by entry
    order only. It does not establish the identity of a singer.
    """
    k=len(keys)
    if k<2 or len(events)<2*k or beat<.10:return None
    t=np.array([e['t'] for e in events])
    core=t.copy()
    if len(core)>2*k and np.diff(core)[-1]>6*beat:core=core[:-1]
    periods=(core[k:]-core[:-k])/beat
    window=np.median(periods)
    if not 1.4*k<=window<=5.5*k:return None
    if np.mean(np.abs(periods-window)<.19*window)<.70:return None
    strength=np.median([e['pickup']*e['tone'] for e in events])
    if strength<.51 or np.median([e['rise'] for e in events])<9.:return None
    # The initial pitch has to have been held for a perceptible
    # span before that voice can depart and re-enter.
    for j,key in enumerate(keys):
        if events[j]['start']-starts[key]<.42*beat:return None
    if np.min(np.diff(core))<.50*beat:return None
    return [j%k for j in range(len(events))]

def tail_candidates(rec,notes,entry):
    tail=entry.get('tail')
    if not tail or not entry.get('detected'): return
    q=tail['pitch']
    keys=sorted(tail['starts'],key=tail['starts'].get)
    beat=entry['pulse_seconds']
    delay=beat*entry['following_offset_beats']
    start=entry['phrase_start']
    limit=tail['end']
    origin=min(tail['starts'].values())
    # Infer the starting gesture from the previous measured entrances.
    witnesses=[]
    for part,lag in zip(keys,(0.,delay,beat*entry['best_delay_beats'])):
        line=[n for n in segment(notes,part) if n['start']>=start+lag-beat*.55]
        if len(line)<2 or line[1]['midi']!=q: continue
        witnesses.append(line[0]['midi'])
    if len(witnesses)<2: return
    p,count=Counter(witnesses).most_common(1)[0]
    if count<2 or p==q: return
    seats=learn_seating(rec,start,origin-2*delay,delay,len(keys))
    no_seats=seats is None or np.ptp(seats)<3.
    events=[]
    trials=[]
    for peak in rec.peaks:
        if not max(tail['starts'].values())-beat*.7<peak['t']<limit-beat: continue
        if peak['level']<rec.threshold or peak['rise']<7.0:continue
        e=pair_features(rec,p,q,peak,beat)
        trials.append(e)
        if e['relative_db'] < -21 or e['pickup']<.39 or e['tone']<.45: continue
        if e['vowel_db']<.25 and e['onset_db']<2.5: continue
        a,b=approach(rec,e,p,q,beat)
        if events and a<events[-1]['end']+.14:continue
        events.append(dict(e,start=a,end=b))
    if len(events)<2*len(keys):return
    if no_seats:
        ids=recurring_order(events,keys,beat,tail['starts'])
        if ids is None:return
        seats=[]
    else:ids=line_order(events,seats,beat)
    for k,e in zip(ids,events):
        e['part']=keys[k]
    return dict(incoming=p,target=q,starts=dict(tail['starts']),end=limit,events=events,
                beat=beat,seats=[quant(s) for s in seats],trials=trials,
                assignment='pulse recurrence' if no_seats else 'spatial order')

def overlap(n,l,r):
    return max(0.,min(n['end'],r)-max(n['start'],l))

def prolong_pickups(rec,notes,solution):
    # If an existing strand already carries the correct pickup before our
    # prediction, keep the additional duration when the rise and pitch agree.
    events=solution['events']
    p=solution['incoming']
    beat=solution['beat']
    for i,e in enumerate(events):
        early=[u for u in segment(notes,'T') if u['midi']==p and
               e['start']-1.4*beat<u['start']<=e['start'] and abs(u['end']-e['end'])<.40
               and (not i or u['start']>=events[i-1]['end']+.16)]
        for u in early:
            k=fr(u['start'])
            m=p-START
            if rec.strength(p,sec(k+2),sec(k+8))<.53:continue
            rise=rec.level[k+4,m,0]-rec.level[k-3,m,0]
            if rise>5. and rec.onset[k-2:k+3,m].max()>.22:
                e['start']=u['start']
        # The last distinct lower strand may itself converge. Count this
        # only for an isolated pair that survives into a single-pitch tail.
        if i and i+1==len(events) and e['t']-events[i-1]['t']>6*beat:
            carries=any(u['midi']==p and u['part']=='T' and
                         overlap(u,e['start'],e['end'])>.65*(e['end']-e['start']) for u in notes)
            plain=not any(u['part'] in LOWER and u['start']>e['end']+.5 for u in notes)
            if carries and plain and e['pickup']>.8 and e['vowel_db']>2.5:
                e['spatial_alternative']=e['part']
                e['part']='T'
                e['assignment']='Possible convergence of the last low strand. Another upper entry is plausible.'

def follow_release(rec,notes,solution):
    """A new singer joining a sustained pitch can be dated too early.

    If the previous pitch was just rearticulated, seek its own decline.
    Only extend while it is still independently clear above the chord.
    """
    starts=solution['starts']
    q=solution['target']
    period=solution['beat']
    for part,t in starts.items():
        if not any(other<t-.2 for other in starts.values()):continue
        line=segment(notes,part)
        for i,n in enumerate(line[1:-1],1):
            if abs(n['end']-t)>.01 or n['end']-n['start']>.76*period:continue
            p=n['midi']
            if p==q or line[i-1]['midi']!=p or line[i+1]['midi']!=q:continue
            if abs(line[i+1]['start']-t)>.01:continue
            j=p-START
            k=fr(t)
            if rec.raw[k:k+5,j].mean()<.6:continue
            end=k+fr(.72*period)
            level=rec.level[k:end,j,0]
            quiet=(level<np.median(level[:4])-4.)|(rec.raw[k:end,j]<.3)
            if not quiet.any():continue
            stop=sec(k+int(np.argmax(quiet)))
            if stop<t+.12 or stop>line[i+1]['end']-.25:continue
            starts[part]=stop
            notes=[v for v in notes if v is not n and v is not line[i+1]]
            notes.extend([dict(n,end=stop),dict(line[i+1],start=stop)])
            solution.setdefault('adjusted_releases',[]).append(dict(part=part,
                   midi=p,old=t,end=stop,tail_salience=quant(rec.raw[k:k+5,j].mean())))
            break
    return notes

def tail_update(rec,notes,solution):
    if not solution:return notes
    prolong_pickups(rec,notes,solution)
    p,q=solution['incoming'],solution['target']
    events=solution['events']
    limit=solution['end']
    # Do not impose a repeating canon on one or two isolated changes.
    starts=solution['starts']
    if not all(sum(e['part']==part for e in events)>=2 for part in starts):return notes
    lines=[]
    pending=set()
    for part,start in starts.items():
        route=[e for e in events if e['part']==part]
        rows=[n for n in segment(notes,part) if overlap(n,start,limit)>.01]
        if any(n['midi']!=q or n['start']<start-.01 or n['end']>limit+.01 for n in rows):
            return notes
        pending.update(map(id,rows))
        previous=next((n for n in segment(notes,part) if n['midi']==p and abs(n['end']-start)<.03),None)
        source=next((e for e in events if abs(e['end']-start)<.4),None)
        if previous and source and source['part']!=part:
            # An entrance of a neighboring singer can be mistaken for the
            # release of a held pitch. Test its direct energy after the cut.
            last=min(route[0]['start'],limit)
            k=p-START
            a,b=fr(start),fr(last)
            held=rec.level[a:b,k,0]-rec.local[a:b]
            below=np.flatnonzero(smooth(held,1.5)<-16)
            stop=sec(a+below[0]) if len(below) else last
            if stop>start+.45:
                pending.add(id(previous))
                lines.append(event(part,p,previous['start'],stop))
                solution['overlap']=dict(part=part,midi=p,initial_end=start,recovered_end=stop)
            else:
                lines.append(event(part,q,start,route[0]['start']))
        elif start<route[0]['start']-.18:
            lines.append(event(part,q,start,route[0]['start']))
        for a,e in enumerate(route):
            end=route[a+1]['start'] if a+1<len(route) else limit
            lines+=[event(part,p,e['start'],e['end']),event(part,q,e['end'],end)]
    for e in events:
        if e['part']=='T':
            lines.append(event('T',p,e['start'],e['end']))
            lines.append(event('T',q,e['end'],limit))
    # Transfer an apparent low attack to the matched part. Avoid counting
    # the delayed room tail as a second entrance in the lower section.
    for n in segment(notes,'T'):
        if n['midi']!=p: continue
        explained=sum(overlap(n,u['start'],u['end']) for u in lines if u['midi']==p)
        if explained>.68*(n['end']-n['start']):
            pending.add(id(n))
            continue
        if not any(abs(n['start']-e['end'])<.18 for e in events):continue
        r=interval(n['start'],n['end'])
        if n['end']-n['start']<1.2 and rec.direct[r,p-START].mean()<.20:
            pending.add(id(n))
    return [n for n in notes if id(n) not in pending]+lines


def imitated_consonants(rec,notes,entry,report):
    """Find repeated syllables that the other parts mask at the same pitch.

    A consonant on a beat in one line is inconclusive. Look for a whole
    cycle at the expected delay, with the expected stereo direction and
    an interior window of the same pitch on both sides in *each* part.
    """
    tail=entry.get('tail')
    if not tail or not entry.get('detected'):return notes
    beat=entry['pulse_seconds']
    delay=beat*entry['following_offset_beats']
    keys=sorted(tail['starts'],key=tail['starts'].get)
    start=entry['phrase_start']
    stop=min(tail['starts'].values())
    seats=learn_seating(rec,start,stop-2*delay,delay,len(keys))
    if seats is None or np.ptp(seats)<3. or delay<beat:return notes
    peaks=[p for p in rec.peaks if start<p['t']<max(tail['starts'].values())
           and p['level']>rec.threshold and p['rise']>10.]
    used=set()
    for peak in peaks:
        if peak['t']>=stop or peak['t'] in used:continue
        group=[]
        for i,key in enumerate(keys):
            want=group[-1]['t']+delay if group else peak['t']
            candidate=min(peaks,key=lambda p:abs(p['t']-want))
            if abs(candidate['t']-want)>.27*delay:break
            group.append(candidate)
        if len(group)!=len(keys):continue
        balance=np.array([p['pan'] for p in group])
        # One entrance can coincide with a noise from another part.
        # Require the other positions to agree even in this case.
        errors=np.sort(abs(balance-seats))
        if np.ptp(balance)<2.5 or balance[0]<=balance[-1]+2.:continue
        if errors[:-1].mean()>2.2 or errors[-1]>7.:continue
        used.update(p['t'] for p in group)
        report['imitated_noise'].extend(p['t'] for p in group)
        splits=[]
        for p,key in zip(group,keys):
            t=p['t']
            note=next((u for u in segment(notes,key) if u['start']+.32<t<u['end']-.37),None)
            if note is None:break
            pitch=note['midi']
            j=pitch-START
            if t-note['start']>1.8*beat:break
            before=rec.strength(pitch,t-.34,t-.08)
            after=rec.strength(pitch,t+.18,min(note['end']+.08,t+.50))
            if min(before,after)<.43:break
            g=np.arange(fr(t+.06),min(fr(t+.30),fr(note['end']-.22))+1)
            if not len(g):break
            c=rec.level[:,j,:4]
            gain=np.median((c[g+3]-c[g-1]).clip(-4,12),axis=1)
            onset=.10*gain+.46*rec.onset[g,j]-.065*(g-fr(t+.14))**2
            point=sec(g[np.argmax(onset)])
            splits.append((note,point,dict(peak=quant(t),part=key,midi=pitch,
                                start=point,before=quant(before),after=quant(after),
                                pan_db=p['pan'],prominence_db=p['rise'])))
        if len(splits)!=len(group):continue
        report['syllables'].append([stats for _,_,stats in splits])
        for note,point,_ in splits:
            notes=[u for u in notes if u is not note]+[dict(note,end=point),dict(note,start=point)]
    return notes

def mark_mixed(rec,notes):
    active=np.zeros((rec.n,len(PARTS)),dtype=float)
    for n in notes:
        active[interval(n['start'],n['end']),PARTS.index(n['part'])]+=1.
    singing=(np.max(active[:,:3],axis=1)>0)&(np.max(active[:,3:],axis=1)>0)
    return (smooth(singing.astype(float),FPS*.45)>.5)&(active.sum(axis=1)>=3)

def damp_repeats(rec,notes,mixed,attacks,report):
    """Keep a repeated lower syllable if a consonant, a rise of its own
    partials, or an attack detected in the stem estimator supports it.
    """
    protected=report['imitated_noise']+[e['t'] for j in report['tails'] for e in j['events']]
    for part in LOWER:
        previous={}
        for note in segment(notes,part):
            k=note['midi']
            t=note['start']
            i=fr(t)
            prv=previous.get(k)
            previous[k]=note
            # At an entrance, the earlier half-open note can end exactly
            # where the choir starts. The two neighbours must both supply
            # mixed-section evidence for this optional merge.
            if i<8 or i+10>len(mixed) or not mixed[i] or prv is None or abs(t-prv['end'])>.015:continue
            if not mixed[interval(prv['start'],prv['end'])].any():continue
            if not mixed[interval(t,note['end'])].any():continue
            if any(u['part']==part and u['midi']==k and abs(u['start']-t)<.18 for u in attacks):
                continue
            if any(abs(t-.08-p['t'])<.24 and p['rise']>8. and p['level']>rec.threshold and
                   not any(abs(p['t']-s)<.06 for s in protected) for p in rec.peaks):
                continue
            j=k-START
            spec=rec.level[:,j,:5]
            trough=spec[i-3:i+4].min(axis=0)
            pre=spec[i-8:i-3].mean(axis=0)
            post=spec[i+4:i+10].mean(axis=0)
            dip=np.median(np.minimum(pre,post)-trough)
            recovery=np.median(post[:3]-trough[:3])
            rise=np.median(post-trough)
            birth=rec.onset[i-4:i+5,j].max()
            if dip>2.3 or recovery>3.3 or rise>3.5 or birth>.25:continue
            if abs(post[0]-pre[0])>4.6 and recovery>1.8:continue
            fused=dict(prv,end=note['end'])
            notes=[u for u in notes if u is not note and u is not prv]+[fused]
            previous[k]=fused
            report['merged'].append(dict(part=part,midi=k,t=t,trough_db=quant(dip),
                recovery_db=quant(recovery),rise_db=quant(rise),attack=quant(birth)))
    return notes

def coalesce(notes,part):
    """Unite adjacent fragments of each candidate pitch in a source."""
    rows=[]
    last={}
    for n in segment(notes,part):
        k=n['midi']
        if k in last and n['start']-last[k]['end']<=.13:
            last[k]['end']=max(last[k]['end'],n['end'])
        else:
            last[k]=dict(n)
            rows.append(last[k])
    return rows

def split_pedal(rec,notes,mixed,attacks,report):
    """Keep an independently sounding line over moving inner voices.

    Require the same pitch to bracket the gap, robust direct energy across
    the gap, support in the polyphonic pass, no competing second soprano,
    and appreciably less energy at potential lower harmonic parents.
    """
    upper=coalesce(attacks,'A')
    alto=coalesce(notes,'A')
    for i,u in enumerate(alto):
        p=u['midi']
        if i<1 or p-START<24:continue
        v=next((v for v in alto[i+1:i+5] if v['midi']==p),None)
        if not v:continue
        l,r=u['end'],v['start']
        if r-l<rec.period or r-l>5*rec.period:continue
        if v['end']-u['start']<5*rec.period:continue
        if not mixed[interval(l,r)].all():continue
        if any(overlap(s,l,r)>.1 and s['midi']==p for s in notes):continue
        if not any(s['midi']==p and overlap(s,l,r)>.85*(r-l) for s in upper):continue
        sl=interval(l,r)
        j=p-START
        level=rec.level[sl,j,0]
        relative=np.median(level-rec.local[sl])
        direct=np.median(rec.direct[sl,j])
        parents=[np.median(level-rec.level[sl,j-h,0]) for h in (12,19,24,28,31) if j>=h]
        if relative<-7. or direct<.30 or min(parents)<12.:continue
        lead=alto[i-1]
        if not 0<lead['midi']-p<=3 or abs(lead['end']-u['start'])>.14:continue
        a,b=lead['start'],v['end']
        if any(overlap(s,a,b)>.01 for s in segment(notes,'S2')):continue
        anchor=next((s for s in upper if s['midi']==p and overlap(s,l,r)>.85*(r-l)),u)
        transition=u['start']
        if 0<transition-anchor['start']<rec.period:
            earlier=interval(anchor['start'],transition)
            if np.median(rec.direct[earlier,j])>.3 and np.median(
                    rec.level[earlier,j,0]-rec.local[earlier])>-6.:
                transition=anchor['start']
        carried=[event('S2',lead['midi'],a,transition),event('S2',p,transition,b)]
        # Look backwards for an earlier step into the same line. Include
        # it only if its partials pan apart from a simultaneous lower line.
        incoming=[s for s in upper if 0< s['midi']-lead['midi']<=3 and
                  -.15<a-s['end']<rec.period and s['end']-s['start']>rec.period]
        for s in incoming:
            x,y,k=s['start'],s['end'],s['midi']
            if any(overlap(row,x,a)>.01 for row in segment(notes,'S2')):continue
            if any(row['midi']==k and overlap(row,x,a)>.1 for row in notes):continue
            if rec.strength(k,x,y)<.59:continue
            g=interval(x,y)
            diff=rec.level[g,k-START,0]-rec.level[g,k-START-12,0]
            if np.median(diff)<5.0:continue
            counter=next((q for q in upper if q['start']>x and q['midi']<p and
                     0<p-q['midi']<=3 and overlap(q,x,a)>.60),None)
            if not counter:continue
            pitch=counter['midi']
            xl,xr=counter['start'],counter['end']
            sep=rec.pan_at(k,x,y,[0,1,2])-rec.pan_at(pitch,xl,xr,[0,1,2])
            if sep<3.:continue
            if any(overlap(row,xl,xr)>.01 and row!=lead for row in segment(notes,'A')):continue
            h=interval(xl,xr)
            parent=np.max([np.median(rec.level[h,pitch-START-m,0]) for m in (12,19,24)])
            if np.median(rec.level[h,pitch-START,0])-parent<11.:continue
            if rec.strength(pitch,xl,xr)<.48:continue
            # If a consonant immediately before the decoded attack already
            # changes the sound of this line, use this earlier entrance.
            for pk in rec.peaks:
                t=pk['t']
                if not x-2*rec.period<t<x-.35*rec.period or pk['rise']<10.:continue
                if abs(pk['pan']-rec.pan_at(k,x,y,[0,1,2]))>1.8:continue
                ix=interval(t+.17,x)
                if np.median(rec.level[ix,k-START,0]-rec.local[ix])<-10:continue
                if any(overlap(row,t+.12,x)>.01 for row in segment(notes,'S2')):continue
                x=quant(t+.14)
            carried.insert(0,event('S2',k,x,a))
            carried.append(event('A',pitch,xl,xr))
            break
        notes=[n for n in notes if not (n['part']=='A' and n['midi'] in (p,lead['midi'])
                and n['start']>=a and n['end']<=b)]
        notes+=carried
        report['held'].append(dict(midi=p,gap=[l,r],relative_db=quant(relative),
                      direct=quant(direct),over_parent_db=quant(min(parents)),lines=carried))
    return notes

def adjacent_motion(rec,notes,mixed,report):
    """Detect a brief semitone step when one note masks its neighbor.

    A broad peak or vibrato is common. Require the other pitch to win
    over the tracked one in three partials with a simultaneous attack
    elsewhere, and a return within the duration of the original note.
    """
    for note in segment(notes,'T'):
        a,b=note['start'],note['end']
        if b-a<2.6*rec.period or not mixed[interval(a,b)].all():continue
        p=note['midi']
        i=p-START
        accepted=False
        for j in (i-1,i+1):
            if accepted:break
            valid=(rec.raw[:,j]>.72)&(rec.ev[:,j]>.65)&(rec.scale[:,j]>.6)
            for u,v in segments(ndi.binary_closing(valid[interval(a,b)],np.ones(4))):
                if v-u<9:continue
                u+=fr(a)
                v+=fr(a)
                if u-fr(a)<10 or fr(b)-v<8:continue
                if any(n['midi']==j+START and overlap(n,sec(u)-.2,sec(v)+.2)>.05 for n in notes):
                    continue
                relative=(rec.level[u:v,j,:3]-rec.level[u:v,i,:3]).mean(axis=0)
                if relative.min()<1. or np.median(relative)<3.5:continue
                if rec.onset[u-7:u+3,j].max()<.4:continue
                if rec.raw[u:v,j].mean()<.84 or abs(rec.tune[u:v,j].mean())>.32:continue
                attacks=[m['start'] for m in notes if m['midi']!=p and sec(u)-.33<m['start']<sec(u)+.06]
                if not attacks:continue
                l=max(attacks)
                if rec.raw[v:v+9,i].mean()<.5:continue
                r=sec(v)
                notes=[n for n in notes if n is not note]+[dict(note,end=l),
                        event('T',j+START,l,r),dict(note,start=r)]
                report['motion'].append(dict(start=l,end=r,part='T',midi=int(j+START),previous=p,
                    relative_partial_db=[quant(x) for x in relative]))
                accepted=True
                break
    return notes

def lower_matrix(rec,notes,part):
    mat=np.zeros_like(rec.raw,dtype=bool)
    for row in segment(notes,part):
        mat[interval(row['start'],row['end']),row['midi']-START]=True
    return mat

def low_pedals(rec,notes,mixed,report):
    """Seek a weak lowest fundamental under louder chords. This test is
    relative to adjacent bass bins and the local low-frequency noise floor.
    Exact note boundaries are clipped to preserve at most two bass lines.
    """
    mat=lower_matrix(rec,notes,'B')
    levels=rec.level[:,:,0]
    low=np.flatnonzero(mat[mixed].sum(0)>.02*mixed.sum())
    if not len(low):return notes
    floor=low.min()
    for j in low[:2]:
        p=int(j+START)
        usable=mixed&(mat.sum(1)<2)&~mat[:,j-1:j+2].any(1)
        margin=levels[:,j]-np.median(levels[:,:max(3,floor-4)],axis=1)
        neighbor=levels[:,j]-ndi.maximum_filter1d(levels,7,axis=1)[:,j]
        score=smooth(rec.raw[:,j],3.)
        detect=(score>.4)&(smooth(margin,3)>7)&(smooth(neighbor,3)>-2.)
        detect=ndi.binary_closing(detect|mat[:,j],np.ones(fr(rec.period)+2))
        for a,b in segments(detect&usable):
            if b-a<fr(rec.period):continue
            r=slice(a,b)
            confidence=np.mean(rec.raw[r,j])
            isolation=np.median(margin[r])
            if confidence<.48 or isolation<9.:continue
            l,h=sec(a),sec(b)
            occupied=segment(notes,'B')
            before=max((n['end'] for n in occupied if n['end']<=l+.03),default=0.)
            after=min((n['start'] for n in occupied if n['start']>=h-.03),default=sec(rec.n))
            if abs(l-before)<.12:l=before
            if abs(h-after)<.12:h=after
            previous=next((n for n in occupied if n['midi']==p and abs(l-n['end'])<.16),None)
            following=next((n for n in occupied if n['midi']==p and abs(h-n['start'])<.16),None)
            if previous and following:continue
            if not(previous or following) and h-l<1.8*rec.period:continue
            if previous:l=previous['start']
            if following:h=following['end']
            proposed=event('B',p,l,h)
            other=[n for n in occupied if n is not previous and n is not following]
            if any(sum(n['start']<=t<n['end'] for n in other)>=2
                   for t in [l]+[o['start'] for o in other if l<o['start']<h]):continue
            notes=[n for n in notes if n is not previous and n is not following]+[proposed]
            report['bass'].append(dict(proposed,salience=quant(confidence),above_noise_db=quant(isolation),
                previous=previous,following=following))
    return notes

def repeat_chords(rec,notes,solution,report):
    """Test for a previously heard chord masked in its final repetition.

    When a lower octave and its fifth form a bass pair in several complete
    chords, check for that same fifth at a quieter entrance. If the earlier
    tenor had the octave, allow the same voicing at this repetition.
    """
    chord_start=min(solution['starts'].values())
    chord_end=solution['end']
    bass=lower_matrix(rec,notes,'B')
    tenor=lower_matrix(rec,notes,'T')
    rows=[n for n in segment(notes,'B') if chord_start<n['start']<chord_end]
    for n in rows:
        k=n['midi']-START
        if k<12:continue
        low=k-12
        support=next((u for u in rows if u['midi']==n['midi']-12 and
                      abs(n['start']-u['start'])<.15),None)
        if not support:continue
        a,b=fr(n['start']),fr(support['end'])
        old=interval(chord_start,n['start'])
        if not np.any(tenor[old,k]&bass[old,low]):continue
        if (tenor[interval(n['start'],n['end'])].sum(1)>1).any():continue
        if tenor[interval(n['start'],n['end']),k].any():continue
        for j in range(low+3,k-2):
            # Require the same full voicing elsewhere, including both tenor
            # pitches, and a sufficiently sustained local peak here.
            data=bass[old,low]&bass[old,j]&tenor[old,k]
            if data.sum()<fr(rec.period):continue
            common=np.where(tenor[old][data].mean(axis=0)>.4)[0]
            if not any(h>k and tenor[a:b,h].mean()>.44 for h in common):continue
            if abs(rec.tune[a:b,j].mean())>.45:continue
            smooth_score=smooth(rec.raw[:,j],2)
            hits=segments(smooth_score[a:b]>.48)
            if not len(hits):continue
            left,right=max(hits,key=lambda x:x[1]-x[0])
            left+=a
            right+=a
            if right-left<fr(.75*rec.period):continue
            r=slice(left,right)
            if rec.raw[r,j].mean()<.72:continue
            if abs(rec.tune[r,j].mean())>.24:continue
            l,h=sec(left),sec(right)
            simultaneous=[u for u in segment(notes,'T') if u['midi']>n['midi'] and abs(u['end']-h)<.15]
            if simultaneous:h=simultaneous[0]['end']
            recovered=event('B',j+START,l,h)
            shifted=dict(n,part='T')
            # Sometimes the final pickup and the low strand are segments
            # of one line. Locate where their fundamentals cross. The high
            # pitch can ring into the lower pitch's harmonic bands.
            for e in solution['events']:
                if e['part']!='T' or not 0<n['end']-e['start']<1.25*solution['beat']:continue
                next_note=next((x for x in segment(notes,'T') if x['start']==e['start']
                           and x['midi']==solution['incoming']),None)
                if not next_note:continue
                m=next_note['midi']-START
                aa,bb=fr(e['start']),fr(n['end'])
                old=rec.level[aa-4:bb,k,0]
                new=rec.level[aa-4:bb,m,0]
                if old[:4].mean()-old[-4:].mean()<8.:continue
                if new[-4:].mean()-new[:4].mean()<12.:continue
                crossing=np.flatnonzero(new[4:]>old[4:])
                if not len(crossing):continue
                point=sec(aa+crossing[0])
                e['before_crossing']=e['start']
                e['start']=point
                shifted['end']=point
                notes=[v for v in notes if v is not next_note]+[dict(next_note,start=point)]
            notes=[v for v in notes if v is not n]+[shifted,recovered]
            report['chord_reprise'].append(dict(recovered=recovered,transferred=shifted,
               pitch_salience=quant(rec.raw[r,j].mean()),model_seconds=sec(data.sum())))
            break
    return notes

def remove_echoes(rec,notes,entry,report):
    """An imitated alto pitch can resurface as a phantom tenor divisi.

    Suppress only isolated extra strands where another tenor line is
    continuous, the alto approaches and leaves the pitch melodically,
    and the residual after its release decays without a new attack.
    """
    tail=entry.get('tail')
    if not tail or not entry.get('detected'):return notes
    first,last=entry['phrase_start'],max(tail['starts'].values())
    alto=coalesce(notes,'A')
    for n in segment(notes,'T'):
        l,r,m=n['start'],n['end'],n['midi']
        if not first<l<r<last:continue
        support=[u for u in segment(notes,'T') if u['midi']!=m and overlap(u,l,r)>.01]
        if sum(overlap(u,l,r) for u in support)<.94*(r-l):continue
        if any(u['midi']>m-3 for u in support):continue
        for k,a in enumerate(alto[1:-1],1):
            if a['midi']!=m or not a['start']<=l<=a['end'] or r<=a['end']:continue
            if l-a['start']>.72 or r-a['end']>.62:continue
            if abs(alto[k-1]['end']-a['start'])>.18 or abs(a['end']-alto[k+1]['start'])>.18:continue
            j=m-START
            gate=fr(a['end'])
            end=fr(r)
            signal=rec.level[interval(a['start'],a['end']),j,0]
            residual=rec.level[max(gate,end-4):end+1,j,0]
            fall=np.median(signal)-np.median(residual)
            if fall<5. or np.mean(rec.direct[gate:end,j])>.22:continue
            if rec.onset[fr(l)+2:end,j].max(initial=0)>.23 and not any(
                 x['part']=='A' and x['midi']==m and l<x['start']<r for x in notes):continue
            pan=rec.pan_at(m,a['start'],a['end'],[0,1,2])
            if pan>-.8:continue
            notes=[v for v in notes if v is not n]
            report['echoes'].append(dict(removed=n,source=a,level_drop_db=quant(fall),pan_db=quant(pan)))
            break
    return notes

def note_key(n):
    return n['start'],PARTS.index(n['part']),-n['midi'],n['end']

def validate(before,notes,rec,mixed,report):
    assert len(notes)==len({note_key(n) for n in notes})
    for n in notes:
        assert set(n)=={'part','midi','start','end'}
        assert n['part'] in PARTS and 0<=n['start']<n['end']<=sec(rec.n)+.05
        assert 0<=n['midi']<=127
    for part in PARTS:
        line=segment(notes,part)
        for n in line:
            simultaneous=[v for v in line if v['start']<=n['start']<v['end']]
            assert len(simultaneous)<=(2 if part in LOWER else 1),(n,simultaneous)
            assert len(set(v['midi'] for v in simultaneous))==len(simultaneous)
    old={note_key(n):n for n in before}
    new={note_key(n):n for n in notes}
    report['removed']=[old[k] for k in sorted(old.keys()-new.keys())]
    report['added']=[new[k] for k in sorted(new.keys()-old.keys())]
    affected=mixed.copy()
    for t in report['tails']:
        affected[interval(min(t['starts'].values()),t['end'])]=True
    for n in report['removed']+report['added']:
        assert affected[interval(n['start'],n['end'])].any(),n
    report['counts']={p:dict(before=len(segment(before,p)),after=len(segment(notes,p))) for p in PARTS}
    report['unchanged']=len(old.keys()&new.keys())

def solve(rec,notes,entries,attacks):
    report=dict(imitated_noise=[],tails=[],merged=[],syllables=[],held=[],motion=[],
                bass=[],chord_reprise=[],echoes=[])
    report['method']=(
        'Stereo consonants and vowel partials refine shared entrances. '
        'The polyphonic estimate supplies possible inner pitches for '
        'testing against the recording. Times are seconds and pitch is MIDI.')
    report['uncertainty']=(
        'Derived from the stereo recording. Positions, salience and partial '
        'differences are acoustic measurements. The scores are uncalibrated. '
        'The number of groups at unison is uncertain. In particular the last '
        'entrance may be a lower group converging or a returning upper group. '
        'The shared final release is audible, but individual releases can differ.')
    before=list(notes)
    mixed=mark_mixed(rec,notes)
    for entry in entries:
        notes=imitated_consonants(rec,notes,entry,report)
        tail=tail_candidates(rec,notes,entry)
        if tail:
            adjusted=follow_release(rec,notes,tail)
            updated=tail_update(rec,adjusted,tail)
            if updated is not adjusted:
                report['tails'].append(tail)
                notes=updated
    notes=damp_repeats(rec,notes,mixed,attacks,report)
    notes=split_pedal(rec,notes,mixed,attacks,report)
    notes=adjacent_motion(rec,notes,mixed,report)
    notes=low_pedals(rec,notes,mixed,report)
    for tail in report['tails']:
        notes=repeat_chords(rec,notes,tail,report)
    for entry in entries:
        notes=remove_echoes(rec,notes,entry,report)
    notes.sort(key=note_key)
    validate(before,notes,rec,mixed,report)
    return notes,report

def main():
    rec=Recording()
    notes,report=solve(rec,initial(),read('imitator_l_trace')['entries'],read('attacks_k'))
    for name,data in [('chorus_r',notes),('chorus_r_trace',report)]:
        contents=json.dumps(data,indent=1,allow_nan=False)+'\n'
        (ROOT/(name+'.json')).write_text(contents,encoding='utf-8')
    print('Events by section',report['counts'])
    print('Unchanged',report['unchanged'],'removed',len(report['removed']),'added',len(report['added']))

if __name__=='__main__':
    main()
