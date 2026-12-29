"""Conservative rearticulation and handoff checks in audio-detected imitation.

The earlier audio-only melody and delay estimates delimit the search. Individual
parts can transpose, skip a note, or sing different pitches. The timing of a
repeated syllable is proposed by homologous pitch runs, then tested against the
recording. Nothing outside the imitative runs is rewritten.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.signal import resample_poly

UPPER = ('S', 'S2', 'A')
BASE = 32  # pitch axis of evidence.npz
DT = .02  # local spectrum
def q(x): return round(float(x), 3)
def db(x): return 10 * np.log10(np.maximum(1e-15, x))
def read(folder, name):
    return json.loads((Path(folder)/(name+'.json')).read_text(encoding='utf-8-sig'))
def between(table, part, a, b):
    return sorted((n for n in table if n['part']==part and a <= n['start'] < b),
                  key=lambda n:(n['start'],n['end']))
def y0(run): return run[0]['start']
def y1(run): return run[-1]['end']
def pitch(run): return run[0]['midi']
def group_runs(seq, beat):
    """Merge consecutive rearticulations analytically, preserving their rows."""
    runs = []
    for n in seq:
        if (runs and pitch(runs[-1])==n['midi'] and
                -.20*beat <= n['start']-y1(runs[-1]) <= .91*beat):
            runs[-1].append(n)
        else:
            runs.append([n])
    return runs

class Audio:
    def __init__(self, folder, a, b, pitches, beat, width=.176):
        self.beat=beat
        with np.load(folder/'evidence.npz') as f:
            self.ev, self.raw, tune = f['evidence'], f['raw'], f['shift']
        with np.load(folder/'articulation.npz') as f:
            self.hiss = f['hiss'].mean(1)
            self.bal = f['pan']
        self.grid=np.load(folder/'pulse.npy')
        sr,wav=wavfile.read(folder/'choir.wav',mmap=True)
        if wav.ndim!=2 or wav.shape[1]!=2:
            raise ValueError("stereo needed for spatial validation")
        rate=10000
        self.begin=max(0.,a-2*beat)
        x=resample_poly(wav[round(self.begin*sr):round((b+2*beat)*sr)].astype('f'),rate,sr,axis=0)
        x/=max(1.,np.max(abs(x)))
        size=2*round(width*rate/2)
        win=np.hanning(size).astype('f')/size
        frames=np.lib.stride_tricks.sliding_window_view(
            np.pad(x,((size//2,size//2),(0,0))),size,axis=0)[::round(DT*rate)]
        self.times=self.begin+np.arange(len(frames))*DT
        pp=sorted(set(pitches))
        self.col={v:i for i,v in enumerate(pp)}
        self.power=np.zeros((len(frames),len(pp),5,2),'f')
        f0=440*2**((np.asarray(pp)-69)/12)
        partial=f0[:,None,None]*np.arange(1,6)[None,:,None]*2**(np.linspace(-.39,.39,11)/12)
        shift=np.interp(self.times,np.arange(len(tune))*.04,tune)
        N=4096
        for k in range(0,len(frames),96):
            block=frames[k:k+96]
            spec=abs(rfft(block*win,N,axis=-1))**2
            hz=2**(shift[k:k+len(block),None,None,None]/12)*partial
            bins=np.round(hz*N/rate).astype(np.int32)
            bins[bins>=spec.shape[-1]]=0
            spec[:,:,0]=0
            self.power[k:k+len(block)]=spec[np.arange(len(block))[:,None,None,None],:,bins].mean(-2)

    def extrapolate(self,t,beats):
        k=np.arange(len(self.grid))
        return float(np.interp(np.interp(t,self.grid,k)+beats,k,self.grid))
    def samples(self,m,a,b):
        lo,hi=np.searchsorted(self.times,[a,b])
        lo=min(lo,len(self.times)-1)
        return self.power[lo:max(lo+1,hi),self.col[m]]
    def avg(self,m,a,b): return self.samples(m,a,b).mean(0)
    def support(self,m,a,b):
        i=max(0,round(a/.04)); j=max(i+1,round(b/.04)); k=m-BASE
        if i>=len(self.ev) or not 0<=k<self.ev.shape[1]: return 0.
        return float((.62*self.ev[i:j,k]+.38*self.raw[i:j,k]).mean())
    def pan(self,m,a,b):
        z=self.avg(m,a,b)
        return db(z[:,0])-db(z[:,1])
    def noise(self,lo,hi):
        i=max(0,round(lo*100)); j=min(len(self.hiss),round(hi*100)+1)
        if i>=j:return (lo,0.,0.)
        k=int(i+np.argmax(self.hiss[i:j]))
        return k*.01,float(self.hiss[k]),float(self.bal[k])
    def boundary(self,m,t,seat):
        """Estimate a dip followed by recovery, and changes of vowel spectrum.

        Use a seat-weighted channel pair. A clear independent spatial change
        can support a second vowel even if another line obscures the dip.
        """
        u=self.beat
        frac=.5+.46*np.tanh(seat/3.)
        weights=np.array([frac,1.-frac])
        def band(a,b): return db(self.avg(m,t+a*u,t+b*u)@weights)
        left=band(-.50,-.24)
        center=band(-.13,.035)
        right=band(.18,.51)
        delta=right-left
        dip=np.minimum(left,right)-center
        # A single partial may fluctuate with beating. Keep its contribution
        # separate from the broader shape transition.
        color=np.std(delta[:4])
        return dict(dip_db=q(dip[:3].max()),recovery_db=q((right-center)[:4].max()),
                    change_db=q(color),shape_db=[q(x) for x in delta],
                    pan_db=[q(x) for x in self.pan(m,t+.15*u,t+.46*u)[:3]])

def section(table, entry, chain, template):
    """Find the three strands and stop just before their terminal notes."""
    beat=entry['pulse_seconds']
    begin=entry['phrase_start']
    tail=entry['tail']
    stop=tail['starts'].copy()
    matched=[x for x in chain.get('tails',[]) if abs(x.get('end',-2)-tail['end'])<beat]
    if matched: stop.update(matched[0].get('starts',{}))
    offsets=[0,entry['following_offset_beats'],entry['best_delay_beats']]
    if not (0<offsets[1]<offsets[2]):return None
    runs={}
    gates={}
    for part,d in zip(UPPER,offsets):
        if part not in stop:return None
        a=begin+d*beat
        limit=stop[part]
        if part=='A' and entry.get('line') and entry['line'][-1]:
            # A transposed line can already have arrived at its own cadence.
            limit=min(limit,entry['line'][-1]['start'])
        seq=between(table,part,max(begin,a-.58*beat),limit+.75*beat)
        if not seq:return None
        end=min(seq,key=lambda n:abs(n['start']-limit))['start']
        if abs(end-limit)>.70*beat: return None
        groups=group_runs([n for n in seq if n['start']<end and n['end']<=end+.001],beat)
        if len(groups)<.65*len(template):return None
        if abs(y0(groups[0])-a)>.85*beat: return None
        runs[part]=groups
        gates[part]=(y0(groups[0]),end)
    return runs,gates,dict(zip(UPPER,offsets))

def match(lead,seq,lag,beat):
    """Ordered onset matching with gap states. Absolute pitch is secondary."""
    a,b=len(lead),len(seq)
    x=np.array([y0(g) for g in lead])
    y=np.array([y0(g) for g in seq])
    delta=(y[None,:]-x[:,None]-lag)/beat
    cost=(delta/.54)**2+.24*(np.array([pitch(g) for g in lead])[:,None]!=
                                 np.array([pitch(g) for g in seq])[None,:])
    gap=1.48
    value=np.empty((a+1,b+1));back=np.empty((a+1,b+1),'i')
    value[:,0]=gap*np.arange(a+1);value[0]=gap*np.arange(b+1)
    for i in range(1,a+1):
        for j in range(1,b+1):
            opts=(value[i-1,j-1]+cost[i-1,j-1],value[i-1,j]+gap,value[i,j-1]+gap)
            back[i,j]=np.argmin(opts)
            value[i,j]=min(opts)
    i,j=a,b;out={}
    while i and j:
        step=back[i,j]
        if not step:out[i-1]=seq[j-1]
        if step!=2:i-=1
        if step!=1:j-=1
    return out

def witnesses(table,lead,beat):
    """Locate other whole performances by interval and duration similarity.

    Shared ensemble unisons are a single performance, even if duplicated in
    the incoming part labels. Their pitches serve only to identify the run.
    """
    count=len(lead)
    src=np.array([pitch(g) for g in lead])
    dur=np.diff([y0(g) for g in lead])
    found=[]
    for part in UPPER+('T','B'):
        before=group_runs(between(table,part,0,y0(lead[0])),beat)
        for i in range(len(before)-count+1):
            segment=before[i:i+count]
            if any(y1(g)>y0(lead[0])+beat for g in segment): continue
            diff=np.array([pitch(g) for g in segment])-src
            trans,hits=Counter(diff.tolist()).most_common(1)[0]
            if hits<.85*count: continue
            spans=np.diff([y0(g) for g in segment])
            if np.any(spans<=0): continue
            err=np.mean(np.minimum(1.,np.abs(np.log(spans/dur))))
            if err>.34: continue
            if any(abs(y0(segment[0])-y0(v[0]))<beat for v in found):continue
            found.append(segment)
    return found

def learn_seats(audio,chain,gates):
    """Use already detected delayed consonants to learn left/right direction."""
    valid=[t for t in chain.get('imitated_noise',[]) if gates['S'][0]<=t<gates['A'][1]]
    delay=gates['S2'][0]-gates['S'][0]
    groups=[]
    while valid:
        start=valid.pop(0)
        group=[start]
        for j in range(1,len(UPPER)):
            if not valid:break
            t=min(valid,key=lambda v:abs(v-group[-1]-delay))
            if abs(t-group[-1]-delay)>.52*audio.beat:break
            group.append(t)
        if len(group)!=len(UPPER):continue
        for t in group[1:]:valid.remove(t)
        obs=[audio.noise(t-.08,t+.08) for t in group]
        if min(z[1] for z in obs)>10 and np.ptp([z[2] for z in obs])>3:
            groups.append(obs)
    if len(groups)<2:return {},[]
    seats=np.median([[v[2] for v in g] for g in groups],axis=0)
    if np.ptp(seats)<3:return {},[]
    return dict(zip(UPPER,[q(v) for v in seats])),groups
def at_part(mapping,part,i):
    return mapping.get(part,{}).get(i)
def predict(audio,mapping,offsets,part,i):
    """Local timing from other lines, compensating for changes of tempo."""
    out=[]
    for v in UPPER:
        if v==part:continue
        here=at_part(mapping,v,i)
        if here is None:continue
        dd=offsets[part]-offsets[v]
        a=audio.extrapolate(y0(here),dd)
        near=[y0(mapping[part][j])-y0(mapping[v][j]) for j in mapping[v]
              if 0<abs(j-i)<=4 and j in mapping[part]]
        if near:
            b=y0(here)+np.median(near)
            a=.56*a+.44*b
        out.append(float(a))
    if not out:return None,None
    return float(np.mean(out)),float(np.ptp(out))

def pulse_cues(current,models,beat):
    """Vote on repeated syllables at relative offsets within a pitch run."""
    a,b=y0(current),y1(current)
    model=[r for r in models if .6*(b-a)<y1(r)-y0(r)<1.60*(b-a)]
    if len(model)<3:return [],0
    number,votes=Counter([len(g)-1 for g in model]).most_common(1)[0]
    if votes<.7*len(model):return [],0
    rows=[g for g in model if len(g)==number+1]
    goals=[]
    for k in range(1,number+1):
        fractions=[(g[k]['start']-y0(g))/(y1(g)-y0(g)) for g in rows]
        lead=[g[k]['start']-y0(g) for g in rows]
        tail=[y1(g)-g[k]['start'] for g in rows]
        f=np.median(fractions)
        base=a+f*(b-a)
        pred=a+np.median(lead) if f<.5 else b-np.median(tail)
        if np.std(fractions)*(b-a)>.35*beat:continue
        target=.72*base+.28*pred
        if a+.48*beat<target<b-.48*beat:goals.append(float(target))
    return goals,votes if len(goals)==number else 0

def separation(audio,m,t,beat):
    """Changes of the first three harmonics from before to after t."""
    before=audio.avg(m,t-.38*beat,t-.12*beat)
    after=audio.avg(m,t+.10*beat,t+.35*beat)
    return db(after.sum(1)[:3])-db(before.sum(1)[:3])

def reassign_early(audio,mapping,offsets,seats,report):
    """Handle a false early handoff caused by another part's sustained note."""
    u=audio.beat
    for part in UPPER:
        for i,g in sorted(mapping[part].items()):
            old=at_part(mapping,part,i-1)
            if not old or abs(y1(old)-y0(g))>.01:continue
            t=y0(g);m=pitch(g);prev=pitch(old)
            desired,spread=predict(audio,mapping,offsets,part,i)
            if desired is None or spread>.24*u or not .39*u<desired-t<.85*u:continue
            if g[0]['end']<desired+.52*u:continue
            # The previous note must remain voiced past the current boundary.
            # Reject a steadily decaying room tail.
            end=desired-.04*u
            supported=audio.support(prev,t,end)
            if supported<.73:continue
            decay=db(audio.avg(prev,end-.23*u,end).sum(1))-db(audio.avg(prev,t,t+.19*u).sum(1))
            if np.median(decay[:2])< -4.:continue
            for v in UPPER:
                if v==part:continue
                held=[h for h in mapping[v].values() if pitch(h)==m and
                      y0(h)<t-.12*u and y1(h)>=desired-.18*u]
                if not held:continue
                other=held[0]
                pan=np.median(audio.pan(m,t+.05*u,end)[:3])
                advantage=abs(pan-seats[part])-abs(pan-seats[v])
                if advantage<1.6:continue
                d=separation(audio,prev,desired+.15*u,u)
                if np.median(d)>-3.8:continue
                point=desired
                if abs(y1(other)-desired)<.24*u:point=.6*desired+.4*y1(other)
                point=q(point)
                old[-1]['end']=g[0]['start']=point
                report.append(dict(action='delay handoff',part=part,midi=m,from_time=t,
                    to_time=point,occupant=v,previous_pitch=prev,
                    previous_support=q(supported),pan_db=q(pan),previous_drop_db=q(-np.median(d)),
                    prediction_spread=q(spread)))
                break

def acoustic_cues(audio,mapping,offsets,seats,peaks,report):
    """Check delayed consonants when a later amplitude crest obscures an onset."""
    u=audio.beat
    for obs in peaks:
        first=obs[0][0]
        index=min(mapping['S'],key=lambda j:abs(y0(mapping['S'][j])-first-.22*u))
        rows=[at_part(mapping,v,index) for v in UPPER]
        if any(g is None for g in rows):continue
        delays=np.array([y0(g)-h[0] for g,h in zip(rows,obs)])
        if np.min(delays)<-.04*u or np.max(delays)>.80*u:continue
        for k,part in enumerate(UPPER):
            g=rows[k];old=at_part(mapping,part,index-1)
            if old is None or abs(y1(old)-y0(g))>.01:continue
            peak,strength,pan=obs[k];t=y0(g);m=pitch(g);prev=pitch(old)
            others=np.delete(delays,k)
            if (not (.07*u<=min(others)<=max(others)<.40*u) or
                    strength<13 or abs(pan-seats[part])>2.7):continue
            onset=peak+np.mean(others)
            desired,spread=predict(audio,mapping,offsets,part,index)
            if (desired is None or spread>.29*u or abs(onset-desired)>.25*u or
                    t-onset<.24*u or onset-old[-1]['start']<.49*u):continue
            cut=q(.70*onset+.30*desired)
            movement=separation(audio,m,cut,u)
            decline=separation(audio,prev,cut,u)
            outgoing=np.median(decline)
            direction=audio.pan(m,cut-.06*u,cut+.19*u)[0]
            if (movement[0]<4.5 or max(movement[1:])<2.2 or outgoing>-4. or
                    abs(direction-seats[part])>3.5 or
                    audio.support(m,cut,cut+.77*u)<.36):continue
            old[-1]['end']=g[0]['start']=cut
            report.append(dict(action='align vowel after consonant',part=part,midi=m,
                from_time=t,to_time=cut,noise_peak=q(peak),noise_pan_db=q(pan),
                vowel_pan_db=q(direction),fundamental_rise_db=q(movement[0]),
                previous_drop_db=q(-outgoing),prediction_spread=q(spread)))

def overlap_handoff(audio,runs,part,g,t,seat,report):
    """An extra moving pitch can take the place of a repeated syllable.

    If the two estimates overlap, attribute the entering pitch only after a
    new, spatially independent attack. Never manufacture an extra unison on
    the outgoing pitch, even if the proposed interpretation is ambiguous.
    """
    beat=audio.beat
    rivals=[h for h in runs[part] if pitch(h)!=pitch(g) and
            abs(y0(h)-t)<.60*beat and y1(h)>t+.34*beat]
    if not rivals:return False
    for h in rivals:
        if not (y0(g)<y0(h)<y1(g) and y1(g)-y0(h)>.38*beat):continue
        if t-g[-1]['start']<.50*beat or h[0]['end']-t<.47*beat:continue
        old,new=pitch(g),pitch(h)
        a,b=t+.17*beat,t+.64*beat
        pan_in=np.median(audio.pan(new,a,b)[:3])
        pan_out=np.median(audio.pan(old,a,b)[:3])
        gain=db(audio.avg(new,a,b).sum(1))-db(audio.avg(new,t-.48*beat,t-.20*beat).sum(1))
        vote=audio.support(new,t,b)
        if (abs(seat-pan_in)>2.8 or abs(seat-pan_out)-abs(seat-pan_in)<2.7 or
                abs(seat)<2. or vote<.61 or np.median(gain[:3])<2.4 or max(gain[1:3])<6):
            continue
        point=q(t)
        report.append(dict(action='follow moving pickup',part=part,midi=new,
               from_time=y0(h),to_time=point,previous_pitch=old,previous_end=y1(g),
               new_pan_db=q(pan_in),previous_pan_db=q(pan_out),support=q(vote),
               partial_rises_db=[q(x) for x in gain[:3]]))
        g[-1]['end']=h[0]['start']=point
        break
    return True

def angular(a,b):
    a,b=np.asarray(a),np.asarray(b)
    a=a-a.mean();b=b-b.mean()
    return float(a@b/max(1e-8,np.linalg.norm(a)*np.linalg.norm(b)))

def evaluate_repeat(audio,mapping,part,i,k,g,t,seats,table):
    """Look for a local articulation. Other voices can provide false attacks.

    If a second strand also enters this pitch, demand both a strong change
    of partial balance and a similar change in another delayed rendition.
    """
    u=audio.beat;m=pitch(g);seat=seats[part]
    strength=min(audio.support(m,t-.52*u,t-.07*u),audio.support(m,t+.07*u,t+.54*u))
    if strength<.49:return None
    models=[]
    for v in UPPER:
        h=at_part(mapping,v,i)
        if part==v or not h or len(h)<=k+1:continue
        models.append(audio.boundary(pitch(h),h[k+1]['start'],seats[v])['shape_db'])
    collision=[h['part'] for h in table if h['part']!=part and h['midi']==m
               and abs(h['start']-t)<.36*u]
    # Position the decision in an elastic window around the matched syllable.
    choices=[]
    # A pulse may move relative to the model if the singers change tempo
    # during a long vowel. Use a nearby measured beat as a soft constraint.
    pulse=audio.grid[np.argmin(abs(audio.grid-t))]
    if abs(pulse-t)>.32*u:pulse=t
    for center in t+np.arange(-.27,.271,.03)*u:
        if min(center-y0(g),y1(g)-center)<.44*u:continue
        info=audio.boundary(m,center,seat)
        dip=info['dip_db'];recovery=info['recovery_db'];color=info['change_db']
        peak,noise,pan=audio.noise(center-.38*u,center-.06*u)
        vowel=float(np.median(info['pan_db']))
        similarity=max([angular(info['shape_db'],v) for v in models],default=0.)
        agreement=abs(vowel-seat)<3.0
        consonant=(noise>6. and abs(pan-seat)<2.6 and
                   .04*u<center-peak<.38*u and color>=1.9)
        rebound=(dip>2.8 and recovery>3.2 and color>1.8)
        direct=(color>4.6 and recovery>3.5 and similarity>.72)
        if collision:
            # Right at a shared onset an energy rise alone is inconclusive.
            if not (direct and agreement and max(-np.array(info['shape_db'][1:4]))>5.5):
                continue
            reason='matched vowel at simultaneous entrance'
        elif agreement and consonant and (dip>1.2 or similarity>.55):
            reason='consonant and vowel in same position'
        elif agreement and rebound:
            reason='vowel trough and recovery'
        elif agreement and direct:
            reason='matched change of vowel'
        else:continue
        score=(.25*min(dip,5)+.12*min(recovery,9)+.12*min(color,8)
               +.37*similarity-.26*((center-t)/(.15*u))**2
               -.25*((center-pulse)/(.15*u))**2
               -.055*abs(vowel-seat))
        record=dict(action='split repeated vowel',part=part,midi=m,time=q(center),
                    estimated=q(t),support=q(strength),evidence=reason,simultaneous=collision,
                    shape_similarity=q(similarity),noise_peak=q(peak),noise_pan_db=q(pan),
                    hiss=q(noise),**info)
        choices.append((score,record))
    return max(choices,key=lambda z:z[0])[1] if choices else None

def check_syllables(audio,table,runs,mapping,exposed,seats,report):
    u=audio.beat
    # Gather hypotheses before changing any matched run; an inserted cut
    # should never become an extra vote for a later change.
    tests=[]
    for part in UPPER:
        for i,g in sorted(mapping[part].items()):
            models=[v[i] for v in exposed]+[mapping[v][i] for v in UPPER
                   if v!=part and i in mapping[v]]
            goals,votes=pulse_cues(g,models,u)
            if votes<3:continue
            for k,t in enumerate(goals):
                if all(abs(n['start']-t)>.43*u for n in g):
                    tests.append(('add',part,i,k,g,t,votes))
            for j,n in enumerate(g[1:],1):
                if all(abs(n['start']-t)>.50*u for t in goals):
                    tests.append(('remove',part,i,j,g,n['start'],votes))
    proposals=[]
    for mode,part,i,k,g,t,votes in tests:
        m=pitch(g)
        if mode=='add':
            if overlap_handoff(audio,runs,part,g,t,seats[part],report): continue
            record=evaluate_repeat(audio,mapping,part,i,k,g,t,seats,table)
            if record:
                record['analogues']=int(votes)
                proposals.append((g,record))
        else:
            other=[n for n in table if n['part'] in UPPER and n['part']!=part and
                   n['midi']==m and abs(n['start']-t)<.32*u]
            if not other:continue
            peak,hiss,pan=audio.noise(t-.40*u,t+.02*u)
            feat=audio.boundary(m,t,seats[part])
            if (hiss<10 or abs(pan-seats[part])<4. or
                    min(abs(pan-x) for x in seats.values())>2.8 or
                    feat['dip_db']>2.5 or feat['recovery_db']>2.8 or
                    feat['change_db']>3.8 or abs(g[k-1]['end']-t)>.02):continue
            record=dict(action='sustain through other entrance',part=part,midi=m,
                     time=t,other_part=other[0]['part'],other_start=other[0]['start'],
                     noise_peak=q(peak),noise_pan_db=q(pan),analogues=int(votes),**feat)
            proposals.append((g,record))
    for g,item in proposals:
        time=item['time']
        if item['action']=='sustain through other entrance':
            j=next((j for j,n in enumerate(g) if n['start']==time),None)
            if not j:continue
            g[j-1]['end']=g[j]['end']
            table.remove(g[j]);g.pop(j)
        else:
            n=next((n for n in g if n['start']+.39*u<time<n['end']-.39*u),None)
            if n is None:continue
            added=dict(n,start=time)
            n['end']=time;table.append(added);g.insert(g.index(n)+1,added)
        report.append(item)

def infer(notes,folder):
    folder=Path(folder)
    table=[dict(n) for n in notes]
    report=dict(method='Homologous pitch runs, consonant position, harmonic balance and pulse timing.',
        uncertainty='The attack tests are acoustic heuristics. Simultaneous singers on the same pitch remain ambiguous.',
        sections=[],changes=[])
    upper=read(folder,'upper_i_trace')
    entries=read(folder,'imitator_l_trace')
    for entry in entries.get('entries',[]):
        if not entry.get('detected') or not entry.get('tail') or entry.get('following_offset_beats',0)<=0:
            continue
        beat=entry['pulse_seconds']
        if not any(rep.get('delay_seconds',0)>0 and abs(rep['start']-entry['phrase_start'])<beat
                   for rep in upper.get('repetitions',[])):continue
        chain=read(folder,'chorus_r_trace')
        picked=section(table,entry,chain,upper['template'])
        if not picked:continue
        runs,gates,offsets=picked
        ex=witnesses(table,runs['S'],beat)
        if len(ex)<2:continue
        mapping={'S':dict(enumerate(runs['S']))}
        for v in UPPER[1:]:
            mapping[v]=match(runs['S'],runs[v],gates[v][0]-gates['S'][0],beat)
        if min(map(len,mapping.values()))<.75*len(runs['S']):continue
        audio=Audio(folder,gates['S'][0],gates['A'][1],
                    [pitch(g) for seq in runs.values() for g in seq],beat)
        seats,peaks=learn_seats(audio,chain,gates)
        if not seats:continue
        section_info=dict(limits=gates,stereo_db=seats,consonant_groups=len(peaks),
                independent_performances=[y0(g[0]) for g in ex],matched_runs={v:len(mapping[v]) for v in UPPER})
        for v in UPPER:
            if 'shifts' not in section_info:section_info['shifts']={}
            section_info['shifts'][v]=[pitch(g)-pitch(runs['S'][i]) for i,g in sorted(mapping[v].items())]
        report['sections'].append(section_info)
        log=report['changes']
        reassign_early(audio,mapping,offsets,seats,log)
        acoustic_cues(audio,mapping,offsets,seats,peaks,log)
        check_syllables(audio,table,runs,mapping,ex,seats,log)
    if report['changes']:
        # Stable equal-time ordering keeps every untouched part in its
        # input order, including chords with several rows in one part.
        table.sort(key=lambda n:n['start'])
    return table,report

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    folder=root/'v4'/'temp'
    out,tr=infer(read(folder,'div_voice'),folder)
    (root/'canon_z.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    (root/'canon_z_trace.json').write_text(json.dumps(tr,indent=2),encoding='utf-8')
    print(json.dumps(tr,indent=2))
