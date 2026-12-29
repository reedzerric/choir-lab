"""Follow recurring choir phrases and partial imitations in a stereo mix.

This extension consumes the audio-only upper_i estimate. A relative beat
grid is learned from matching lines and optional independently detected
beats. Candidate delays, pitches, and durations all come from the supplied
performance and blind note hypotheses.
"""
from pathlib import Path
import json
import numpy as np
from scipy import signal, ndimage
from scipy.fft import rfft
from scipy.io import wavfile

ROOT=Path(__file__).resolve().parent
FPS=25
BASE=32
VOICES=('S','S2','A')

def read(name):
    return json.loads((ROOT/(name+'.json')).read_text(encoding='utf-8-sig'))

def read_features():
    path=ROOT/'evidence.npz'
    if not path.exists():
        path=ROOT/'v4/temp/evidence.npz'
    with np.load(path) as d:
        return {k:d[k] for k in d}

def norm(x):
    return np.sqrt(np.square(x).sum(axis=-1))

def time(x):
    return round(float(x)/FPS,2)

def frame(t):
    return round(t*FPS)

def event(part,p,b,c):
    return {'part':part,'midi':int(p),'start':time(b),'end':time(c)}

def smooth(x,sd):
    return ndimage.gaussian_filter1d(x,sd,axis=0)

def shifted(x,delta):
    return x[np.clip(np.arange(len(x))-delta,0,len(x)-1)]

def spectra(d):
    # Stereo harmonics up to ~4 kHz on a frequency grid following the
    # measured time-varying pitch reference. Avoid summing channels first.
    sr,wav=wavfile.read(ROOT/'choir.wav',mmap=True)
    if wav.ndim==1:
        wav=wav[:,None]
    y=signal.resample_poly(wav.astype('f'),8000,sr,axis=0)
    n=len(d['shift'])
    pcm=np.pad(y,((800,max(1600,320*n+800-len(y))),(0,0)))
    win=np.hanning(1600).astype('f')[:,None]
    m=np.arange(d['evidence'].shape[1])+BASE
    a=np.zeros((n,len(m),5,pcm.shape[1]),dtype='f')
    f=np.zeros(a.shape[:-1],dtype='f')
    air=np.zeros((n,4),dtype='f')
    grid=2**(np.linspace(-.47,.47,13)/12)
    for i in range(0,n,96):
        ts=np.arange(i,min(n,i+96))
        block=pcm[ts[:,None]*320+np.arange(1600)]
        fft=np.abs(rfft(block*win,4096,axis=1))
        for h,(start,end) in enumerate([(120,450),(450,950),(950,1850),(1850,3800)]):
            band=fft[:,round(start*4096/8000):round(end*4096/8000)]
            air[ts,h]=np.sqrt(np.mean(band**2,axis=(1,2)))
        fft[:,-1]=0
        hz=440*2**((m[None,:]+d['shift'][ts,None]-69)/12)
        bins=4096/8000*hz[:,:,None,None]*np.arange(1,6)[:,None]*grid
        ids=np.minimum(2048,np.rint(bins).astype(int))
        spec=fft[np.arange(len(ts))[:,None,None,None],ids]
        center=(norm(spec)*np.exp(-np.linspace(-1,1,13)**2*.40)).argmax(-1)
        a[ts]=np.take_along_axis(spec,center[...,None,None],axis=-2)[...,0,:]
        f[ts]=np.linspace(-.47,.47,13)[center]
    return a,f,air

class Sound:
    def __init__(self,d=None):
        self.d=read_features() if d is None else d
        self.ev=self.d['evidence']
        self.raw=self.d['raw']
        self.stereo,self.detune,self.air=spectra(self.d)
        self.amp=norm(self.stereo)
        self.n=len(self.ev)
        self.floor=max(1e-7,np.quantile(self.amp[:,:,0].max(1),.75)*.025)
        self.f0=smooth(self.amp[:,:,0],1.3)
        self.level=self.f0.max(1,keepdims=True)
        self.strength=np.clip(.50+.50*np.log((self.floor+self.f0)/(self.floor+.14*self.level)),0,1)
        rise=np.log((self.f0+self.floor)/(shifted(self.f0,6)+self.floor))
        self.onset=shifted(smooth(np.clip(rise,0,1.2)*self.strength,1.8),-3)
        self.sal=.49*self.ev+.22*self.raw+.29*self.strength
        self.q=smooth(self.amp,1.05)
        self.logq=np.log(self.q+self.floor*.28)

    def feat(self,p,b,c):
        j=p-BASE
        later=slice(max(0,b-4),min(b+5,self.n))
        body=slice(max(b,0),min(c,self.n))
        if c<=0 or b>=self.n or c<=b:
            return np.zeros(5)
        return np.array([self.sal[body,j].mean(),self.ev[body,j].mean(),self.raw[body,j].mean(),
                         self.onset[later,j].max(),self.strength[body,j].mean()])

class Meter:
    def __init__(self,trace,seg):
        self.seg=seg
        self.motif=trace['template']
        self.p=np.array([x['midi'] for x in self.motif],dtype=int)
        lag=seg['delay_seconds']
        self.lines=[]
        for k,part in enumerate(('S','S2')):
            if not lag and k:break
            seq=[n for n in trace['notes'] if n['part']==part and n['origin'] in ('motif','delayed motif') and
                 n['start']>=seg['start']-.04 and n['start']<seg['start']+2*(self.motif[-1]['end']-self.motif[0]['start'])]
            skip=0
            line=np.full(len(self.p),np.nan)
            for j,p in enumerate(self.p):
                if skip<len(seq) and seq[skip]['midi']==p:
                    line[j]=seq[skip]['start']
                    skip+=1
            self.lines.append(line)
        self.lines=np.asarray(self.lines)
        ref=np.array([n['start'] for n in self.motif])
        lengths=np.diff(self.lines,axis=1)
        ix=np.isfinite(lengths[0])
        ratio=np.median(lengths[0,ix]/np.diff(ref)[ix])
        expected=np.diff(ref)*ratio
        if len(lengths)>1:
            expected=np.nanmedian(np.vstack((lengths,expected)),axis=0)
        else:
            expected=np.where(ix,.65*lengths[0]+.35*expected,expected)
        # Estimate a subdivision pulse from short note durations and the
        # fitted entry offset, with a penalty on isolated half pulses.
        short=expected[expected<np.percentile(expected,60)]
        pulse=np.median(short)
        opts=np.linspace(.82*pulse,1.18*pulse,201)
        normdur=expected[None,:]/opts[:,None]
        units=np.maximum(np.rint(normdur),1)
        short_pair=(normdur[:,1:]<.74)&(normdur[:,:-1]>1.25)&(normdur[:,:-1]<1.85)
        units[:,1:][short_pair]=.5
        units[:,:-1][short_pair]=1.5
        errors=(normdur-units)**2
        score=np.mean(errors/np.sqrt(units+.1),axis=1)+.26*((opts/pulse)-1)**2
        if lag:score+=.18*(lag/opts-np.rint(lag/opts))**2
        best=score.argmin()
        self.pulse=float(opts[best])
        self.beats=np.r_[0,np.cumsum(units[best])]
        self.delay=round(lag/self.pulse)
        anchors=self.beats[None,:]+np.arange(len(self.lines))[:,None]*self.delay
        ok=np.isfinite(self.lines)
        self.x=anchors[ok]
        self.y=self.lines[ok]
        self.fit()

    def fit(self,extra=None):
        x,y=self.x,self.y
        if extra is not None:
            xx,yy=extra
            x=np.r_[x,xx]
            y=np.r_[y,yy]
        # Penalized least squares on a beat grid. Iteratively reweight
        # outlying attacks so a reverberant note cannot drag its neighbors.
        grid=np.arange(int(np.ceil(self.beats[-1]+max(14,6*self.delay)))+1)
        kernel=np.maximum(1-np.abs(x[:,None]-grid[None,:]),0)
        curv=np.diff(np.eye(len(grid)),n=2,axis=0)
        slopes=np.diff(np.eye(len(grid)),axis=0)
        index=np.ones(len(x))
        for _ in range(5):
            a=kernel.T*index
            lhs=a@kernel+31*curv.T@curv+1.4*slopes.T@slopes
            rhs=a@y+1.4*slopes.T@np.full(len(grid)-1,self.pulse)
            t=np.linalg.solve(lhs,rhs)
            index=np.minimum(1,.18*np.median(np.diff(t))/(np.abs(kernel@t-y)+1e-8))
        self.grid=grid
        self.t=t

    def at(self,beats):
        return np.interp(beats,self.grid,self.t)

    def spans(self,offset=0):
        x=np.r_[self.beats,self.beats[-1]+4]+offset
        tt=np.rint(self.at(x)*FPS).astype(int)
        return [(int(p),int(b),int(c)) for p,b,c in zip(self.p,tt,tt[1:])]

def occupancy(notes,sound):
    x=np.zeros_like(sound.ev)
    on=np.zeros_like(x)
    for n in notes:
        b,c=frame(n['start']),frame(n['end'])
        p=n['midi']-BASE
        x[b:c,p]=1
        if b<len(on):
            on[b,p]=1
    return x,on

def candidate(sound,meter,occ,on,lag,transpose=0):
    spans=meter.spans(lag)
    features=[]
    for i,(p,b,c) in enumerate(spans):
        p+=int(transpose[i]) if np.ndim(transpose) else int(transpose)
        s,e,r,a,f=sound.feat(p,b,c)
        same=occ[b:c,p-BASE].mean() if c>b else 1
        duplicate=on[max(0,b-6):b+7,p-BASE].max(initial=0)
        novelty=a*(1-duplicate)
        independent=(1-same)*np.clip((e-.4)*1.8,0,1)
        # A matching, independent movement is useful even when a held
        # unison occupies every frame between two staggered attacks.
        reward=1.15*(s-.64)+.38*(r-.47)+.79*(novelty-.37)+.32*(independent-.3)
        if s<.35 or e<.37:reward-=.9
        features.append((p,b,c,float(reward),float(novelty),float(independent),float(s),float(same)))
    r=np.array([x[3] for x in features])
    # Binary hidden state for continuation / divergence. Moderate cost
    # for changing state, with no obligation to complete the melody.
    path=[]
    prev=np.array([0.,-1.0])
    for v in r:
        m=prev[:,None]-np.array([[0,1.1],[.56,0.]])
        ix=m.argmax(axis=0)
        prev=m[ix,np.arange(2)]+[0,v]
        path.append(ix)
    v=prev[1]-.56
    state=int(v>prev[0])
    value=max(v,prev[0])
    active=[]
    for ix in path[::-1]:
        active.append(state)
        state=ix[state]
    active=np.array(active[::-1],dtype=bool)
    rr=np.r_[0,np.flatnonzero(np.diff(active))+1,len(active)]
    groups=[(int(i),int(j)) for i,j in zip(rr,rr[1:]) if active[i] and j-i>=4]
    return float(value),groups,features

def voiced_segments(sound,meter,occ,on,lag):
    # A change of key interval or a break is preferable to generating a
    # high note unsupported by the recording. Keep the momentary shift
    # constant through a phrase where possible. Costs are fit scores.
    shifts=np.arange(-12,5)
    fits=[candidate(sound,meter,occ,on,lag,int(k))[2] for k in shifts]
    data=np.array(fits).transpose(1,0,2)
    p=data[:,:,0]
    em=data[:,:,3].copy()
    em+=.16
    em[:,shifts==0]+=.10
    em-=.12*np.maximum(0,p-71)
    em[(p<59)|(p>75)]=-8.
    em=np.c_[em,np.zeros(len(p))]
    cost=.98+.009*np.abs(shifts[:,None]-shifts)
    cost=np.pad(cost,((0,1),(0,1)),constant_values=.82)
    np.fill_diagonal(cost,0.)
    prev=np.zeros(len(shifts)+1)
    path=[]
    for j,e in enumerate(em):
        transition=cost.copy()
        if j:
            jump=abs(meter.p[j]-meter.p[j-1])
            transition*=1.-min(.38,max(jump-3,0)*.072)
            movement=np.abs(p[j-1,:,None]-p[j,None,:])
            transition[:-1,:-1]+=.043*np.maximum(movement-4.,0.)
        scores=prev[:,None]-transition
        best=scores.argmax(0)
        path.append(best)
        prev=scores[best,np.arange(len(best))]+e
    idx=int(prev.argmax())
    choice=[]
    for q in path[::-1]:
        choice.append(idx)
        idx=q[idx]
    return [(int(shifts[k]),fits[k][j]) if k<len(shifts) else (None,None)
            for j,k in enumerate(choice[::-1])]

def read_pulses():
    for directory in (ROOT,ROOT/'v4/temp'):
        if (directory/'pulse.npy').exists():
            return np.asarray(np.load(directory/'pulse.npy'),dtype=float)
        if (directory/'pulse.json').exists():
            return np.array(json.loads((directory/'pulse.json').read_text()))
    return np.array([])

def syllables(s):
    # Evidence of a new vowel on a held pitch. Use spectral change at
    # matching harmonics plus consonant noise, gated by actual pitch.
    h=s.logq[:,:,:3]
    weight=np.array([.50,.31,.19])
    attack=(np.clip(shifted(h,-5)-shifted(h,1),-.3,2.4)*weight).sum(2)
    drop=(np.clip(shifted(h,6)-shifted(h,1),-.4,2.4)*weight).sum(2)
    tilt=h[:,:,1:]-h[:,:,:1]
    delta=np.clip(np.abs(shifted(tilt,-5)-shifted(tilt,4)).mean(2),0,2)
    band=np.log(s.air[:,-1]+s.floor*.005)
    cons=np.maximum(0,band-.5*(shifted(band,6)+shifted(band,-6)))[:,None]
    g=np.clip((shifted(s.ev,-5)+shifted(s.ev,5))*.85,0,1)
    novelty=smooth(.95*np.maximum(attack,0)+.41*np.minimum(np.maximum(drop,0),np.maximum(attack,0))+
                   .37*delta+.77*np.clip(cons,0,1.25),1.12)*g
    return novelty,attack,drop,delta,cons

def find_entry(sound,meter,notes):
    """Find partial copies distinct from the already fitted lines."""
    occupied,on=occupancy([x for x in notes if x['part'] in ('S','S2')],sound)
    limit=max(8,4*meter.delay)
    offsets=np.arange(meter.delay+1,limit+.01,.25)
    fit=[candidate(sound,meter,occupied,on,lag) for lag in offsets]
    gains=np.array([a for a,_,_ in fit])
    k=int(gains.argmax())
    lag=float(offsets[k])
    value,groups,features=fit[k]
    strongest=max(gains[np.abs(offsets-lag)>=.9],default=0.)
    support=sum(b-a for a,b in groups)
    distinct=sum(features[j][4]>.45 and features[j][7]<.65 for a,b in groups for j in range(a,b))
    accepted=bool(value>3.3 and value-strongest>1.7 and support>=8 and distinct>=4)
    info={'phrase_start':meter.seg['start'],'pulse_seconds':meter.pulse,
          'lead_onset_beats':meter.beats.tolist(),'following_offset_beats':meter.delay,
          'sweep':[[float(o),round(float(v),3)] for o,v in zip(offsets,gains)],
          'detected':accepted,'best_delay_beats':lag,'groups':groups,'novel_attacks':int(distinct)}
    if not accepted:
        return None,info
    route=voiced_segments(sound,meter,occupied,on,lag)
    info['transpositions']=[q[0] for q in route]
    return route,info

def entry_checks(sound,meter,notes,info):
    from copy import copy
    # These are robustness checks of a recording-specific hypothesis.
    # They measure sensitivity to distinct evidence components, without
    # treating any of the existing note lists as ground truth.
    mask,_=occupancy([n for n in notes if n['part'] in ('S','S2')],sound)
    isolated=ndimage.maximum_filter1d(mask,7,axis=0)==0
    trials=[]
    for kind in ('weaker_onsets','evidence_salience','raw_salience','no_new_pitch','no_onsets'):
        s=copy(sound)
        if kind=='weaker_onsets':
            s.onset=.75*s.onset
        elif kind=='evidence_salience':
            s.sal=s.ev
        elif kind=='raw_salience':
            s.sal=s.raw
        elif kind=='no_new_pitch':
            s.sal=np.where(isolated,.05,s.sal)
            s.ev=np.where(isolated,.05,s.ev)
            s.raw=np.where(isolated,.05,s.raw)
            s.onset=np.where(isolated,.01,s.onset)
        elif kind=='no_onsets':
            s.onset=np.zeros_like(s.onset)
        _,trial=find_entry(s,meter,notes)
        mismatch=[]
        if trial['detected']:
            mismatch=[j for j,(a,b) in enumerate(zip(info['transpositions'],trial['transpositions'])) if a!=b]
        trials.append({'test':kind,'detected':trial['detected'],
                       'delay_if_detected':trial['best_delay_beats'] if trial['detected'] else None,
                       'unstable_indices':mismatch})
    return trials

def optimize_attacks(sound,route,meter,lag,novelty):
    frame_pulse=meter.pulse*FPS
    nominal=meter.spans(lag)
    offsets=[]
    edge=[]
    valid=[]
    for j,(interval,a) in enumerate(route):
        pp,b,c=nominal[j]
        if a is None:
            offsets.append(np.array([b]))
            edge.append(np.array([0.]))
            valid.append(False)
            continue
        p,b,c=a[:3]
        k=p-BASE
        radius=round(frame_pulse*.37)
        reach=radius
        # The last cadence can lengthen independently. Look beyond the
        # ordinary tolerance only if there is evidence of a continued note.
        if j==len(route)-1 and a[4]<.26:
            reach=round(1.55*frame_pulse)
        opts=np.arange(max(5,b-radius),min(c-4,b+reach+1,sound.n-7))
        growth=sound.onset[opts,k]
        contrast=sound.sal[opts+4,k]-sound.sal[opts-4,k]
        reward=.81*growth+.30*contrast+.14*novelty[opts,k]
        reward+=.13*sound.ev[opts+3,k]
        delta=(opts-b)/frame_pulse
        reward-=np.minimum(2.9*delta**2,.23+.2*np.abs(delta))
        offsets.append(opts)
        edge.append(reward)
        valid.append(True)
    back=[]
    val=edge[0]
    for j in range(1,len(offsets)):
        expected=nominal[j][1]-nominal[j-1][1]
        step=offsets[j][None,:]-offsets[j-1][:,None]
        if j==len(offsets)-1 and len(offsets[j])>frame_pulse:
            cost=.08*((step-expected)/max(.88*expected,4))**2
        else:
            cost=.16*((step-expected)/max(.28*expected,4))**2
        cost[step<max(5,.57*expected)]=1e4
        score=val[:,None]-cost
        ix=score.argmax(0)
        val=edge[j]+score[ix,np.arange(len(ix))]
        back.append(ix)
    k=int(val.argmax())
    starts=[offsets[-1][k]]
    for j in range(len(offsets)-2,-1,-1):
        k=back[j][k]
        starts.append(offsets[j][k])
    starts=starts[::-1]+[nominal[-1][2]]
    items=[]
    for j,((interval,a),b,c) in enumerate(zip(route,starts,starts[1:])):
        if not valid[j]:
            items.append(None)
            continue
        p=a[0]
        level,ev,raw,rise,_=sound.feat(p,b,c)
        if ev<.36 or level<.41 or (raw<.09 and rise<.32):
            items.append(None)
            continue
        items.append(event('A',p,b,c))
    return items

def splice(notes,part,start,end,new):
    keep=[]
    for n in notes:
        if n['part']!=part or n['end']<=start or n['start']>=end:
            keep.append(n)
            continue
        if start-n['start']>.24:
            keep.append(dict(n,end=start))
        if n['end']-end>.24:
            keep.append(dict(n,start=end))
    return keep+new

def harmony(notes,sound,meter,voice_g):
    # On a harmonized statement decode alto and the second upper line
    # jointly. The middle line must have its own pitch evidence. A gap
    # state in each part is always an available option.
    b=frame(meter.seg['start'])
    c=frame(meter.at(meter.beats[-1]+9))
    select=lambda part:[n for n in notes if n['part']==part]
    lead,lead_attacks=occupancy(select('S'),sound)
    mid,_=occupancy(select('S2'),sound)
    low,_=occupancy(select('A'),sound)
    alto_prior,_=occupancy([x for x in voice_g if x['part']=='A'],sound)
    men,_=occupancy(select('T')+select('B'),sound)
    # Suppress the room tail of the upper line with a decaying exclusion
    # mask. An independent new attack can release the exclusion early.
    exclude=lead.copy()
    for t in range(b+1,c):
        exclude[t]=np.maximum(exclude[t],exclude[t-1]*.916*(1-.6*min(1.,float(np.max(sound.onset[t]*exclude[t-1])))))
    base=(.44*sound.sal+.33*sound.ev+.23*sound.raw-.62-.09*men+
          .053*alto_prior-.91*exclude)
    # State 0 indicates no event.
    states=[(a,h) for a in [0,*range(59,70)] for h in [0,*range(64,75)] if not a or not h or a+2<=h]
    states=np.array(states)
    nstates=len(states)
    au,hi=states.T
    def tr(p):
        change=np.abs(p[None,:]-p[:,None])
        penalty=1.65+.074*change
        penalty[(p[None,:]==0)|(p[:,None]==0)]=1.08
        penalty[change==0]=0
        return penalty
    cost=tr(au)+tr(hi)
    # A switch between parts should be motivated by a melodic change.
    exchange=((au[:,None]==hi[None,:])&(au[:,None]>0))|((hi[:,None]==au[None,:])&(hi[:,None]>0))
    cost+=1.05*exchange
    a_ix=np.maximum(0,au-BASE)
    h_ix=np.maximum(0,hi-BASE)
    value=-cost[0]
    v_a=.091*low+.046*mid
    v_h=.19*mid+.067*low
    emissions=(base[b:c, a_ix]+v_a[b:c,a_ix]+.026-.026*np.maximum(au-66,0))*(au>0)
    emissions+=(base[b:c,h_ix]+v_h[b:c,h_ix]-.031-.024*np.maximum(67-hi,0))*(hi>0)
    emissions+=.016*((au>0)&(hi>0))
    steps=[]
    for t in range(b,c):
        score=value[:,None]-cost
        i=score.argmax(0)
        value=score[i,np.arange(nstates)]+emissions[t-b]
        steps.append(i)
    k=int(np.argmax(value))
    decoded=[]
    for i in steps[::-1]:
        decoded.append(states[k])
        k=i[k]
    x=np.asarray(decoded[::-1])
    out=[]
    for idx,part in enumerate(('A','S2')):
        changes=np.r_[0,np.flatnonzero(np.diff(x[:,idx]))+1,len(x)]
        for start,end in zip(changes,changes[1:]):
            p=x[start,idx]
            if not p or end-start<7:continue
            out.append(event(part,p,b+start,b+end))
    return out,time(b),time(c)

def sounding(notes,part):
    return sorted((n for n in notes if n['part']==part),key=lambda n:n['start'])

def revise_harmony(notes,sound,meter,voice_g):
    layer,left,right=harmony(notes,sound,meter,voice_g)
    # At an overlap, keep a sustained pitch with the singer who approached
    # it. Chopping it in two when another voice enters is seldom warranted.
    for h in sounding(layer,'S2'):
        for a in sounding(layer,'A'):
            if h['midi']!=a['midi'] or abs(a['end']-h['start'])>.12:
                continue
            neighbors=[n for n in layer if n['part']=='S2' and n!=h and abs(n['end']-a['start'])<.22]
            if neighbors and abs(neighbors[-1]['midi']-a['midi'])<=3:
                h['start']=max(a['start'],neighbors[-1]['end'])
                layer.remove(a)
    # A held lead may be louder than the next entering voice. When the
    # same pitch continues with high support, delay its release and
    # attribute the lower fresh onset to the incoming line.
    lead=sounding(notes,'S')
    for h in sounding(layer,'S2'):
        for n,m in zip(lead,lead[1:]):
            if h['midi']!=n['midi'] or abs(h['start']-n['end'])>.12 or abs(m['start']-n['end'])>.12:
                continue
            if h['end']>=m['end']-.3 or m['midi']>=n['midi']:
                continue
            if sound.feat(h['midi'],frame(h['start']),frame(h['end']))[1]<.78:
                continue
            h['midi']=m['midi']
            h['start']=m['start']
            n['end']=m['start']=h['end']
    for part in ('A','S2'):
        notes=splice(notes,part,left,right,sounding(layer,part))
    return notes

def tail_segments(sound,notes,trace,meter,novelty,third):
    # Recognize a prolonged common upper pitch only when both incoming
    # lines have already reached it and the recording sustains it.
    p=int(meter.p[-1])
    k=p-BASE
    leads=[]
    for part in ('S','S2'):
        seq=[x for x in trace['notes'] if x['origin']=='delayed motif' and x['part']==part
             and meter.seg['start']-.08<=x['start']<=meter.t[-1]]
        if not seq or seq[-1]['midi']!=p:
            return notes,{}
        leads.append(seq[-1])
    start=max(frame(n['end']) for n in leads)
    supported=(sound.ev[:,k]>.43)&(sound.strength[:,k]>.5)
    direct=smooth(supported.astype(float),3)>.31
    index=np.flatnonzero(~direct[start:])
    end=int(start+index[0]) if len(index) else sound.n-1
    # Cut the final air tail using the local amplitude decline. A slow
    # diminuendo remains pitched until the final distinct drop.
    if end-start<8*meter.pulse*FPS:
        return notes,{}
    p95=np.quantile(sound.f0[start:end,k],.95)
    while end>start and sound.f0[end-1,k]<.073*p95:
        end-=1
    if end<=start+2*FPS:
        return notes,{}
    other=[x for x in notes if x['part'] in ('S','S2','A') and frame(x['start'])>=start and
           frame(x['start'])<end and x['midi']!=p]
    for x in other:
        b,c=frame(x['start']),frame(x['end'])
        q=x['midi']-BASE
        independent=sound.raw[b:c,q].mean()
        if independent>.47 and c-b>7:
            end=min(end,b)
    if end-start<8*meter.pulse*FPS:
        return notes,{}
    peaks=signal.find_peaks(novelty[:,k],distance=max(7,round(.65*FPS*meter.pulse)),prominence=.17)[0]
    grid=read_pulses()
    if not len(grid):
        grid=np.arange(meter.t[0],sound.n/FPS,meter.pulse)
    main,attack,drop,delta,cons=syllables(sound)
    candidates=[]
    for i in peaks:
        if i<=start or i>=end-8:continue
        pulse_dist=float(min(abs(grid-i/FPS)))
        # A spectral change without a matching pulse or attack is weak.
        if pulse_dist>.28:continue
        note_score=novelty[i,k]+.17*max(0.,1.-pulse_dist/.20)
        # In slow endings a consonant can precede its new vowel by a
        # considerable fraction of a beat. Require the vowel to follow.
        attack_strength=float(attack[i,k])
        if cons[i,0]>.86:
            horizon=min(end,i+round(meter.pulse*FPS*.76))
            late=float(attack[i:horizon,k].max(initial=0))
            if late>.34:
                attack_strength=max(attack_strength,late)
                note_score=max(note_score,1.+.35*late+.1*cons[i,0])
        if note_score<1.03 or attack_strength<.12:continue
        if sound.f0[i+4,k]<.15*p95:continue
        candidates.append((int(i),float(note_score),attack_strength,float(cons[i,0])))
    if not candidates:
        return notes,{}
    voiced=['S','S2']
    s0=frame(leads[0]['start'])
    s1=frame(leads[1]['start'])
    bounds={'S':s0,'S2':s1}
    if third and third[-1] is not None:
        a0=frame(third[-1]['end'])
        nearby=[t for t,_,_,_ in candidates if abs(t-a0)<meter.pulse*FPS]
        if nearby:
            a0=min(nearby,key=lambda t:abs(t-a0))
        if a0>=start and a0<end and sound.ev[a0:a0+FPS,k].mean()>.68:
            voiced.append('A')
            bounds['A']=a0
    out=[]
    for part in voiced:
        b=bounds[part]
        cuts=[]
        for t,score,fresh,consonant in candidates:
            if t-b<8 or end-t<8:continue
            if any(abs(t-a)<7 for a in bounds.values()):continue
            # New phonemes on an otherwise continuous pitch are clearest
            # on the entering strand. Require stronger agreement to mark a
            # simultaneous rearticulation on the other sustained voices.
            if part=='A' or score>=1.36 or (consonant>.73 and score>=1.14 and fresh>.37):
                cuts.append(t)
        for a,c in zip([b]+cuts,cuts+[end]):
            out.append(event(part,p,a,c))
        if part=='A':
            for n in notes:
                if n['part']=='A' and n['start']==third[-1]['start']:
                    n['end']=time(b)
        # Replace only the homogeneous area. Discard short upstream
        # fragments of the same pitch lingering in the reverb.
        right=max([time(end)]+[n['end'] for n in notes if n['part']==part and
                  n['midi']==p and time(end)-.6<n['end']<time(end)+1.3])
        notes=splice(notes,part,time(b),right,sounding(out,part))
    return notes,{'pitch':p,'starts':{part:time(a) for part,a in bounds.items()},
                  'end':time(end),'reattacks':[[time(i),round(score,3)] for i,score,_,_ in candidates],
                  'confidence':'The pitch is directly audible. Counts and assignments at unison are inferred from the preceding lines.'}

def fit_third(notes,sound,trace,meter,route,info,nov):
    lag=info['best_delay_beats']
    info['robustness']=entry_checks(sound,meter,notes,info)
    fitted=optimize_attacks(sound,route,meter,lag,nov)
    # Preserve earlier estimates at missing notes, even inside the canon.
    runs=[]
    for i,x in enumerate(fitted):
        if x is not None:
            if not i or fitted[i-1] is None:
                runs.append([])
            runs[-1].append(x)
    for seq in runs:
        a,b=seq[0]['start'],seq[-1]['end']
        # Avoid a doubled fragment from the previous estimate on either side.
        for n in sounding(notes,'A'):
            if n['midi']==seq[0]['midi'] and n['start']<=a<=n['end'] and a-n['start']<.32:
                a=n['start']
        notes=splice(notes,'A',a,b,seq)
    info['line']=fitted
    notes,tail=tail_segments(sound,notes,trace,meter,nov,fitted)
    info['tail']=tail
    return notes

def inspect_line(notes,part,meter,offset):
    events=sounding(notes,part)
    result=[]
    for j,(p,b,c) in enumerate(meter.spans(offset)):
        near=[n for n in events if abs(n['start']-time(b))<meter.pulse*.65]
        result.append(min(near,key=lambda n:abs(n['start']-time(b)),default=None))
    return result

def repeat_grid(notes,trace,meters,extra):
    motif=trace['template']
    lines=[motif]
    for m,ex in zip(meters,extra):
        lines.append(inspect_line(notes,'S',m,0))
        if m.delay:
            lines.append(inspect_line(notes,'S2',m,m.delay))
        if ex.get('detected'):
            lines.append(ex['line'])
    return lines

def lower_witness(notes,motif):
    # Look for a second exposed melody in the lower voices. Its vowels
    # can corroborate a division without using it as a source of pitches.
    shared={(n['midi'],n['start'],n['end']) for n in notes if n['part']=='T'}
    groups=[]
    for n in sounding(notes,'B'):
        if (n['midi'],n['start'],n['end']) not in shared:continue
        if not groups or n['start']-groups[-1][-1]['end']>.22:
            groups.append([])
        section=groups[-1]
        if section and n['midi']==section[-1]['midi']:
            section[-1]['end']=n['end']
        else:
            section.append(dict(n))
    witness=[None]*len(motif)
    for seq in groups:
        if len(seq)<len(motif)*.55:continue
        rate=(seq[-1]['start']-seq[0]['start'])/(motif[-1]['start']-motif[0]['start'])
        if not .7<rate<1.45:continue
        delta=seq[0]['midi']-motif[0]['midi']
        proposed=[]
        for n in motif:
            pred=seq[0]['start']+(n['start']-motif[0]['start'])*rate
            nearby=[x for x in seq if x['midi']==n['midi']+delta and abs(x['start']-pred)<.95]
            proposed.append(min(nearby,key=lambda x:abs(x['start']-pred),default=None))
        if sum(x is not None for x in proposed)>len(motif)*.6:
            return proposed
    return witness

def propose_syllables(notes,trace,meters,entries,novelty,sound):
    lines=repeat_grid(notes,trace,meters,entries)
    lines.append(lower_witness(notes,trace['template']))
    meter=max(meters,key=lambda m:m.delay)
    all_starts=[(n['midi'],frame(n['start'])) for n in notes if n['part'] in VOICES]
    proposed=[]
    log=[]
    for j in range(len(meter.p)-1):
        width=meter.beats[j+1]-meter.beats[j]
        for d in range(1,int(width)):
            support=[]
            for k,line in enumerate(lines):
                n=line[j]
                if not n or n['end']-n['start']<.42*width or n['end']-n['start']>.80*width:
                    continue
                is_output=0<k<len(lines)-1
                if is_output and not any(n is h or n==h for h in notes):continue
                p=n['midi']
                t=frame(n['start']+(n['end']-n['start'])*d/width)
                grid=np.arange(max(5,t-4),min(t+5,sound.n-5))
                q=novelty[grid,p-BASE]-.14*((grid-t)/4.)**2
                i=int(grid[q.argmax()])
                if sound.ev[i-3:i+4,p-BASE].mean()<.51:continue
                # Do not split a held note to explain an already known
                # entrance of the same pitch on another voice.
                if is_output and any(m==p and abs(v-i)<=6 for m,v in all_starts):
                    continue
                if min(i-frame(n['start']),frame(n['end'])-i)<7:continue
                support.append((n,i,float(max(q)),k))
            if len(support)<2:continue
            strongest=sorted([score for _,_,score,_ in support],reverse=True)
            witnesses=[score for _,_,score,k in support if k in (0,len(lines)-1)]
            corroborated=(strongest[0]>.93 and strongest[1]>.73 and max(witnesses,default=0.)>.62)
            corroborated|=len(witnesses)==2 and min(witnesses)>.72 and sum(q>.70 for q in strongest)>=4
            log.append({'index':j,'pulse_inside':d,'evidence':[[time(t),round(q,2)] for n,t,q,k in support],
                        'corroborated':bool(corroborated)})
            for n,i,score,k in support:
                if 0<k<len(lines)-1 and ((corroborated and score>.61) or score>1.39):
                    proposed.append((n,time(i),score))
    accepted=[]
    for n,t,q in sorted(proposed,key=lambda x:-x[2]):
        if any(abs(t-v)<.30 and n['part']==m['part'] for m,v,_ in accepted):continue
        accepted.append((n,t,q))
    return accepted,log

def divide(notes,changes):
    output=[]
    for n in notes:
        cuts=sorted(t for m,t,q in changes if m==n and n['start']+.24<t<n['end']-.24)
        for a,b in zip([n['start']]+cuts,cuts+[n['end']]):
            output.append(dict(n,start=a,end=b))
    return output

def run(notes=None,trace=None,voice_g=None):
    notes=read('upper_i') if notes is None else [dict(n) for n in notes]
    trace=read('upper_i_trace') if trace is None else trace
    voice_g=read('voice_g') if voice_g is None else voice_g
    sound=Sound()
    nov=syllables(sound)[0]
    entries=[]
    meters=[]
    for seg in trace['repetitions']:
        meter=Meter(trace,seg)
        route,info=find_entry(sound,meter,notes)
        if route is not None and meter.delay:
            notes=fit_third(notes,sound,trace,meter,route,info,nov)
        elif not meter.delay:
            notes=revise_harmony(notes,sound,meter,voice_g)
        entries.append(info)
        meters.append(meter)
    cuts,log=propose_syllables(notes,trace,meters,entries,nov,sound) if meters else ([],[])
    notes=divide(notes,cuts)
    notes.sort(key=lambda n:(n['start'],n['part'],n['midi']))
    result={'entries':entries,'syllable_candidates':log,'cuts':[dict(note=n,time=t,score=round(q,3)) for n,t,q in cuts]}
    return notes,result,sound

def validate(notes,base):
    for n in notes:
        assert set(n)=={'midi','part','start','end'}
        assert n['end']>n['start']>=0 and 0<=n['midi']<=127
    for part in VOICES:
        line=sounding(notes,part)
        assert all(a['end']<=b['start'] for a,b in zip(line,line[1:])),part
    for part in ('T','B'):
        def low(table):
            return sorted((x['start'],x['end'],x['midi']) for x in table if x['part']==part)
        assert low(notes)==low(base),part

def diagnostics(notes,sound,trace):
    shared={part:occupancy(sounding(notes,part),sound)[0] for part in (*VOICES,'T','B')}
    unstable=[]
    for section in trace['entries']:
        for trial in section.get('robustness',[]):
            for j in trial.get('unstable_indices',[]):
                if section['line'][j]:
                    unstable.append(section['line'][j])
    events=[]
    for n in notes:
        part=n['part']
        if part not in VOICES:continue
        p=n['midi']
        b,c=frame(n['start']),frame(n['end'])
        strength,e,r,a,root=sound.feat(p,b,c)
        conf=.46*e+.22*r+.18*min(1.,a)+.14*strength
        overlap=float(np.maximum.reduce([v[b:c,p-BASE] for k,v in shared.items() if k!=part]).mean())
        parent=float(sound.ev[b:c,p-12-BASE].mean()) if p-12>=BASE else 0.
        flags=[]
        if overlap>.5:flags.append('shared pitch')
        if parent>.61 and r<.38:flags.append('possible harmonic')
        if conf<.5:flags.append('weak acoustic evidence')
        if any(x['part']==part and x['midi']==p and x['start']<=n['start']<x['end'] for x in unstable):
            flags.append('sensitive to salience model')
        events.append(dict(n,confidence=round(conf,3),onset=round(a,3),raw=round(r,3),
                      evidence=round(e,3),shared_fraction=round(overlap,3),flags=flags))
    trace['notes']=events
    trace['method']='Performance-derived phrase matching with elastic pulse timing and changes of transposition.'
    trace['uncertainty']='Confidence is an uncalibrated acoustic score for pitch and attack. Separate voices and syllables at the same pitch remain ambiguous.'
    return trace

if __name__=='__main__':
    import mono_z
    result,report,sound=mono_z.run(folder=ROOT)
    validate(result,read('voice_g'))
    diagnostics(result,sound,report)
    (ROOT/'imitator_l.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (ROOT/'imitator_l_trace.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('events',len(result),{p:len(sounding(result,p)) for p in (*VOICES,'T','B')})
    print('extra syllables',len(report['cuts']))
