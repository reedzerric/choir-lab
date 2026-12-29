"""Audit bass and tenor assignments in dense choral passages.

Inputs are the proposed events, the recording, and its acoustic feature
arrays. Confidence is descriptive, not the probability that a singer was
present. The returned upper rows are untouched. No external templates.
"""
from pathlib import Path
import json

import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

FPS = 25
LOW = 35
KEYS = np.arange(LOW,66)
ORDERS = np.arange(1,10)
LOWER = ('B','T')

def _s(x):
    return round(float(x),4)

def _clip(x):
    return np.clip(x,0.,1.)

def _db(x):
    return 10*np.log10(np.maximum(1.e-16,x))

def _mean(x,w):
    return float(np.sum(x*w)/(np.sum(w)+1.e-9))

def _sl(a,b,trim=.10):
    pad=min((b-a)*.18,trim)
    lo=max(0,round((a+pad)*FPS))
    return slice(lo,max(lo+1,round((b-.60*pad)*FPS)))

def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def _spans(x):
    return np.flatnonzero(np.diff(np.r_[0,x,0])).reshape(-1,2)

def _order(n):
    return n['start'],n['part'],n['midi'],n['end']

def _note(part,p,a,b):
    return dict(part=part,midi=int(p),start=_s(a),end=_s(b))

def _overlap(n,a,b):
    return min(n['end'],b)-max(n['start'],a)

def _select(notes,a,b,part=None):
    return [n for n in notes if (part is None or n['part']==part)
            and _overlap(n,a,b)>.5*(b-a)-1.e-6]

def _keys(notes,a,b,part):
    return sorted(n['midi'] for n in _select(notes,a,b,part))

def _spectrum(path,shift,start,end,width):
    """Measure each partial separately. A lower note overlapping an octave
    cannot be inferred from the shared second partial alone.
    """
    sr,a=wavfile.read(path,mmap=True)
    rate=8000
    hop=rate//FPS
    n=2*round(rate*width/2)
    nfft=rate
    i0=max(0,round((start-.75)*FPS))
    i1=min(len(shift),round((end+.75)*FPS)+1)
    x=a[round(i0*sr/FPS):round(i1*sr/FPS)].astype('f')
    if x.ndim==1:
        x=np.column_stack((x,x))
    x=resample_poly(x[:,:2],rate,sr,axis=0)
    x/=max(1.e-9,float(abs(x).max()))
    pad=np.pad(x,((n//2,n//2+hop*2),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(pad,n,axis=0)[::hop]
    win=np.hanning(n).astype('f')*(4/n)
    rot=np.exp(2j*np.pi*np.arange(nfft//2+1)*(n//2)/nfft).astype('complex64')
    hz=440*2**((KEYS-69)/12)
    centers=hz[:,None]*ORDERS
    shape=len(shift),len(KEYS),len(ORDERS)
    data={k:np.zeros(shape,'f') for k in ('power','pan','tune','sharp','peak')}
    data['power'][:]=-160
    z=np.zeros((len(shift),len(KEYS),3,2),'complex64')
    grid=np.linspace(-.82,.82,23,dtype='f')
    weight=np.exp(-.5*(grid/.29)**2)
    for l in range(i0,i1,48):
        t=np.arange(l,min(l+48,i1))
        F=rfft(frames[t-i0]*win,nfft,axis=-1,workers=1)*rot
        P=(abs(F)**2).sum(axis=1)
        pan=(abs(F[:,1])**2-abs(F[:,0])**2)/(P+1.e-16)
        freq=centers*2**(shift[t,None,None]/12)
        bins=np.rint(freq[:,:,:,None]*2**(grid/12)).astype('i').clip(1,nfft//2-1)
        s=np.arange(len(t))[:,None,None,None]
        energy=P[s,bins]
        v=energy*weight
        vmax=v.max(axis=-1)
        normalized=v/(v.sum(axis=-1,keepdims=True)+1.e-16)
        data['power'][t]=_db(vmax)
        data['pan'][t]=np.sum(pan[s,bins]*normalized,axis=-1)
        data['tune'][t]=np.sum(grid*normalized,axis=-1)
        data['sharp'][t]=_db(vmax)-_db(energy[:,:,:,[0,1,-2,-1]].mean(axis=-1))
        data['peak'][t]=vmax/(energy.max(axis=-1)+1.e-16)
        # Evaluate phase at the nearest stable fundamental peak and its
        # multiples. Compare phase coupling to a time-shifted reference.
        best=np.argmax(v[:,:,0],axis=-1)
        at=np.take_along_axis(bins[:,:,0],best[...,None],axis=2)
        k=at*np.arange(1,4)
        z[t]=F[np.arange(len(t))[:,None,None],:,k]
    unit=z/(abs(z)+1.e-12)
    def relation(lag):
        basis=np.roll(unit[:,:,:1],lag,axis=0).conj()
        ph=basis**np.arange(2,4)[None,None,:,None]*unit[:,:,1:]
        return abs(gaussian_filter1d(ph,4.5,axis=0)).mean(axis=-1)
    data['lock']=relation(0)
    data['excess']=data['lock']-.5*(relation(-7)+relation(7))
    # Work in dB relative to a robust reference tied to this recording.
    ref=np.percentile(data['power'][i0:i1,:,0].max(axis=1),90)
    data['power']-=ref
    return data

def _mask(notes,score):
    """Attenuate the partials explained by neighboring voices."""
    pitches=np.arange(32,32+score.shape[1])
    support=_clip((score-.56)/.32)
    for n in notes:
        j=n['midi']-32
        if 0<=j<len(pitches):
            support[_sl(n['start'],n['end'],0),j]=1.
    ratio=2**((KEYS[:,None,None]-pitches[None,:,None])/12)*ORDERS
    other=np.maximum(1,np.rint(ratio))
    delta=12*np.log2(ratio/other)
    near=np.exp(-.5*(delta/.38)**2)*np.minimum(1,(6/other)**1.7)
    near*=KEYS[:,None,None]!=pitches[None,:,None]
    out=np.zeros((len(score),len(KEYS),len(ORDERS)),'f')
    for j in range(len(KEYS)):
        ix=np.flatnonzero(near[j].max(1)>.03)
        if ix.size:
            out[:,j]=np.max(support[:,ix,None]*near[j,ix],axis=1)
    return out

def _regions(notes,folder):
    # The upstream pulse analysis defines dense polyphony. Fall back to
    # simultaneous independent upper and lower parts if it is absent.
    tr=folder/'cantus_t_trace.json'
    if tr.exists():
        return [tuple(map(float,row)) for row in _read(tr).get('dense',[]) if len(row)==2]
    n=max([round(q['end']*FPS) for q in notes]+[0])+1
    active=np.zeros((n,3),'i')
    for row in notes:
        idx=LOWER.index(row['part']) if row['part'] in LOWER else 2
        active[_sl(row['start'],row['end'],0),idx]+=1
    meets=(active[:,:2].sum(axis=1)>=3)&(active[:,2]>0)
    valid=gaussian_filter1d(meets.astype(float),FPS)>.15
    return [(a/FPS,b/FPS) for a,b in _spans(valid) if b-a>8*FPS]

class _Analysis:
    def __init__(self,notes,folder,regions,width=.4,acoustic=None):
        self.notes=notes
        self.regions=regions
        self.grid=np.load(folder/'pulse.npy',allow_pickle=False).ravel()
        self.beat=float(np.median(np.diff(self.grid)))
        with np.load(folder/'clarity.npz') as f:
            self.score=f['score']
            self.tune=f['tune']
        with np.load(folder/'evidence.npz') as f:
            self.raw,self.shift=f['raw'],f['shift']
        if acoustic is None:
            acoustic=_spectrum(folder/'choir.wav',self.shift,min(a for a,b in regions),
                              max(b for a,b in regions),width)
        self.audio=acoustic
        self.share=_mask(notes,self.score)
        self.weights=(_clip((acoustic['power']+46)/22)*
                      np.clip((acoustic['sharp']+4)/14,.04,1)*
                      np.clip(acoustic['peak'],.05,1))
        self.cache={}
        self.inner=[n for n in notes if n['part'] in LOWER and n['midi'] in KEYS
                    and any(n['start']>=a-.04 and n['end']<=b+.04 for a,b in regions)]

    def inspect(self,a,b,p):
        if (a,b,p) in self.cache:return self.cache[a,b,p]
        j,k=p-LOW,p-32
        s=_sl(a,b,min(.20,(b-a)*.21))
        x=self.audio
        ww=self.weights[s,j]
        w=ww*(1-.955*self.share[s,j])
        pan=x['pan'][s,j]
        db=x['power'][s,j]
        f,l,u=ww[:,0],w[:,1:5],w[:,5:]
        side=[_mean(pan[:,0],f),_mean(pan[:,1:5],l),_mean(pan[:,5:],u)]
        # An octave collision is common in a split chorus. Temper the
        # fundamental direction but retain its signal for matched pitches.
        rel=np.array([np.mean(f),np.mean(l.sum(1)),np.mean(u.sum(1))])
        direct=np.clip(rel/[.58,.62,.48],0.,1.)
        direct[0]*=1-.52*float(self.share[s,j,0].mean())
        spatial=_mean(np.asarray(side),direct*[.48,.37,.15])
        best=np.median(db,axis=0)
        pre=_sl(max(0,a-.28),a-.03,0)
        post=_sl(b+.05,min(b+.35,len(self.score)/FPS),0)
        ldb=np.median(x['power'][pre,j,0])
        rdb=np.median(x['power'][post,j,0])
        out=dict(s=float(self.score[s,k].mean()),r=float(self.raw[s,k].mean()),
                 fund=float(best[0]),partial=best[1:].tolist(),side=side,rel=rel.tolist(),
                 pan=spatial,angle=float(self.tune[s,k].mean()),
                 pitch=float(np.median(x['tune'][s,j,0])),
                 sharp=float(x['sharp'][s,j,0].mean()),rise=float(best[0]-ldb),
                 drop=float(best[0]-rdb),shared=float(self.share[s,j,0].mean()),
                 harmonic=x['lock'][s,j].mean(axis=0).tolist(),
                 excess=x['excess'][s,j].mean(axis=0).tolist(),
                 peak=float(ww[:,0].mean()),center=float(x['peak'][s,j,0].mean()))
        self.cache[a,b,p]=out
        return out


def _describe(f):
    return dict(salience=_s(f['s']),raw=_s(f['r']),fundamental_db=_s(f['fund']),
                direction=_s(f['pan']),balance_per_band=[_s(x) for x in f['side']],
                peak=_s(f['peak']),prominence_db=_s(f['sharp']),tuning=_s(f['angle']),
                parent_lock=[_s(x) for x in f['harmonic']])

def _direction(A):
    """Train two stereo centroids. Exclude a pitch from its own validation.
    The statistic checks acoustic agreement with register anchors, not truth.
    """
    anchors=[[],[]]
    bass=sorted(n['midi'] for n in A.inner if n['part']=='B')
    tenor=sorted(n['midi'] for n in A.inner if n['part']=='T')
    if not bass or not tenor:return None
    lo,hi=np.percentile(bass,70),np.percentile(tenor,33)
    for n in A.inner:
        k=LOWER.index(n['part'])
        a,b,p=n['start'],n['end'],n['midi']
        if b-a<.65*A.beat or (k==0 and p>lo) or (k==1 and p<hi): continue
        f=A.inspect(a,b,p)
        if f['s']<.63 or f['shared']>.50 or f['peak']<.29:continue
        if any(o['part']!=n['part'] and o['midi']==p and _overlap(o,a,b)>.1 for o in A.notes):
            continue
        anchors[k].append((p,f['pan']))
    if min(map(len,anchors))<5:return None
    center=np.array([np.median([v for p,v in group]) for group in anchors])
    polarity=np.sign(center[1]-center[0])
    rankings=[[],[]]
    for k,group in enumerate(anchors):
        for p,v in group:
            rest=[[d for q,d in g if q!=p] for g in anchors]
            if min(map(len,rest))<3:continue
            mid=np.array([np.median(g) for g in rest])
            rankings[k].append(float((v-mid.mean())*np.sign(mid[1]-mid[0])))
    if min(map(len,rankings))<2:return None
    ranking=float(np.mean(np.subtract.outer(rankings[1],rankings[0])>0))
    return dict(bass=_s(center[0]),tenor=_s(center[1]),polarity=int(polarity),
                anchor_notes=list(map(len,anchors)),held_pitch_ranking=_s(ranking),
                reliable=bool(ranking>=.71 and abs(center[1]-center[0])>.12))

def _role(model,f):
    if not model or not model['reliable']:return .5
    return float(_clip((f['pan']-model['bass'])/(model['tenor']-model['bass'])))

def _confidence(f):
    return float(.38*f['s']+.22*f['r']+.17*f['peak']+.11*f['center']+
                 .12*_clip((f['fund']+41)/20))

def _admissible(notes,remove,add):
    # Check the full union of event boundaries, including staggered starts.
    others=[n for n in notes if n['part'] in LOWER and n not in remove]
    for n in add:
        a,b=n['start'],n['end']
        if b-a<.2 or a<0:return False
        coexist=[q for q in others if q['part']==n['part'] and _overlap(q,a,b)>1.e-6]
        if any(q['midi']==n['midi'] for q in coexist):return False
        for q in coexist:
            if any(o is not q and _overlap(o,max(a,q['start']),min(b,q['end']))>1.e-6
                   for o in coexist):return False
        others.append(n)
    return all(n in notes and n['part'] in LOWER for n in remove)

def _edit(notes,trace,reason,removed,added,confidence,**kwargs):
    if not _admissible(notes,removed,added):return False
    for n in removed:notes.remove(n)
    notes.extend(added)
    trace['changes'].append(dict(reason=reason,removed=removed,added=added,
                                 confidence=_s(confidence),**kwargs))
    return True

def _breaks(A,a,b):
    return [a]+list(A.grid[(A.grid>a+.40*A.beat)&(A.grid<b-.40*A.beat)])+[b]

def _transfer(A,notes,trace):
    """Look for an additional *lower* fundamental under a high bass.

    The proposed tenor must have the learned stereo balance, and the
    independent low pitch must either recur in the same four-part chord or
    be a continuation across the boundary. No extra part is presumed.
    """
    model=trace['direction']
    if not model or not model['reliable']:return
    chords=set()
    for n in A.inner:
        a,b=n['start'],n['end']
        line=tuple(sorted(q['midi'] for q in _select(A.inner,a,b)))
        if len(line)==4 and len(set(line))==4:
            chords.add(line)
    available={n['midi'] for n in A.inner if n['part']=='B'}
    for n in sorted(A.inner,key=_order):
        if n['part']!='B' or n not in notes:continue
        a,b,p=n['start'],n['end'],n['midi']
        bass=_keys(notes,a,b,'B')
        tenor=_keys(notes,a,b,'T')
        if len(bass)!=2 or len(tenor)!=1 or p!=bass[-1] or p>=tenor[0]:continue
        f=A.inspect(a,b,p)
        support=_role(model,f)
        diagnostic=dict(note=n,observed=_describe(f),tenor_similarity=_s(support),underneath=[])
        trace['role_tests'].append(diagnostic)
        if support<.64 or _confidence(f)<.51: continue
        edges=_breaks(A,a,b)
        candidates=[]
        for q in sorted(available):
            if q>=p-1 or abs(q-bass[0])<2:continue
            proven=tuple(sorted([q]+bass+tenor)) in chords
            pre=[o for o in notes if o['midi']==q and o['part']=='B' and abs(o['end']-a)<.06]
            if not (proven or pre):continue
            # A brief vowel tail is not a sustained second bass. Test
            # at least one and a half beats after the change where possible.
            intervals=[]
            for right in edges[1:]:
                if right-a<min(1.50*A.beat,.92*(b-a)):continue
                g=A.inspect(a,right,q)
                body=A.inspect(a+.40*(right-a),right,q)
                active=(_confidence(g)+.48*_confidence(body))/1.48
                if body['s']<.40 or body['r']<.25 or g['r']<.33 or g['s']<.49:continue
                if g['fund']< -39 or g['center']<.36 or g['sharp']<.85:continue
                if pre and not proven and g['drop']<3.5:continue
                merit=active+.075*(right-a)/(b-a)+.025*bool(pre)+.026*proven
                intervals.append((merit,right,active,g))
            if not intervals:continue
            merit,right,active,g=max(intervals,key=lambda z:z[0])
            diagnostic['underneath'].append(dict(pitch=int(q),end=_s(right),
                    recurring=proven,held=bool(pre),merit=_s(merit),observed=_describe(g)))
            if active<.43 or merit<.54:continue
            added=_note('B',q,pre[0]['start'] if pre else a,right)
            changed=dict(n,part='T')
            candidates.append((merit,[n]+pre,[changed,added],active,g))
        if not candidates:continue
        candidates.sort(key=lambda row:-row[0])
        if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.05:continue
        merit,removed,added,active,g=candidates[0]
        confidence=.34*support+.31*_confidence(f)+.35*active
        if confidence<.62:continue
        _edit(notes,trace,'Independent bass below a tenor-like upper tone',removed,added,
              confidence,observed=_describe(f),lower=_describe(g))

def _low_tenors(A,notes,trace):
    """Test the reciprocal hypothesis where a bass is missing. A tenor
    directly over a lower octave is not an independent bass anchor.
    """
    model=trace['direction']
    if not model or not model['reliable']:return
    observed={n['midi'] for n in A.inner if n['part']=='B'}
    for n in sorted(A.inner,key=_order):
        if n['part']!='T' or n not in notes:continue
        p,a,b=n['midi'],n['start'],n['end']
        bass,tenor=[_keys(notes,a,b,part) for part in LOWER]
        if len(bass)!=1 or len(tenor)!=2 or p!=tenor[0]:continue
        f=A.inspect(a,b,p)
        similarity=1-_role(model,f)
        previous=[o for o in notes if o['part']=='B' and abs(o['end']-a)<.08]
        following=[o for o in notes if o['part']=='B' and abs(o['start']-b)<.08]
        link=bool(previous and following and
            max(min(abs(p-o['midi']) for o in line) for line in [previous,following])<=2)
        trace['low_tenors'].append(dict(note=n,observed=_describe(f),
             bass_similarity=_s(similarity),in_bass_range=bool(p in observed),connected=link))
        if p not in observed or not link or p<bass[0] or f['shared']>.3:continue
        if similarity<.88 or _confidence(f)<.75:continue
        _edit(notes,trace,'Low tenor connecting two neighboring bass pitches',[n],
              [dict(n,part='B')],.5*similarity+.5*_confidence(f),observed=_describe(f))

def _octaves(A,notes,trace):
    """Accept an octave only if it substantially exceeds its lower source.
    Phase and panning are supporting evidence, never sufficient in isolation.
    """
    tenors={n['midi'] for n in A.inner if n['part']=='T'}
    if not tenors:return
    for n in sorted(A.inner,key=_order):
        if n['part']!='B' or n not in notes:continue
        a,b,q=n['start'],n['end'],n['midi']
        p=q+12
        if p not in tenors or b-a<.8*A.beat:continue
        occupied=[o for o in notes if _overlap(o,a,b)>.10]
        if any(o['midi']==p for o in occupied): continue
        t=_keys(notes,a,b,'T')
        if len(t)!=1 or abs(t[0]-p)<2:continue
        if any(o['part'] not in LOWER and o['midi']<p for o in occupied):continue
        f=A.inspect(a,b,p)
        g=A.inspect(a,b,q)
        if f['sharp']<3.5 or f['fund']<-30:continue
        relative=f['fund']-g['fund']
        shift=abs(f['angle']-g['angle'])
        role=_role(trace['direction'],f)
        independent=(.45*_clip((relative-6)/11)+.22*_clip(shift/.22)+
                     .16*_clip((.73-g['harmonic'][0])/.32)+.17*role)
        merit=.68*_confidence(f)+.32*independent
        diagnostic=dict(source=n,pitch=int(p),observed=_describe(f),
                        gain_db=_s(relative),tuning_offset=_s(shift),
                        lower_phase_lock=_s(g['harmonic'][0]),merit=_s(merit))
        trace['octave_tests'].append(diagnostic)
        if relative<10.5 or independent<.59 or f['s']<.63 or f['r']<.46:continue
        if merit<.69 or f['peak']<.34 or g['harmonic'][0]>.77:continue
        if f['rise']<3 and f['drop']<3:continue
        _edit(notes,trace,'Independent octave in the tenor range',[],
              [_note('T',p,a,b)],merit,observed=_describe(f),
              gain_db=_s(relative),tuning_offset=_s(shift),lower_phase_lock=_s(g['harmonic'][0]))


def _movement(A,notes,trace):
    """Find a resolved tone where one assigned tenor spans both pitches.

    The new pitch must dominate before the change. The incumbent must then
    recover independently. An existing interior note or the decay of a
    departing singer cannot trigger an extra attack.
    """
    candidates=sorted({n['midi'] for n in A.inner if n['part']=='T'})
    for n in sorted(A.inner,key=_order):
        if n['part']!='T' or n not in notes:continue
        a,b,p=n['start'],n['end'],n['midi']
        if b-a<1.78*A.beat:continue
        offers=[]
        for cut in _breaks(A,a,b)[1:-1][:3]:
            if cut-a>.66*(b-a):continue
            left=A.inspect(a,cut,p)
            end=min(cut+1.5*A.beat,b)
            right=A.inspect(cut,end,p)
            if left['s']>.68 or right['s']<.51: continue
            others=[q['midi'] for q in notes if q!=n and _overlap(q,a,cut)>.15]
            for q in candidates:
                if p==q or abs(p-q)>4 or any(abs(q-r)<2 for r in others):continue
                if any(q-r in (12,19,24) for r in others):continue
                f=A.inspect(a,cut,q)
                tail=A.inspect(cut,end,q)
                if f['sharp']<3 or f['s']<.42 or f['r']<.20:continue
                if f['fund']-left['fund']<1.8 or f['peak']<.28:continue
                if f['rise']<2 or f['fund']<-25:continue
                # Prefer the cut with the clearest exchange of dominance.
                head=f['s']-left['s']
                back=right['s']-tail['s']
                if head<.18 or back<.13 or right['s']-left['s']<.14:continue
                power_change=(f['fund']-left['fund'])+(right['fund']-tail['fund'])
                if power_change<2 or f['fund']-tail['fund']<1.5:continue
                strength=_confidence(f)
                merit=(.43*strength+.23*_clip((head+back)/.90)+
                       .14*_clip(power_change/15)+.11*_clip((f['sharp']-left['sharp'])/9)+
                       .09*_clip(f['rise']/9))
                test=dict(note=n,candidate=int(q),resolution=_s(cut),
                          initial=_describe(f),incumbent=_describe(left),
                          returning_support=_s(right['s']),departing_support=_s(tail['s']),
                          exchange_db=_s(power_change),merit=_s(merit))
                trace['motion_tests'].append(test)
                if strength<.52 or merit<.64:continue
                offers.append((merit,cut,q,test))
        if not offers:continue
        offers.sort(key=lambda z:-z[0])
        merit,cut,q,test=offers[0]
        if any(v>merit-.07 and o!=q for v,_,o,_ in offers[1:]):continue
        _edit(notes,trace,'Tenor motion before the sustained tone',[n],
              [_note('T',q,a,cut),dict(n,start=_s(cut))],merit,observed=test)

def _delayed(A,notes,trace,apply):
    """Two independent entering fundamentals may both lag a grid point.
    Keep common tones and their attacks unchanged.
    """
    times=sorted({n['start'] for n in A.inner})
    for a in times:
        rows=[n for n in notes if n['part'] in LOWER and n['start']==a
              and n['midi'] in KEYS and n['end']-a>=2.55*A.beat]
        if len(rows)<2:continue
        attacks=[]
        for n in rows:
            p=n['midi']
            if any(o['part'] in LOWER and o['midi']==p and abs(o['end']-a)<.08 for o in notes):continue
            edges=_breaks(A,a,n['end'])
            if len(edges)<4:continue
            left=A.inspect(a,edges[1],p)
            right=A.inspect(edges[1],edges[2],p)
            whole=A.inspect(edges[1],edges[-1],p)
            db=right['fund']-left['fund']
            if db<8 or left['s']>.25 or right['s']<.38 or whole['s']<.54:continue
            attacks.append((n,edges[1],dict(pitch=p,rise_db=_s(db),
                          before=_s(left['s']),after=_s(right['s']))))
        if {n['part'] for n,_,_ in attacks}!=set(LOWER):continue
        if len(set(cut for _,cut,_ in attacks))>1:continue
        if len({n['midi']%12 for n,_,_ in attacks})<2:continue
        removed=[n for n,_,_ in attacks]
        added=[dict(n,start=_s(cut)) for n,cut,_ in attacks]
        support=[v for _,_,v in attacks]
        trace['late_attacks'].append(dict(removed=removed,added=added,observed=support))
        if apply:
            _edit(notes,trace,'Two entering fundamentals rise on the following pulse',
                  removed,added,np.mean([_clip(s['rise_db']/19) for s in support]),observed=support)

def _shared_upper(A,notes,trace,apply):
    """An optional reading of an inner strand in a tenor gap.

    Seek two simultaneous upper strands with the low one in the tenor
    range. Its entire contour must connect to tenors on either side of
    the gap and have an independently audible pitch. This supports
    sharing as a possibility. It cannot demonstrate a second singer.
    """
    model=trace['direction']
    if not model or not model['reliable']:return
    tenor=[n for n in notes if n['part']=='T']
    if not tenor:return
    last=max(b for a,b in A.regions)
    nframes=int((last+1)*FPS)
    filled=np.zeros(nframes,dtype=bool)
    low=np.zeros(nframes,dtype=bool)
    for n in notes:
        if n['part']=='T':filled[_sl(n['start'],n['end'],0)]=True
        if n['part']=='B':low[_sl(n['start'],n['end'],0)]=True
    for k,l in _spans(low&~filled):
        a,b=k/FPS,l/FPS
        if not any(a>=s-.02 and b<=e+.02 for s,e in A.regions):continue
        if not 1.6*A.beat<=b-a<=7.5*A.beat:continue
        before=[n for n in tenor if abs(n['end']-a)<.06]
        after=[n for n in tenor if abs(n['start']-b)<.06]
        if not before or not after:continue
        a=max(n['end'] for n in before)
        b=min(n['start'] for n in after)
        rows=[]
        for n in sorted(notes,key=_order):
            if n['part']!='A' or n['midi'] not in KEYS:continue
            x,y,p=n['start'],n['end'],n['midi']
            if x<a-.30*A.beat or x>=b+.30*A.beat or y-x<.50*A.beat: continue
            high=sum(max(0,_overlap(q,x,y)) for q in notes if q['part']=='A'
                     and q['midi']>=p+4)
            if high<.67*(y-x):continue
            f=A.inspect(x,y,p)
            if f['s']<.40 or f['peak']<.28 or f['fund']<-24 or f['sharp']<3:continue
            if _role(model,f)<.60:continue
            if any(q['midi']==p and _overlap(q,x,y)>.10 for q in tenor):continue
            rows.append((n,f))
        if len(rows)<2:continue
        x0=rows[0][0]['start']
        if abs(x0-a)>.30*A.beat or rows[-1][0]['end']<b-.20*A.beat:continue
        if any(abs(n['end']-o['start'])>.20*A.beat or abs(n['midi']-o['midi'])>3
               for (n,_),(o,_) in zip(rows,rows[1:])):continue
        if min(abs(rows[0][0]['midi']-n['midi']) for n in before)>2:continue
        if min(abs(rows[-1][0]['midi']-n['midi']) for n in after)>3:continue
        added=[_note('T',n['midi'],max(a,n['start']),n['end']) for n,_ in rows]
        strength=np.mean([_confidence(f) for _,f in rows])
        coverage=sum(max(0,_overlap(n,a,b)) for n in added)/(b-a)
        if strength<.55 or coverage<.88:continue
        evidence=[_describe(f) for _,f in rows]
        record=dict(added=added,observed=evidence,pitch_strength=_s(strength),
                    multiplicity='Unresolved by the stereo mix')
        trace['shared_candidates'].append(record)
        if apply:
            _edit(notes,trace,'Possible tenor sharing an inner alto contour',[],
                  added,min(.60,strength*.78),observed=evidence,ambiguous=True)


def _convergence(A,notes,trace):
    """Test B/T contacts using recording-specific, matched pitch examples.

    A tenor weaving into an existing bass pitch, then leaving it, may be
    singing in unison. Require both sections to be well represented at
    this exact pitch elsewhere, plus extra level and intermediate balance.
    Keep this diagnostic separate from the optional alto/tenor reading.
    """
    model=trace['direction']
    if not model or not model['reliable']:return
    dense=[n for n in notes if n['part'] in LOWER and n['midi'] in KEYS and
           any(a<=n['start'] and n['end']<=b for a,b in A.regions)]
    pitches=set(n['midi'] for n in dense if n['part']=='B').intersection(
            n['midi'] for n in dense if n['part']=='T')
    for p in sorted(pitches):
        rows=[n for n in dense if n['midi']==p]
        for n in rows:
            a,b=n['start'],n['end']
            other='T' if n['part']=='B' else 'B'
            if len(_keys(notes,a,b,other))>=2:continue
            if any(q['part']!=n['part'] and q['midi']==p and _overlap(q,a,b)>.08
                   for q in notes):continue
            before=[q for q in dense if q['part']==other and abs(a-q['end'])<=.09
                    and abs(q['midi']-p)<=4]
            after=[q for q in dense if q['part']==other and abs(b-q['start'])<=.09
                   and abs(q['midi']-p)<=4]
            if not before or not after:continue
            controls=[]
            for label in LOWER:
                group=[]
                for q in rows:
                    if q==n or q['part']!=label:continue
                    f=A.inspect(q['start'],q['end'],p)
                    if f['s']<.64 or f['peak']<.37:continue
                    group.append((f['pan'],f['fund']))
                controls.append(group)
            if min(map(len,controls))<3:continue
            med=np.array([np.median(g,axis=0) for g in controls])
            delta=med[1,0]-med[0,0]
            if abs(delta)<.20:continue
            f=A.inspect(a,b,p)
            between=(f['pan']-med[0,0])/delta
            gain=f['fund']-max(med[:,1])
            strong=(.25<between<.75 and gain>=2.0 and f['peak']>.60 and f['s']>.73)
            diagnostic=dict(note=n,other_part=other,pitch_controls=list(map(len,controls)),
                      between_centroids=_s(between),gain_db=_s(gain),
                      independent_confirmation=False,excess_power=bool(strong))
            trace['convergence'].append(diagnostic)
            # A level increase could equally be a change of vowel or dynamics.
            # Without a resolved second entrance, don't write a duplicate.

def infer(notes,folder,*,shared=False,retime=True,width=.40):
    """Return a fresh event list and measurements, without changing the inputs.

    shared opts into the less certain audible inner alto/tenor strand.
    retime adjusts a late entrance only when both sections supply independent
    evidence. width sets the Hann window length in seconds for sensitivity checks.
    """
    folder=Path(folder)
    out=[dict(n) for n in notes]
    regions=_regions(out,folder)
    trace=dict(method='Relative harmonic power, phase coupling, register anchors and stereo balance',
               confidence='Uncalibrated acoustic or continuity support. A mix cannot establish the number of singers in true unison.',
               direction_validation='Fraction of tenor/bass anchor pairs ranked in the expected order, holding out each tested pitch. The anchors are provisional section labels.',
               power_reference='dB relative to the 90th percentile of the strongest low-register analysis bin',
               windows=regions,window_seconds=width,changes=[],role_tests=[],octave_tests=[],
               motion_tests=[],shared_candidates=[],late_attacks=[],convergence=[],low_tenors=[])
    if not regions or not any(n['part'] in LOWER for n in out):
        return out,trace
    A=_Analysis(out,folder,regions,width=width)
    trace['direction']=_direction(A)
    _transfer(A,out,trace)
    _low_tenors(A,out,trace)
    _movement(A,out,trace)
    _octaves(A,out,trace)
    _delayed(A,out,trace,retime)
    _convergence(A,out,trace)
    _shared_upper(A,out,trace,shared)
    out.sort(key=_order)
    for label in LOWER:
        group=[n for n in out if n['part']==label]
        old=[n for n in notes if n['part']==label]
        trace[label]=dict(before=len(old),after=len(group),
                          delta_seconds=_s(sum(n['end']-n['start'] for n in group)-
                                           sum(n['end']-n['start'] for n in old)))
    assert [n for n in out if n['part'] not in LOWER]==sorted(
        [n for n in notes if n['part'] not in LOWER],key=_order)
    return out,trace

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    folder=root/'v4'/'temp'
    original=_read(folder/'div_voice.json')
    revised,report=infer(original,folder)
    for suffix,data in [('.json',revised),('_trace.json',report)]:
        (root/('baritone_aa'+suffix)).write_text(
            json.dumps(data,allow_nan=False,indent=1)+'\n',encoding='utf-8')
    print(len(original),'events to',len(revised),'across',len(report['changes']),'changes')
