"""Source-aware local alignment of transposed vocal phrases.

Every comparison is within the recording being processed. A path must
explain a sequence of pitch changes, survive lag and alternate-key
controls, and have agreement in the wider acoustic field. Only then is
it used to reinforce a pitch with independent local acoustic evidence.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, maximum_filter

DT=.04
_KEYS=('lead','choir')
_BANK=('E','F')
_OFFSETS=np.array([-12,0,12])

def _clip(x):
    return np.clip(x,0.,1.)

def _sample(x,t):
    """Interpolate the first axis using fractional frame indices."""
    t=np.clip(t,0,len(x)-1)
    l=t.astype(int)
    r=np.minimum(l+1,len(x)-1)
    f=(t-l).astype('f').reshape(t.shape + (1,)*(x.ndim-1))
    return x[l]+f*(x[r]-x[l])

def _smooth(x,sigma):
    return gaussian_filter1d(x,sigma,axis=0,mode='nearest',truncate=3.)

def _normalize(x,floor=.025):
    return (x/np.maximum(floor,np.linalg.norm(x,axis=1,keepdims=True))).astype('f')

def _chroma(x):
    n,p=x.shape
    return np.pad(x,((0,0),(0,-p%12))).reshape(n,-1,12).max(1)

def _transpose(x,shift):
    """Pitch translation without wrapping either end of the register."""
    if shift==0:
        return x
    y=np.zeros_like(x)
    if shift>0:
        y[:,shift:]=x[:,:-shift]
    else:
        y[:,:shift]=x[:,-shift:]
    return y

def _inputs(s,d,q,p):
    import voices_ae as ae
    l,c=ae._source_gates(d,s)
    E=_clip(ae._pitch(d,s,True))
    F=ae._pitch(d,s,False)
    direct=_clip((s['lead']-.5)/.4)*d['lead_mix'][:,None]
    # Deliberately use the dictionary's local estimate, before recurrence.
    observed=q['local']+.075*(q['root']-.46)-.096*q['fixed']-.10*direct
    F=_clip(.62*F+.38*observed)
    dt=np.arange(len(E))*DT
    units=(p['grid'][:-1]+p['grid'][1:])*.5
    def activity(key,v):
        r=np.interp(dt,units,p[key])
        return _clip(.51*r+.49*v).astype('f')
    return [(E,activity('lead',l)),(F,activity('choir',c))]

def _feature(z,activity,p,key,raw):
    """A unit is a quarter of the local beat, even as the tempo changes."""
    grid=p['grid']
    step=np.diff(grid)
    b=grid[:-1]+.56*step
    t=grid[:-1,None]+step[:,None]*np.linspace(.24,.88,4)
    x=_sample(z,t/DT).mean(1)
    a=_sample(activity,t/DT).mean(1)
    r=_clip((x-.28)/.66)**(2.7 if key=='lead' else 1.8)
    if key=='lead':
        r*=_clip(1.-(x.max(1,keepdims=True)-x)/.4)
    g=_clip((x.max(1)-.36)/.35)*_clip((a-.12)/.53)
    pitch=_normalize(r)
    chroma=_normalize(_chroma(pitch))
    before=np.concatenate([np.repeat(pitch[:1],2,0),pitch])[:-2]
    delta=np.maximum(0.,pitch-before)
    change=np.minimum(1.,np.linalg.norm(delta,axis=1))
    shift=_normalize(_chroma(delta),.27)
    attack=p[key+'_attack'].astype('f')
    # Contrast each candidate onset with the level and articulation in
    # its local context. Slow reverberant music has smaller flux peaks.
    strength=p[key+'_raw'].astype('f')
    mu=_smooth(strength,7.)
    sd=np.sqrt(np.maximum(0.,_smooth((strength-mu)**2,7.)))
    contrast=_clip((strength-mu+.15*sd)/(.088+1.40*sd))
    turn=np.linalg.norm(np.maximum(0.,np.diff(pitch,axis=0,prepend=pitch[:1])),axis=1)
    norm=g*_clip(.68*contrast+.45*turn)
    renewal=np.maximum(attack,.84*norm)
    time=p[key+'_observed']
    frame=np.arange(len(z))*DT
    nearest=np.searchsorted(grid[:-1],frame)
    candidates=np.clip(nearest[:,None]+np.arange(-2,2),0,len(b)-1)
    distance=(frame[:,None]-time[candidates])/step[candidates]
    curve=(np.exp(-.5*(distance/.235)**2)*renewal[candidates]).max(1)
    frame_step=np.interp(frame,b,step)
    return dict(key=key,t=b,pitch=pitch,chroma=chroma,g=g.astype('f'),
                change=change.astype('f'),shift=shift,attack=attack,
                raw=raw,z=z.astype('f'),activity=activity.astype('f'),
                onset=curve.astype('f'),renewal=renewal,step=frame_step)

def _sim(a,b,i,j,shift,cross):
    """Rows at A, columns at B. Positive shifts raise A to B."""
    x=a['chroma'][i]@np.roll(b['chroma'][j],-shift,axis=1).T
    d=a['shift'][i]@np.roll(b['shift'][j],-shift,axis=1).T
    move=np.minimum(a['change'][i,None],b['change'][None,j])
    active=np.minimum(a['g'][i,None],b['g'][None,j])
    near=np.abs(a['attack'][i,None]-b['attack'][None,j])
    both=np.minimum(a['attack'][i,None],b['attack'][None,j])
    if cross:
        # Measure containment of a solo line in a polyphonic chord.
        # Penalizing all extra voices would rule out the case of interest.
        xa=a['pitch'][i]**.91
        xb=b['pitch'][j]**.72
        xa/=np.maximum(.35,xa.sum(1,keepdims=True))
        xb/=np.maximum(.22,xb.max(1,keepdims=True))
        register=xa@_transpose(xb,-shift).T
        score=.72*register+.28*x-.39+.19*move*(d-.30)+.055*(both-near)
        score=score*active-.066*(1.-active)
    else:
        score=x-.523+.23*move*(d-.48)+.095*(both-near)
        score=score*active-.12*(1.-active)
    return score.astype('f')

def _align(s,penalty,threshold=3.6):
    """Local subsequence warping, allowing 1:2 and 2:1 steps."""
    m,n=s.shape
    h=np.zeros((m+2,n+2),'f')
    for i in range(2,m+2):
        prev=h[i-1,1:-1]
        via=np.maximum(h[i-1,:-2],h[i-2,1:-1])-penalty
        h[i,2:]=np.maximum(0,s[i-2]+np.maximum(via,prev))
    y=h[2:,2:]
    peaks=(y>threshold)&(maximum_filter(y,(7,7))==y)
    rows,cols=np.nonzero(peaks)
    used=np.zeros_like(y,bool)
    offsets=np.arange(-4,5)
    for k in np.argsort(y[rows,cols])[::-1]:
        i,j=rows[k],cols[k]
        if used[i,j]:
            continue
        path=[]
        while i>=0 and j>=0 and y[i,j]>0 and not used[i,j]:
            path.append((i,j))
            straight=h[i+1,j+1]
            left=h[i+1,j]-penalty
            up=h[i,j+1]-penalty
            i-=1+int(up>straight and up>left)
            j-=1+int(left>straight and left>=up)
        if len(path)<12:
            continue
        ii,jj=np.array(path[::-1]).T
        used[ii[:,None],(jj[:,None]+offsets).clip(0,n-1)]=True
        used[(ii[:,None]+offsets).clip(0,m-1),jj[:,None]]=True
        skips=ii[-1]-ii[0]+jj[-1]-jj[0]-2*(len(ii)-1)
        value=float(s[ii,jj].sum()-penalty*skips)
        if value>=threshold:
            yield ii,jj,value

def _windows(n,limit=1760,overlap=352):
    """Bound peak memory for longer recordings."""
    start=0
    while start<n:
        end=min(n,start+limit)
        yield slice(start,end)
        if end==n:
            break
        start=end-overlap

def _pairs(a,b):
    cross=a is not b
    n=len(a['t'])
    for i in _windows(n):
        if (a['g'][i]>.45).sum()<13:
            continue
        for j in _windows(n):
            if (b['g'][j]>.45).sum()<13 or (not cross and j.start<i.start):
                continue
            distance=np.arange(j.start,j.stop)[None,:]-np.arange(i.start,i.stop)[:,None]
            forbid=(abs(distance) if cross else distance)<20
            for shift in range(-17,18) if cross else range(-6,6):
                s=_sim(a,b,i,j,shift,cross)
                s[forbid]=-2.
                for u,v,value in _align(s,.55 if cross else .39):
                    if not np.any(forbid[u,v]):
                        yield u+i.start,v+j.start,shift,value

def _context(a,b,u,v,shift):
    """Independent check of the wider field and the adjoining phrase.

    Very brief melodic matches occur by chance. A continuation in the
    broader mixture outside both path endpoints is independent evidence
    for joining a short solo to the same surrounding ensemble passage.
    """
    x=a['raw']
    y=np.roll(b['raw'],-shift,1)
    def correlation(i,j):
        left=x[i]-x[i].mean(0)
        right=y[j]-y[j].mean(0)
        return float(np.sum(left*right)/np.sqrt(1.e-7+np.sum(left*left)*np.sum(right*right)))
    stability=np.median([correlation(i,j) for i,j in zip(np.array_split(u,3),np.array_split(v,3))])
    flank=0.
    if len(u)<52:
        for start,k in ((0,-1),(-1,1)):
            steps=k*np.arange(1,29)
            i,j=u[start]+steps,v[start]+steps
            valid=(i>=0)&(i<len(x))&(j>=0)&(j<len(y))
            valid&=((i<v[0])|(i>v[-1]))&((j<u[0])|(j>u[-1]))
            if valid.sum()>=16:
                flank=max(flank,correlation(i[valid],j[valid]))
    return stability,flank

def _judge(a,b,u,v,shift,value):
    """Disqualify static and low-information local maxima."""
    cross=a is not b
    if len(u)<22 or min(u[-1],v[-1])>=max(u[0],v[0]):
        return None
    w=np.minimum(a['g'][u],b['g'][v])[:,None]
    weight=float(w.sum())
    if weight<9.:
        return None
    def center(x):
        return np.sqrt(w)*(x-(x*w).sum(0)/weight)
    def cov(x,y):
        return np.sum(x*y)/np.sqrt(1.e-7+(x*x).sum()*(y*y).sum())
    x=a['chroma'][u]
    y=np.roll(b['chroma'][v],-shift,1)
    xx,yy=center(x),center(y)
    agreement=float(cov(xx,yy))
    mass=float((xx*yy).sum())
    if agreement<.36 or mass<3.6:
        return None
    # An endlessly repeated two-chord vamp is essentially rank one.
    # Require agreement in independent directions of musical movement.
    s=np.linalg.svd(xx.T@yy,compute_uv=False)
    diverse=1.-s[0]/max(1.e-6,s.sum())
    third=float(np.sort(np.sum(x*y*w,0))[-3])
    if diverse<.17 or third<.65:
        return None
    lag=np.mean([cov(xx,center(np.roll(y,k,0))) for k in (-8,-6,-4,-2,2,4,6,8)])
    key=max(cov(xx,np.roll(yy,k,1)) for k in range(1,12))
    separation=agreement-max(lag,key)
    if separation<.13:
        return None
    raw=cov(center(a['raw'][u]),center(np.roll(b['raw'][v],-shift,1)))
    attack=cov(center(a['attack'][u,None]),center(b['attack'][v,None]))
    # Recover octave displacement by agreement of changes in absolute
    # pitch. A chroma-only score cannot disambiguate an octave transfer.
    base=(shift+6)%12-6
    offsets=_OFFSETS+base
    r,c=center(a['pitch'][u]),center(b['pitch'][v])
    reg=np.array([cov(r,_transpose(c,-k)) for k in offsets])
    best=int(np.argmax(reg))
    if cross and offsets[best]!=shift:
        return None
    confidence=(_clip((agreement-.32)/.23)*_clip((mass-2.8)/4.8)*
                _clip((diverse-.15)/.26)*_clip((third-.55)/2.0)*
                _clip((separation-.085)/.23))
    confidence*=.45*_clip((raw+.015)/.54)+.27*_clip((attack+.035)/.54)+.28*_clip((reg.max()-.10)/.44)
    stability,flank=_context(a,b,u,v,shift)
    length=_clip((len(u)-26)/22)
    extension=_clip((len(u)-16)/13)*_clip((flank-.21)/.26)
    confidence*=_clip(length+extension)*_clip((stability+.02)/.26)
    if confidence<.39:
        return None
    return dict(score=value,confidence=confidence,agreement=agreement,
                raw=raw,attack=attack,lag=lag,key=key,shift=int(offsets[best]),
                offsets=offsets,register=reg,u=u,v=v,a=a,b=b)

def _transfer(a,b,u,v,offsets,reg,confidence,out,prefix):
    """Warp donor evidence in pulse time and recheck it at the receiver."""
    t=a['t'][u]
    donor=b['t'][v]
    first=max(0,int(np.ceil((t[0]-.5*(t[1]-t[0]))/DT)))
    last=min(len(a['z']),int(np.ceil((t[-1]+.5*(t[-1]-t[-2]))/DT)))
    frames=np.arange(first,last)
    if not len(frames):
        return
    # Smooth only the residual clock drift, so straight paths stay straight.
    slope=(donor[-1]-donor[0])/(t[-1]-t[0])
    residual=donor-slope*t
    loc=frames*DT
    warp=slope*loc+np.interp(loc,t,_smooth(residual,.92))
    recv=a['z'][frames]
    give=_sample(b['z'],warp/DT)
    gate=_clip((_sample(b['activity'],warp/DT)-.11)/.43)
    gate*=_clip((a['activity'][frames]-.095)/.31)
    if b['key']=='lead':
        give=give*_clip(1.-(give.max(1,keepdims=True)-give)/.29)
    if a['key']=='lead':
        recv=recv*_clip(1.-(recv.max(1,keepdims=True)-recv)/.48)
    donor_strength=_clip((give-.28)/.58)
    local_strength=_clip((recv-.145)/.30)
    # Local pitch-class agreement can fluctuate briefly in a valid path.
    # Decay through breaks and hold through one weak syllable.
    cc=np.sum(a['chroma'][u]*np.roll(b['chroma'][v],-int(offsets[1]),1),1)
    shape=np.interp(loc,t,_smooth(cc,2.4))
    gate=gate*confidence*_clip((shape-.135)/.465)
    local=_normalize(_clip((recv-.26)/.52)**1.55)
    remote=_normalize(donor_strength**1.55)
    local_reg=np.stack([np.sum(local*_transpose(remote,-int(k)),1) for k in offsets],1)
    affinity=.57*_smooth(local_reg,.53/DT)+.43*reg[None,:]
    relative=affinity-np.max(affinity,axis=1,keepdims=True)
    support=np.zeros_like(recv)
    for j,k in enumerate(offsets):
        octave=_clip(1.+relative[:,j]/.39)*_clip((affinity[:,j]+.025)/.37)
        warped=_transpose(donor_strength,-int(k))
        support=np.maximum(support,warped*octave[:,None])
    support=local_strength*support*gate[:,None]
    out[prefix][frames]=np.maximum(out[prefix][frames],support)
    key=prefix+'_match'
    out[key][frames]=np.maximum(out[key][frames],gate)
    # Donor attacks are informative only when the receiving voice has
    # some local renewal evidence. A hold cannot be cut by a copy alone.
    warp_atk=_sample(b['onset'],warp/DT)
    nearby=maximum_filter1d(a['onset'],5)[frames]
    shared=gate*warp_atk*_clip((nearby-.045)/.43)
    key=prefix+'_attack'
    out[key][frames]=np.maximum(out[key][frames],shared)

def _analyze(inputs,raw,p):
    unit_times=p['grid'][:-1]+.56*np.diff(p['grid'])
    measured=_normalize(_chroma(_sample(raw,unit_times/DT)))
    f=[_feature(*x,p,key,measured) for x,key in zip(inputs,_KEYS)]
    out={}
    for a,prefix in zip(f,_BANK):
        out[prefix]=np.zeros_like(a['z'])
        out[prefix+'_local']=a['z']
        out[prefix+'_match']=np.zeros(len(a['z']),'f')
        out[prefix+'_attack']=np.zeros(len(a['z']),'f')
        out[prefix+'_local_attack']=a['onset']
        out[a['key']+'_local_attack']=a['renewal']
    paths=[]
    for i,j in ((0,0),(0,1),(1,1)):
        a,b=f[i],f[j]
        candidates=[]
        for proposal in _pairs(a,b):
            rec=_judge(a,b,*proposal)
            if rec is not None:
                candidates.append(rec)
        accepted=[]
        for rec in sorted(candidates,key=lambda r:r['confidence']*r['score'],reverse=True):
            u,v=rec['u'],rec['v']
            # Duplicate detections can arise from overlapping processing
            # blocks or from multiple similar endpoints on a long phrase.
            if any(np.mean((u>=x[0])&(u<=x[-1])&(abs(v-np.interp(u,x,y))<4))>.67
                   for x,y in accepted):
                continue
            accepted.append((u,v))
            off,r,c=rec['offsets'],rec['register'],rec['confidence']
            _transfer(a,b,u,v,off,r,c,out,_BANK[i])
            _transfer(b,a,v,u,-off[::-1],r[::-1],c,out,_BANK[j])
            paths.append([i,j,*a['t'][u[[0,-1]]],*b['t'][v[[0,-1]]],rec['shift'],c,
                          rec['agreement'],rec['raw'],rec['attack'],rec['lag'],rec['key'],len(u)])
    out['paths']=np.asarray(paths,dtype='f').reshape(-1,14)
    out['grid']=p['grid']
    for a,prefix in zip(f,_BANK):
        aligned=maximum_filter1d(out[prefix+'_attack'],3)
        out[a['key']+'_attack']=_sample(aligned,p[a['key']+'_observed']/DT)
    return out

def analyze(folder,source=None,voice=None,dictionary=None,pulse=None):
    """Return bounded recurrence evidence on the existing acoustic grid.

    E and F are recurrence-only support for lead and ensemble (N by 53,
    MIDI 32 to 84 every 40 ms). Zero is no supporting match. E_local and
    F_local are the local pitch estimates before recurrence and gating.
    X_match is the path confidence at that frame. X_attack is a warped,
    locally corroborated onset cue. X_local_attack is the local onset cue.
    The lead_attack and choir_attack fields sample aligned onset cues on
    pulse_ag's quarter-beat units. *_local_attack gives local unit cues.
    Rows in paths give role A/B (0 lead, 1 ensemble), A start and end in
    seconds, B start and end, semitones A to B, confidence, centered
    chroma correlation, mixture and attack correlation, time and key
    control correlation, and the number of paired units.
    """
    if source is None:
        import sources_ad
        source=sources_ad.analyze(folder)
    if voice is None:
        import voices_ae
        voice=voices_ae.analyze(folder)
    if dictionary is None:
        import dictionary_ad
        dictionary=dictionary_ad.analyze(folder,source=source)
    if pulse is None:
        import pulse_ag
        pulse=pulse_ag.analyze(folder,source=source,voice=voice,dictionary=dictionary)
    return _analyze(_inputs(source,voice,dictionary,pulse),voice['raw'],pulse)
