"""Harmonic exposure and individual note boundaries within sustained chords.

This model is trained on unaccompanied diagnostic oscillator mixtures only.
A network predicts a separate time course for each fundamental from its
harmonics, possible parent tones, fractional detuning, and stereo balance.
"""
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from functools import lru_cache

HOP=.020
# Parent evidence sampled at noncoincident harmonics of the octave and fifth.
PARTIALS=np.array([1,2,3,4,5,6,7,8,.5,1.5,2.5,3.5,1/3,2/3,4/3,5/3],dtype='f')
OFF=np.array([-.85,-.46,-.19,0,.19,.46,.85],dtype='f')
def features(sr,x,t,pitches,cents=0.):
    """Return [pitch, frame, acoustic feature] without using any event times."""
    x=np.asarray(x,dtype='f')
    if x.ndim==1:x=x[:,None]
    hz=440*np.exp2((np.asarray(pitches,dtype='f')-69+cents/100.)/12.)
    freq=hz[:,None]*PARTIALS
    # Broaden low-frequency offsets to respect the finite spectral resolution.
    w=np.maximum(15.,freq*.05776)
    spot=freq[...,None]+w[...,None]*OFF
    n=max(512,round(sr*.25))
    step=np.round(sr*np.asarray(t)).astype(int)
    f=np.clip(np.rint(spot*n/sr).astype('i'),1,n//2-1)
    def analysis(duration):
        h=round(duration*.5*sr)
        window=np.hanning(h*2).astype('f')
        window*=2/window.sum()
        ix=step[:,None]-h+np.arange(2*h)
        chosen=x[np.clip(ix,0,len(x)-1)]*window[None,:,None]
        chosen[(ix<0)|(ix>=len(x))]=0
        return rfft(chosen,n,axis=1)
    long=analysis(.244)
    short=analysis(.082)
    power=np.square(abs(long)).mean(-1)
    pick=power[:,f]
    center=pick[...,1:6]
    strength=np.max(center,axis=-1)
    scale=max(1e-12,np.max(power[:,:min(300,power.shape[1])]))
    floor=scale*1.e-8
    short_power=np.square(abs(short)).mean(-1)
    short_center=short_power[:,f[...,3]]
    # Two sidebands reveal the edge of a different, adjacent fundamental.
    left=pick[...,0];right=pick[...,-1]
    def db(a):
        return np.log(np.maximum(a,floor)/scale)
    level=db(strength)
    rapid=db(short_center)
    difference=level-np.max(level,axis=0,keepdims=True)
    peak=(level-db(np.maximum(left,right))).clip(-7,7)
    tune=(center*OFF[1:6]).sum(-1)/(center.sum(-1)+floor)
    slow=long[:,f[...,1:6]]
    p=np.square(np.abs(slow)).sum(-2)
    pan=(p[...,1]-p[...,0])/(p.sum(-1)+floor) if x.shape[1]==2 else np.zeros_like(strength)
    valid=spot[...,3]<sr*.47
    base=np.stack([level, rapid, difference, peak, tune, pan],axis=-1)
    base*=valid[None,:,:,None]
    level_env=db(np.max(short_power,axis=1))[:,None,None]
    ends=np.diff(level_env[:,0,0],prepend=level_env[:1,0,0])
    global_features=np.stack([np.broadcast_to(level_env[...,0],strength.shape[:2]),
        np.broadcast_to(ends[:,None],strength.shape[:2]),
        np.broadcast_to(np.log2(hz)[None,:],strength.shape[:2])],axis=-1)
    parts=[base.reshape(*base.shape[:2],-1),global_features]
    return np.concatenate(parts,axis=-1).transpose(1,0,2).astype('f')

@lru_cache(maxsize=2)
def _weights(path=None):
    with np.load(path or Path(__file__).with_suffix('.npz'),allow_pickle=False) as pack:
        return {k:np.ascontiguousarray(v) for k,v in pack.items()}

def infer_features(x,params):
    def sigmoid(a):
        return 1./(1.+np.exp(-np.clip(a,-25.,25.)))
    x=np.clip((x-params['mean'])/params['std'],-5,5)
    y=x@params['w0'][0]+params['b0']
    y*=sigmoid(y)
    for k,d in enumerate(params['stride'],1):
        w=params[f'w{k}']
        r=len(w)//2
        u=np.broadcast_to(params[f'b{k}'],y.shape).copy()
        for dt,f in zip(range(-r,r+1),w):
            lag=dt*d
            if lag>=len(y[0]) or lag<=-len(y[0]):continue
            if lag>0:u[:,:-lag]+=y[:,lag:]@f
            elif lag<0:u[:,-lag:]+=y[:,:lag]@f
            else:u+=y@f
        y=.72*y+u*sigmoid(u)
    out=y@params['endw']+params['endb']
    out[...,:4]=sigmoid(out[...,:4])
    return out

def candidate_pitches(chord,old):
    import sonority_s as son
    h=son._evidence(chord)
    prev=son._calibrate(chord,h)
    # Include weak harmonic candidates that were not the strongest in a gate.
    support=(h[:,2]>.018)&(h[:,20]>-.75)&((h[:,0]>.014)|(prev>.02))
    options=np.where(support,prev*(.45+.55*h[:,0]),-1)
    new={int(son._NOTES[i]) for i in np.argsort(-options)[:16] if options[i]>.002}
    return sorted(new.union(old)),prev

def peaks(q,t,mask):
    pos=np.argmax(q*mask,axis=1)
    lo=np.arange(len(q))
    scores=q[lo,pos]
    j=(pos[:,None]+np.arange(-2,3)).clip(0,len(t)-1)
    shape=q[lo[:,None],j]**2
    at=(shape*t[j]).sum(1)/(shape.sum(1)+1.e-9)
    return at,scores

def inspect_chord(sr,x,gate,old,path=None):
    import sonority_s as son
    a,b=gate
    z=son._spectrum(sr,x,a,b)
    midis,previous=candidate_pitches(z,old)
    if not midis:return []
    t=np.arange(a-.24,b+.24,HOP)
    X=features(sr,x,t,midis,z.cents)
    state=infer_features(X,_weights(path))
    present,level,atk,off,direction=state.transpose(2,0,1)
    ka=(t>=a-.16)&(t<=b-.16)
    kb=(t>=a+.16)&(t<=b+.15)
    # A brief brightening in the parent is a poor onset if the candidate
    # becomes active only later. Check before and after every candidate edge.
    from scipy.ndimage import uniform_filter1d
    smooth=uniform_filter1d(level,7,axis=1,mode='nearest')
    after=smooth[:,(np.arange(len(t))+5).clip(0,len(t)-1)]
    before=smooth[:,(np.arange(len(t))-5).clip(0,len(t)-1)]
    attack_vote=atk*(.45+.55*np.clip(after-before,0,1))
    release_vote=off*(.55+.45*np.clip(before-after,0,1))
    rising,_=peaks(attack_vote,t,ka)
    falling,_=peaks(release_vote,t,kb)
    ix=np.arange(len(midis))
    startp=atk[ix,np.argmax(attack_vote*ka,axis=1)]
    endp=off[ix,np.argmax(release_vote*kb,axis=1)]
    inside=(t>a+.04)&(t<b-.04)
    weight=present*level**2*inside
    pan=(weight*direction).sum(1)/(weight.sum(1)+.001)
    center=present[:,inside].mean(1)
    loud=np.percentile(level[:,inside],84,axis=1)
    score=.45*center+.34*loud+.15*startp+.06*endp
    out=[]
    for i,m in enumerate(midis):
        if not np.isfinite(rising[i]) or not np.isfinite(falling[i]):continue
        r=dict(midi=m,start=round(float(max(0,rising[i])),4),
               end=round(float(min(len(x)/sr,falling[i])),4),
               startp=round(float(startp[i]),4),endp=round(float(endp[i]),4),
               pan=round(float(pan[i]),4),present=round(float(center[i]),4),
               active=round(float(loud[i]),4),support=round(float(score[i]),4),
               acoustic=round(float(previous[m-son._MIN]),4),old=int(m in old))
        # If this candidate is an integer multiple of a strong lower
        # pitch, look for energy beyond the local parent spectral slope.
        for order in (2,3):
            parent=m-int(round(12*np.log2(order)))
            if parent not in old or r['support']>.52:continue
            hz=son._hz(parent+z.cents/100.)
            h=np.arange(1,order*5+2)
            amp=z.band(hz*h,.013)
            level_db=10*np.log10((amp**2).mean(-1)+1.e-10)
            contrast=level_db[1:-1]-(level_db[:-2]+level_db[2:])*.5
            r['parent']=int(parent)
            r['contrast_db']=round(float(np.median(contrast[order-2::order])),2)
            break
        out.append(r)
    return out

def _pick(probes,old):
    chosen=[]
    by_pitch={u['midi']:u for u in probes}
    for n in probes:
        m=n['midi']
        if m in old:
            # Only reject when both the sustained state and the boundaries
            # lack support. A masked entrance alone is not a veto.
            if n['support']<.12 and max(n['startp'],n['endp'])<.29:continue
            if n.get('parent') is not None:
                witness=by_pitch.get(n['parent'],{})
                if (n['support']<.38 and n['active']<.45 and n['contrast_db']<2.35
                    and witness.get('support',0)>.78 and abs(witness['pan']-n['pan'])<.25):
                    continue
            chosen.append(n)
        elif n['support']>.82 and n['startp']>.64 and n['acoustic']>.66:
            chosen.append(n)
    return sorted(sorted(chosen,key=lambda n:n['support']+.42*n['old']+.26*n['acoustic'],reverse=True)[:8],key=lambda n:n['midi'])

def _measure(sr,x,a,b,probes,original,stereo):
    import sonority_s as son
    old={e['midi'] for e in original}
    picked=_pick(probes,old)
    if not picked:return []
    z=son._spectrum(sr,x,a,b)
    tracks=son._tracks(sr,x,z,[n['midi'] for n in picked])
    for p,n in zip(picked,tracks):
        m=p['midi']
        oldrows=[e for e in original if e['midi']==m]
        n['old']=oldrows
        if oldrows:n.update(start=min(e['start'] for e in oldrows),end=max(e['end'] for e in oldrows))
        lo,hi=n['start'],n['end']
        if p['startp']>.20 and a-.13<=p['start']<b-.135:
            # Keep a weak local timing vote for the spectral front-end if
            # it saw the same transition independently.
            delta=n['start']-p['start']
            n['start']=p['start']+.16*delta*np.exp(-.5*(delta/.083)**2)
        if p['endp']>.39 and a+.15<p['end']<=b+.14 and p['end']>n['start']+.13:
            n['end']=p['end']
        if n['end']-n['start']<.12:
            n['start'],n['end']=lo,hi
        n['source']=p['pan']
        n['position']=0.
        n['occluded']=any(m-d in old for d in (12,19,24))
        if stereo:
            coarse=-np.tanh(n['pan']*np.log(10.)/10.)
            blend=np.clip(.17+.25*n['pan_spread'],.24,.50)
            n['position']=float(blend*p['pan']+(1.-blend)*coarse)
    return tracks

def _label(groups):
    """Fit location profiles after register-constrained initialization.
    Quantify second soprano position separately when anchors permit.
    """
    import sonority_s as son
    baseline=son._infer_roles(groups)
    if len([g for g in groups if len(g)>=4])<2:return baseline,{}
    all_pan=[p['position'] for g in groups for p in g]
    if np.std(all_pan)<.12:return baseline,dict(stereo=False)
    key=[0,1,2,3,4]
    role={r:i for i,r in enumerate(son._ROLES)}
    assigned=[[[n['part'] for n in v['old']] if v['old'] else b for v,b in zip(group,base)] for group,base in zip(groups,baseline)]
    initial=assigned
    for _ in range(5):
        loc=np.zeros(5);quant=np.zeros(5);scale=np.full(5,.26)
        for i in range(5):
            samples=[v['position'] for group,labels in zip(groups,assigned) for v,r in zip(group,labels)
                     if len(r)==1 and key[role[r[0]]]==i]
            if samples:
                loc[i]=np.median(samples)
                quant[i]=min(len(samples)/4.,1.)
                scale[i]=np.clip(.07+1.23*np.median(abs(np.asarray(samples)-loc[i])),.115,.26)
        # A second soprano desk can be between the principal and the
        # altos. With few anchors its position remains uncertain.
        if quant[3]<.75:
            loc[3]=quant[3]*loc[3]+(1.-quant[3])*(loc[4]+loc[2])*.5
            scale[3]=max(scale[3],.19)
            quant[3]=.65*quant[3]+.35*min(quant[2],quant[4])
        result=[]
        for group,base in zip(groups,initial):
            if any(len(b)!=1 for b in base) or len(group)<4:
                result.append(base);continue
            known=np.array([role[b[0]] for b in base])
            p=np.array([v['position'] for v in group])
            m=np.array([v['midi'] for v in group])
            candidates=son._LAYOUTS[len(group)]
            tags=np.stack([v[0] for v in candidates])
            k=np.array(key)[tags]
            count=np.stack([v[1] for v in candidates])
            # Sharing a position is weak evidence. Large distances in a
            # stable recording are stronger evidence against an assignment.
            err=(p[None,:]-loc[k])/scale[k]
            acoustic_reliability=np.array([.61 if v['occluded'] else 1. for v in group])
            costs=(acoustic_reliability*quant[k]*np.minimum(5.,1.55*np.log1p(.70*err**2))).sum(1)
            costs+=np.dot((count==0),[3.,3.,3.,0.,3.4])
            costs+=np.dot((count==2),[.21,.2,.2,0.,0.])+.26*count[:,3]
            costs+=2.8*count[:,3]*(1-count[:,4])
            center=son._CENTRES[tags]
            delta=m[None,:]-center
            shift=np.clip(.55*np.median(delta,axis=1),-2.8,2.8)
            costs+=.47*np.sum(((delta-shift[:,None])/son._WIDTH[tags])**2,axis=1)
            costs+=.52*np.sum(np.maximum(0,np.maximum(son._LIMITS[tags,0]-m[None,:],m[None,:]-son._LIMITS[tags,1]))**2,axis=1)
            costs+=.49*(known!=tags).sum(1)
            candidates2=tags[np.argmin(costs)]
            if np.any(np.diff(known)<0):candidates2=known
            result.append([[son._ROLES[j]] for j in candidates2])
        if assigned==result:break
        assigned=result
    return assigned,dict(stereo=True,positions=[round(float(s),3) for s in loc])

def infer(events,folder,route=None,*,path=None,weights=None):
    """Return clean events and a JSON-compatible diagnostic object.
    This specialist expects isolated sonorities identified by stationary.route.
    """
    import sonority_s as son
    if route and route.get('mode')!='separated':return events,dict(reason='connected')
    file=Path(path) if path else Path(folder)/'choir.wav'
    sr,x=son._read(file)
    stats=route.get('gates') if route else None
    if stats is None:stats=son.sonority_profile(file)
    stereo=bool(x.shape[1]>1 and np.std(x[:,1]-x[:,0])>.01*np.std(x[:,0]))
    trace=[];groups=[];retained=set()
    for gate in stats:
        a,b=gate['start'],gate['end']
        if not gate['tonal'] or gate['stability']<.84 or b-a<.37 or b-a>6.:continue
        ids=[j for j,n in enumerate(events) if j not in retained and a<=.5*(n['start']+n['end'])<=b]
        original=[events[j] for j in ids]
        if not original:continue
        if len({(n['part'],n['midi']) for n in original})!=len(original):continue
        probes=inspect_chord(sr,x,(a,b),[n['midi'] for n in original],weights)
        tracks=_measure(sr,x,a,b,probes,original,stereo)
        if not tracks:continue
        groups.append(tracks)
        logs=[dict(p,keep=any(u['midi']==p['midi'] for u in tracks)) for p in probes if p['old'] or p['support']>.6]
        trace.append(dict(start=a,end=b,evidence=logs))
        retained.update(ids)
    if not groups:return events,dict(reason='no suitable chords')
    labels,layout=_label(groups)
    revised=[dict(n) for j,n in enumerate(events) if j not in retained]
    for g,roles in zip(groups,labels):
        for n,r in zip(g,roles):
            for p in r:
                revised.append(dict(part=p,midi=n['midi'],start=round(float(n['start']),4),end=round(float(n['end']),4)))
    revised.sort(key=lambda n:n['start'])
    return revised,dict(layout=layout,groups=trace,
        limitation='Support is an uncalibrated oscillator-model score. A common pitch alone does not establish the number of simultaneous singers.')
