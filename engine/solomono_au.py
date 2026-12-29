"""Independent lead-vocal observations from a mono accompanied waveform.

The directness cue is the phase relation between simultaneous harmonics,
combined with dominance over the moving spectral background. No stereo
data or symbolic part assignments enter the detector.
"""
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d as _gf, maximum_filter1d as _mx

RATE=12000
DT=.01
NFFT=2048
H=np.arange(1,11,dtype='f')
def clip(x):
    return np.clip(x,0.,1.)

def _avg(x,s):
    return _gf(x,s/DT,mode='nearest',axis=0)

def _db(x):
    return 10*np.log10(np.maximum(x,1.e-12))

def _shift(x,j):
    return x[np.clip(np.arange(len(x))+j,0,len(x)-1)]


def _features(y,margin):
    """Fit candidate F0s, then test phase synchronization of their overtones."""
    z=fft.rfft(y,NFFT,axis=-1,workers=1)
    m=z[margin:-margin]
    n=len(m)
    p=abs(m)**2
    hz=RATE/NFFT
    f=np.arange(p.shape[1],dtype='f')*hz
    db=_db(p)
    a=np.roll(db,1,axis=1)
    b=np.roll(db,-1,axis=1)
    pk=(db>a)&(db>=b)&(f>72.)
    offset=(.5*(b-a)/np.maximum(1.e-6,2*db-a-b)).clip(-.5,.5)
    freq=f+hz*offset
    t=np.arange(n)[:,None]
    f0=[]
    for h,k in ((1,8),(2,4),(3,3)):
        high=round(h*820./hz)+1
        keep=pk[:,:high]&(freq[:,:high]>=h*82.)
        pick=np.argpartition(-p[:,:high]*keep,k,axis=1)[:,:k]
        f0.append(np.where(keep[t,pick],freq[t,pick]/h,0.))
    f0=np.column_stack(f0)
    harmonic=f0[:,:,None]*H
    loc=np.rint(harmonic/hz).astype('i')
    index=np.zeros(loc.shape,'i')
    amp=np.zeros(loc.shape,'f')
    r=t[:,:,None]
    for j in range(-3,4):
        k=(loc+j).clip(0,len(f)-1)
        s=p[r,k]*pk[r,k]
        np.copyto(index,k,where=s>amp)
        np.maximum(amp,s,out=amp)
    pf=freq[r,index]
    align=np.exp(-.5*((pf-harmonic)/(6.8+harmonic*.0037))**2)*(harmonic<RATE*.45)
    # Forward and reverse phase change cancel on a static keyboard partial.
    level=m[r,index]
    phase=level.conj()/(abs(level)+1.e-9)
    rigid=0.
    for lag in (4,7,9,12):
        x=z[margin+r-lag,index]
        y=z[margin+r+lag,index]
        norm=.5*(abs(x)**2+abs(y)**2)
        rigid+=(x*y*phase**2).real/np.maximum(norm+1.e-10,.55*amp)
    fixed=clip((.25*rigid-.20)/.74)
    # A single glottal clock predicts relative phase motion. Measure it
    # over several short baselines before averaging harmonics, so beat
    # patterns in an ensemble do not look like a single strong singer.
    lock=0.
    for lag in (-4,-2,2,4):
        prev=z[margin+r+lag,index]
        cross=prev*phase
        rot=cross/(abs(cross)+1.e-9)
        ref=rot[:,:,:1].conj()
        factor=np.cumprod(np.broadcast_to(ref,rot.shape),axis=2)
        balance=np.minimum(1.,abs(prev)/(.30*abs(level)+1.e-9))
        lock+=(rot*factor).real*balance
    coherent=clip((.25*lock-.15)/.82)
    coherent[:,:,0]=0.
    amplitude=amp*align
    total=amplitude.sum(2)+1.e-11
    # A robust fit using both low peaks and high locked partials.
    w=amplitude**.61*align*(.46+.54*coherent)/H**.39
    w[:,:,0]*=1.8
    base=(w*pf/H).sum(2)/(w.sum(2)+1.e-12)
    note=69+12*np.log2(np.maximum(1.,base)/440.)
    exact=np.exp(-.5*((pf-base[:,:,None]*H)/(2.35+.002*harmonic))**2)
    # Integrated energy and harmonicity, separately below and above
    # the first formant. Reject sub-bass and attenuate sustained strings.
    norm=NFFT/864.*1.5
    bass=(p[:,(f>=82.)&(f<820.)].sum(1)/norm)
    treble=p[:,(f>=820.)&(f<4200.)].sum(1)/norm
    total_band=bass+.95*treble+1.e-11
    high=harmonic>=820.
    ratio=clip((total-1.e-11)/total_band[:,None])
    hi=clip((amplitude*high).sum(2)/(treble[:,None]+1.e-11))
    root=amplitude[:,:,0]
    rich=(total-amplitude.max(2))/total
    ratio0=clip(root/(bass[:,None]+1.e-11))
    u=(amplitude**.60)*align
    weight=u/(u.sum(2,keepdims=True)+1.e-10)
    stationary=(weight*fixed).sum(2)
    precision=(weight*exact).sum(2)
    moving=(amplitude*(1.-fixed)).sum(2)
    upper=u[:,:,1:]
    locked=(upper*coherent[:,:,1:]).sum(2)/(upper.sum(2)+1.e-9)
    coupled=(amplitude*coherent).sum(2)/(total_band[:,None]+1.e-10)
    strength=(amplitude*high*(1.-fixed)*coherent).sum(2)
    energy=(amplitude*exact*(1.-.85*fixed)).sum(2)
    # Suppress subharmonics, allowing the first partial to be masked.
    odd=(amplitude[:,:,::2].sum(2)/total)
    third=(amplitude[:,:,2::3]).sum(2)/total
    envelope=_db(amplitude[:,:,:7])
    return dict(note=note,raw=_db(total),level=_db(energy),mov=_db(moving),
                root=_db(root),upper=_db(strength),coverage=ratio,bright=hi,purity=precision,
                independent=ratio0,locked=locked,coupled=coupled,rich=rich,fixed=stationary,
                stable=fixed[:,:,0],odd=odd,third=third,envelope=envelope,
                bass=_db(bass),treble=_db(treble),volume=_db(total_band))


def observe(folder):
    """Read choir.wav or a path directly, collapsing any input to mono."""
    folder=Path(folder)
    path=folder if folder.is_file() else folder/'choir.wav'
    try:
        rate,x=wavfile.read(path,mmap=True)
    except ValueError:
        rate,x=wavfile.read(path)
    if not len(x):
        raise ValueError('empty input')
    y=x.astype('f')
    if x.dtype.kind=='u':
        y-=float(1<<(8*x.itemsize-1))
    if y.ndim==2:
        y=y.mean(1)
    y=signal.resample_poly(y,RATE,rate)
    y/=max(float(np.max(abs(y))),1.e-8)
    margin=12
    width=864
    hop=round(DT*RATE)
    frames=np.lib.stride_tricks.sliding_window_view(
        np.pad(y,width//2+hop*margin),width)[::hop]
    window=(np.hanning(width)*4/width).astype('f')
    n=len(frames)-2*margin
    bank=dict(duration=float(len(x)/rate))
    for j in range(0,n,192):
        field=_features(frames[j:j+192+2*margin]*window,margin)
        for k,v in field.items():
            if k not in bank:bank[k]=np.empty((n,)+v.shape[1:],v.dtype)
            bank[k][j:j+len(v)]=v
    return bank

def _chamber(obs,chamber):
    """Optional temporal classifier. Only mono-computed maps are used."""
    pitch=obs['note']
    if chamber is None:
        return None
    out={}
    n=len(pitch)
    freq=np.rint(pitch).astype(int)-32
    idx=freq.clip(0,52)
    other=(freq+np.sign(pitch-idx-32.).astype(int)).clip(0,52)
    for k in ('lead','voice','instrument','multiple'):
        x=chamber[k]
        if x.ndim!=2 or x.shape[1]!=53 or abs(len(x)*4-n)>6:
            raise ValueError('mono classifier bank has incompatible dimensions')
        t=np.minimum(((np.arange(n)+2)//4)[:,None],len(x)-1)
        q=x[t,idx]
        out[k]=q+.46*np.maximum(0.,x[t,other]-q)
    return out


def _candidates(obs,chamber):
    p=obs['note']
    h=_chamber(obs,chamber)
    v=obs['volume']
    ref=max(-42.,float(np.percentile(v,85)))
    loud=clip((obs['level']-ref+19.)/14.)
    activity=clip((obs['mov']-ref+20.)/14.)
    root=clip((obs['root']-ref+21.)/17.)
    own=obs['coverage']
    concentration=clip((own-.18)/.59)
    bass=clip((obs['independent']-.20)/.57)
    resonance=clip((obs['bright']-.14)/.51)
    coherent=clip((obs['locked']-.30)/.58)
    rich=clip((obs['rich']-.019)/.18)
    broad=clip((obs['upper']-ref+28.)/19.)
    vocal=clip((obs['purity']-.69)/.28)
    rigid=clip((obs['fixed']-.24)/.50)
    background=clip((obs['stable']-.46)/.48)
    missing=clip((.17-obs['odd'])/.16)
    triples=clip((obs['third']-.51)/.43)
    low=clip((50.-p)/7.)
    high=clip((p-73.)/6.)
    # A powerful, pitched vowel can hold most of the lower spectrum,
    # or share it with accompaniment but carry the moving high formants.
    focus=np.maximum(.69*concentration+.31*bass,
                     .56*concentration+.32*resonance+.12*rich)
    intensity=.45*loud+.28*activity+.27*root
    motion=(1.-.70*rigid-.22*background)
    clean=focus**.78*intensity**.60*motion
    quality=.33*coherent+.30*vocal+.24*resonance+.13*broad
    penalties=.27*missing+.24*triples+.19*low+.18*high
    acoustic=.54*clean+.18*quality+.18*intensity+.10*root-penalties
    if h is None:
        salience=acoustic
    else:
        classifier=.61*h['lead']+.32*h['voice']-.12*h['instrument']-.19*h['multiple']
        salience=.78*acoustic+.22*classifier
    salience-=.10*clip((.36-activity)/.28)
    salience=np.where(p>0,salience,-2.)
    return dict(score=salience,acoustic=acoustic,focus=focus,quality=quality,
                intensity=intensity,motion=motion,clean=clean,ref=ref,model=h)


def _trajectory(obs,candidates):
    """Max-sum F0 path with an explicit unvoiced alternative."""
    p=obs['note']
    v=candidates['score']
    n=len(p)
    states=np.column_stack([np.zeros(n,'f'),p])
    cost=np.abs(states[1:,:,None]-states[:-1,None,:])
    penalty=np.minimum(2.3,.58*cost+.21*cost**2)
    penalty[:,0]=.82
    penalty[:,:,0]=1.10
    penalty[:,0,0]=0.
    emission=np.column_stack([np.zeros(n,'f'),(v-.486)*4.])
    best=emission[0]
    back=np.zeros(states.shape,'i')
    for i in range(1,n):
        previous=best-penalty[i-1]
        back[i]=previous.argmax(1)
        best=previous.max(1)+emission[i]
    path=np.zeros(n,'i')
    path[-1]=best.argmax()
    for i in reversed(range(1,n)):
        path[i-1]=back[i,path[i]]
    valid=path>0
    index=np.maximum(0,path-1)
    t=np.arange(n)
    def pick(x):return x[t,index]
    features={k:pick(candidates[k]) for k in ('score','acoustic','focus','quality','intensity','clean','motion')}
    features.update({k:pick(obs[k]) for k in ('note','raw','level','root','mov','upper','coverage','bright','rich','locked','coupled','independent','purity','fixed','stable','envelope')})
    if candidates['model'] is not None:
        features.update({k:pick(v) for k,v in candidates['model'].items()})
    features.update(valid=valid,ref=candidates['ref'])
    return features


def contour(observed,chamber=None):
    """Return the continuous F0 and lead-identity cues in 10 ms frames."""
    obs=observed if isinstance(observed,dict) else dict(observed)
    return _refine(obs,chamber)

def _identity(p):
    """A phrase is accepted only around convincing moving, dominant vowels."""
    alive=p['valid']
    f=p['note']
    drift=abs(_shift(f,4)-_shift(f,-4))
    smooth=clip((drift-.12)/.23)*clip((2.35-drift)/.98)*alive*_shift(alive,4)*_shift(alive,-4)
    strong=clip((p['clean']-.43)/.38)
    salient=clip((p['score']-.48)/.33)
    voice=clip((p['coverage']-.34)/.45)
    model=clip((p['lead']-.15)/.73) if 'lead' in p else .52
    precise=clip((p['purity']-.67)/.26)
    clear=clip((.45-p['fixed'])/.34)
    lock=clip((p['locked']-.26)/.50)
    local=alive*(.40*strong+.31*salient+.29*voice)*(.50+.24*model+.17*precise+.09*lock)*clear
    evidence=local*(.04+.76*smooth+.20*model)
    short=_avg(evidence,.73)
    long=_avg(evidence,1.68)
    context=clip((.63*short+.37*long-.023)/.067)*clip((_mx(short,381)-.059)/.046)
    return local,evidence,context


def _tonality(obs):
    """Estimate intonation from persistent spectral peaks and soft local scales."""
    f=obs['note'][:,:8]
    n=len(f)
    a=obs['root'][:,:8]
    v=obs['volume']
    frame=clip((v-max(-52.,float(np.percentile(v,85)))+20.)/14.)
    w=10.**((a-a.max(1,keepdims=True))/18.)*frame[:,None]*(f>0)
    steady=w*(.12+.88*obs['stable'][:,:8])
    # Smooth on a lower-rate grid to avoid large FFT-size dependent costs.
    t=np.arange(n)
    b=t//20
    c=np.arange(b[-1]+1)*20+9.5
    def smooth(x,seconds):
        y=np.bincount(b,weights=x)
        return np.interp(t,c,_gf(y,seconds/.20,mode='reflect'))
    z=np.exp(2j*np.pi*f)
    z=(z*steady).sum(1)
    q=smooth(z.real,4.)+1j*smooth(z.imag,4.)
    offset=np.angle(q)/(2*np.pi)
    clarity=abs(q)/(smooth(steady.sum(1),4.)+1.e-8)
    shift=offset*clip((clarity-.05)/.29)
    base=f-shift[:,None]
    r=np.rint(base).astype(int)
    weights=w*np.exp(-.5*((r-base)/.235)**2)
    classes=np.arange(12)
    hist=np.column_stack([smooth((weights*(r%12==k)).sum(1),8.) for k in classes])
    chroma=hist/(hist.sum(1,keepdims=True)+1.e-9)
    scales=(7*(classes[None,:]-classes[:,None]))%12<7
    support=chroma@scales.T
    odds=np.exp(23.*(support-support.max(1,keepdims=True)))
    pscale=(odds@scales)/odds.sum(1,keepdims=True)
    return shift.astype('f'),pscale.astype('f'),chroma.astype('f')


def _refine(observed,chamber):
    """Track again near reliable phrases to recover quiet and masked portions."""
    candidates=_candidates(observed,chamber)
    p=_trajectory(observed,candidates)
    local,evidence,context=_identity(p)
    # A weak, time-varying register prior helps distinguish the singer from
    # a strong octave partial or the entry of an unrelated voice.
    f=p['note']
    w=evidence*context
    base=(f*w).sum()/(w.sum()+1.e-9)
    mean=(_avg(f*w,3.)+.018*base)/(_avg(w,3.)+.018)
    variance=(_avg((f-mean)**2*w,3.)+.018*16.)/(_avg(w,3.)+.018)
    spread=np.sqrt(variance).clip(3.4,7.2)
    delta=abs(observed['note']-mean[:,None])/spread[:,None]
    candidates['score']=candidates['score']+context[:,None]*(.073-.207*clip((delta-1.60)/1.52))
    p=_trajectory(observed,candidates)
    seed,_,_=_identity(p)
    active=p['valid']
    # Smooth sustained vowels are valid within an active phrase, but on
    # their own do not establish that a lead singer is present.
    held=clip((p['coverage']-.32)/.47)
    quality=clip((p['acoustic']-.42)/.31)
    classifier=clip((p['lead']-.07)/.71) if 'lead' in p else .52
    inside=clip((p['score']-.46)/.29)
    conf=active*context*(.17+.23*inside+.20*held+.20*quality+.11*classifier+.09*seed)
    p.update(evidence=evidence,context=context,seed=seed,center=mean,spread=spread,conf=conf)
    p['tuning'],p['scale'],p['chroma']=_tonality(observed)
    p['duration']=float(observed['duration'])
    return p


def _attacks(p):
    """Articulation evidence from interruptions, renewed pressure and vowel changes."""
    conf=p['conf']
    f=p['note']-p['tuning']
    # Build a short time envelope from the selected harmonic series, not
    # broadband transients which can be unrelated to the foreground voice.
    e=10.**(.10*p['envelope'])
    power=_db(e.sum(1))
    level=_avg(np.where(p['valid'],np.maximum(p['ref']-30.,power),p['ref']-30.),.015)
    norm=e**.38
    norm/=np.sqrt((norm**2).sum(1,keepdims=True))+1.e-8
    shape=_avg(norm*conf[:,None],.019)
    shape/=np.sqrt((shape**2).sum(1,keepdims=True))+1.e-8
    def change(i,j):
        return np.sqrt(((_shift(shape,i)-_shift(shape,j))**2).sum(1))
    mismatch=change(-7,7)
    stable=.5*(change(-13,-5)+change(5,13))
    color=clip((mismatch-.10)/.46)*clip((.41-stable)/.26)*clip((change(-3,3)-.055)/.30)
    # Attack energy should be bounded by a preceding voiced segment, or
    # a fresh entry following a rest, and should not just be a rapid glide.
    dip=clip((np.minimum(_shift(level,-10),_shift(level,10))-level-2.5)/8.)
    lift=clip((_shift(level,7)-_shift(level,-3)-3.5)/11.)
    s=_avg(conf,.023)
    pre=_shift(s,-10)
    post=_shift(s,10)
    gap=clip((np.minimum(pre,post)-s-.08)/.38)
    rise=clip((_shift(s,6)-_shift(s,-4)-.09)/.46)
    sustained=clip((np.minimum(pre,post)-.11)/.38)
    weight=_avg(conf,.038)
    center=_avg(conf*f,.038)/(weight+1.e-9)
    jump=clip((abs(_shift(center,-8)-_shift(center,8))-.56)/1.65)*sustained
    repeat=clip(.47*gap+.38*dip+.16*lift+.23*rise+.48*color)*sustained
    hit=clip(.46*rise+.25*lift+.34*dip+.30*color+.24*gap)*clip(post/.44)
    return dict(repeat=repeat,hit=hit,jump=jump,color=color,dip=dip,gap=gap,lift=lift,rise=rise)


def _vocal_proof(p,strict):
    """Withhold phrases lacking a single moving, harmonically rich source.

    A pure moving tone has no substantial upper partial, and a unison group
    tends to lose phase lock as independently detuned singers beat together.
    Neither should establish the presence of a lead on its own.
    """
    power=clip((p['rich']-.004)/.028)
    lock=clip((p['locked']-.43)/.32)
    precision=clip((p['purity']-.855)/.095)
    e=p['evidence']
    proof=e*power*lock*precision
    level=_avg(proof,.73)
    support=_avg(e,1.10)+.018
    fraction=_avg(proof,1.10)/support
    # Require at least brief intervals of near-exact tuning across the
    # harmonics. Small ensembles can transiently align by chance.
    exact=proof*clip((p['purity']-.955)/.038)*clip((p['locked']-.58)/.30)
    persistent=_avg(exact,1.10)/support
    seed=(level>.031)&(fraction>.13)&(persistent>.024)
    within=_mx(seed,561 if strict else 1121)
    weight=within.astype('f')
    if strict:
        # Attenuate weak, static or isolated pitches even near sung material.
        own=clip((p['coverage']-.41)/.32)
        clear=clip((p['fixed']-.14)/.47)
        local=_avg(e,.072)
        if 'lead' in p:
            single=clip((p['lead']-.07)/.49)
        else:
            single=clip((p['locked']-.18)/.58)
        weak=1.-clip((local-.015)/.135)
        weight*=1.-weak*(.22*(1.-own)+.46*(1.-single)+.14*clear)
    return weight,proof,seed


def _pulse_positions(p,pulse,attacks,lag=.026):
    """Map the audio observations to a pulse lattice with movable boundaries."""
    g=np.asarray(pulse['grid'],float)
    if g.ndim!=1 or len(g)<2 or not np.isfinite(g).all() or np.any(np.diff(g)<=0.):
        raise ValueError('expected a strictly increasing mono pulse grid')
    if g[0]<-.5 or g[-1]>p['duration']+.5:
        raise ValueError('pulse lattice outside input')
    step=np.diff(g)
    primary=np.asarray(pulse['primary'],float)
    if primary.shape!=step.shape:
        raise ValueError('primary must have one value per subdivision')
    n=len(p['note'])
    width=np.minimum(.064,.39*np.minimum(np.r_[step[:1],step],np.r_[step,step[-1:]]))
    phase=np.linspace(-1.,1.,7)
    center=(g+lag)/DT
    pos=np.rint(center[:,None]+phase[None,:]*width[:,None]/DT).astype(int).clip(0,n)
    observed=np.arange(-10,11)
    index=np.rint(center[:-1,None]+observed[None,:]).astype(int).clip(0,n-1)
    taper=np.exp(-.5*((index-center[:-1,None])/np.minimum(5.5,.30*step[:,None]/DT))**2)
    def within(x):
        return np.max(taper*x[index],axis=1)
    onset=within(attacks['hit'])
    move=within(attacks['jump'])
    repeat=within(attacks['repeat'])
    return dict(grid=g,primary=primary,step=step,pos=pos,phase=phase,hit=onset,move=move,repeat=repeat)


def _lattice(p,o,*,key_weight=.47,cost=1.):
    """Jointly infer pulse pitch and local sung timing, admitting silence."""
    c=p['conf']
    center=p['center']
    P=np.arange(36,85)
    dist=(p['note']-p['tuning'])[:,None]-P
    like=1.36*np.exp(-.5*(dist/.78)**2)+.31*np.exp(-.5*(dist/1.80)**2)
    prior=key_weight*(p['scale'][:,P%12]-.94)
    prior-=.026*np.minimum(((P-center[:,None])/p['spread'][:,None])**2,5.)
    gap=clip((_avg(c,.063)-.049)/.32)
    benefit=(like-.51+prior)*c[:,None]
    benefit-=((.27-.23*gap)*(1.-c)+.38*(1.-p['context']))[:,None]
    # Explicit null state, followed by all possible MIDI pitches.
    sums=np.pad(np.cumsum(benefit,axis=0),((1,0),(1,0)))
    midi=np.r_[0,P]
    K=len(midi)
    x=np.abs(midi[None,:]-midi[:,None])
    across=cost*(5.6+.23*np.minimum(x,10)+.24*np.maximum(x-8,0)+1.14*(x==1))
    across[:,0]=3.25*cost
    across[0,:]=2.64*cost
    np.fill_diagonal(across,0.)
    phase=o['phase']
    pos=o['pos']
    n=len(pos)-1
    track=np.zeros((n,len(phase),K),np.int32)
    best=np.full((len(phase),K),-1.e9)
    best[:,0]=0.
    same_phase=.25*(phase[:,None]-phase[None,:])**2
    onset=clip(.19*o['primary']+.54*o['hit']+.32*o['move'])
    for i in range(n):
        switches=across*(1.-.73*onset[i])
        switches[0]=across[0]
        proposal=best[:,None,:]-switches[None,:,:]
        prev=proposal.argmax(2)
        base=proposal.max(2)-sums[pos[i]]-.69*phase[:,None]**2
        distance=pos[i+1,:,None]-pos[i,None,:]
        transition=same_phase+.88*np.maximum(0.,min(7.,.62*o['step'][i]/DT)-distance)
        paths=base[None,:,:]-transition[:,:,None]
        ix=paths.argmax(1)
        track[i]=ix*K+prev[ix,np.arange(K)[None,:]]
        best=paths.max(1)+sums[pos[i+1]]
    indices=np.empty(n+1,np.int32)
    indices[-1]=(best-.69*phase[:,None]**2).argmax()
    history=track.reshape(n,-1)
    for i in range(n-1,-1,-1):
        indices[i]=history[i,indices[i+1]]
    boundaries=pos[np.arange(n+1),indices//K]
    selected=midi[indices[1:]%K]
    return selected,boundaries


def decode(p,pulse,*,snap=1.,cost=1.,repeat=.58,key_weight=.47,lag=.026,strict=False):
    """Return V notes and a JSON-serializable diagnostic summary."""
    if not (0.<=snap<=1. and 0.<cost and 0.<=repeat<=1.):
        raise ValueError('invalid pulse decoder options')
    weight,proof,seed=_vocal_proof(p,strict)
    p=dict(p,conf=p['conf']*weight)
    att=_attacks(p)
    o=_pulse_positions(p,pulse,att,lag)
    g=o['grid']
    pitches,pos=_lattice(p,o,cost=cost,key_weight=key_weight)
    old=np.r_[0,pitches[:-1]]
    renew=(pitches==old)&(pitches>0)&((o['repeat']+.075*o['primary'])>=repeat)
    # Suppress multiple marks near one acoustic attack.
    for i in np.flatnonzero(renew):
        if i>0 and renew[i-1] and g[i]-g[i-1]<.18:
            if o['repeat'][i]>o['repeat'][i-1]:
                renew[i-1]=False
            else:
                renew[i]=False
    cuts=np.r_[np.flatnonzero((pitches!=old)|renew),len(pitches)]
    grid=np.clip(snap*g+(1.-snap)*pos*DT,0.,p['duration'])
    notes=[]
    supports=[]
    for i,j in zip(cuts[:-1],cuts[1:]):
        if pitches[i]==0 or grid[j]<=grid[i] or pos[j]<=pos[i]:
            continue
        a=slice(pos[i],pos[j])
        c=p['conf'][a]
        diff=np.abs(p['note'][a]-p['tuning'][a]-pitches[i])
        w=np.exp(-.5*(diff/1.1)**2)
        supports.append(float((c*w).mean()))
        notes.append(dict(part='V',midi=int(pitches[i]),start=float(grid[i]),end=float(grid[j])))
    conf=p['conf']
    evidence=p['evidence']
    report=dict(method='mono-harmonic-phase',classifier=bool('lead' in p),notes=len(notes),
                strict=bool(strict),harmonic_anchor_seconds=float(np.count_nonzero(proof>.12)*DT),
                source_confirmed=bool(seed.any()),
                rearticulations=int(renew.sum()),active_seconds=float(np.count_nonzero(conf>.38)*DT),
                voiced_seconds=float(sum(x['end']-x['start'] for x in notes)),
                anchor_seconds=float(np.count_nonzero(evidence>.22)*DT),
                peak_phrase_evidence=float(np.max(_avg(evidence,.73))),
                median_note_support=float(np.median(supports)) if supports else 0.,
                note_support=supports)
    return notes,report


def infer(folder,*,pulse,observed=None,chamber=None,**kwargs):
    """Independent mono lead inference.

    Supply a pulse dictionary from the mono analysis with 'grid' seconds
    and one 'primary' flag per interval. Optional classifier maps must also
    derive from that mono source. observed can cache observe(folder).
    strict=True shortens how far a verified singer anchors softer pitches.
    note_support measures acoustic agreement without probability calibration.
    In mono, a close unison duet can still sound like one lead.
    """
    if observed is None:
        observed=observe(folder)
    p=contour(observed,chamber)
    return decode(p,pulse,**kwargs)
