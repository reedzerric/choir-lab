"""Waveform-derived vocal activity and articulation on a flexible pulse.

The grid is independent of note names. It divides the local pulse into
four small units. Vocal activity, first attacks, rearticulation, and
holds are then estimated separately on close and ensemble signals.
"""
from pathlib import Path
import numpy as np
from scipy import signal, fft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from scipy.linalg import solveh_banded
import rhythms_af as af

HZ=af.HZ
_clip=af._clip
_shift=af._shift
_db=af._db
_smooth=af._smooth

def _project(x,n):
    """Interpolate a physical observation, not symbolic events."""
    f=np.arange(n)*.25
    t=np.arange(len(x))
    return np.interp(f,t,x)

def _field(folder):
    """Local stereo covariance, harmonic texture and transient-sensitive bands."""
    rate,y=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    if not len(y):
        raise ValueError('empty recording')
    sr=16000
    y=signal.resample_poly(y.astype('f'),sr,rate,axis=0)
    y/=max(float(abs(y).max()),1.e-7)
    if y.ndim==1:
        y=y[:,None]
    mono=y.shape[1]==1 or np.std(y[:,0]-y[:,-1])<.002*np.std(y[:,0])+1.e-9
    width=1280
    nfft=1280
    f=fft.rfftfreq(nfft,1/sr)
    edges=np.r_[np.arange(58,465,37.5),np.geomspace(480,4200,23),4850,5550,6500,7970]
    idx=np.unique(np.searchsorted(f,edges))
    freq=.5*(f[idx[:-1]]+f[idx[1:]])
    frames=np.lib.stride_tricks.sliding_window_view(
        np.pad(y,((width//2,width//2),(0,0))),width,axis=0)[::sr//HZ]
    win=np.hanning(width).astype('f')*2/width
    n=len(frames)
    band=np.zeros((n,11,len(freq)),'f')
    def avg(q):
        return gaussian_filter1d(q,2.1,mode='nearest',axis=0,truncate=3)
    for i in range(0,n,256):
        start=max(0,i-12)
        end=min(n,i+268)
        stop=min(n,i+256)
        valid=slice(i-start,stop-start)
        z=fft.rfft(frames[start:end]*win,axis=-1,workers=2)
        m=.5*(z[:,0]+z[:,-1])
        s=.5*(z[:,0]-z[:,-1])
        pm=abs(m)**2
        ps=abs(s)**2
        p=pm+ps
        M,D=avg(pm)+1.e-13,avg(ps)+1.e-13
        cross=avg(m*s.conj())
        # A single coherent source occupies a rank-one stereo covariance.
        # Diffuse overtones on both channels survive a close microphone.
        residual=_clip(1.-abs(cross)**2/(M*D))
        diff=_db(M)-_db(D)
        direct=expit((diff-18.)*.57)
        near=expit((diff-3.8)*.75)
        spread=expit((diff-1.5)*.45)*(1.-direct)
        corr=avg(m*_shift(m,4).conj()+s*_shift(s,4).conj())
        fixed=_clip(abs(corr)/np.sqrt((M+D)*_shift(M+D,4)))
        # Reject broadband hiss and clicks by their low peak-to-neighborhood
        # ratio. Keep the geometric mean as a separate consonant cue.
        smooth=gaussian_filter1d(M+D,7,axis=1,truncate=2.5)
        peak=_clip(((M+D)/(smooth+1.e-13)-.83)/1.65)
        tone=peak**.65
        diffuse=ps*(.12+.88*residual)*(.20+.80*spread)
        choir=diffuse*tone*(.18+.82*(1.-fixed))
        lead=pm*direct*tone
        coherent=pm*near*tone*fixed
        broad=_db(gaussian_filter1d(M,2.,axis=1))-_db(gaussian_filter1d(D,2.,axis=1))
        cluster=expit((broad-6.8)*.81)
        movement=pm*peak*(.09+.91*cluster)*(.10+(1.-fixed)**2)
        upper=movement*(1.-direct)
        midvoice=upper*residual*(.10+.90*expit((diff-5.)*.64))
        if mono:
            choir=pm*tone
            lead=0*pm
        for j,v in enumerate((p,ps,pm,lead,choir,diffuse,coherent,p*(1-tone),
                              movement,upper,midvoice)):
            band[i:stop,j]=np.add.reduceat(v[valid],idx,axis=1)[:,:-1]
    return dict(bands=band,freq=freq,mono=mono,duration=len(y)/sr)

def _phase(speed,intensity):
    """Estimate fractional phase independently from the integrated rate.

    A crossfade can weaken half-beat evidence while the finer pulse remains
    clear. A circular phase path coasts through gaps instead of creating an
    extra subdivision when the stronger half-beat changes parity.
    """
    original=2.*speed['phase']
    nominal=np.cumsum(2.*speed['rate'])/HZ
    measured=np.maximum(0,intensity-_smooth(intensity,12))**1.35
    carrier=nominal-.012*speed['rate']
    a=np.exp(2j*np.pi*carrier)*measured
    win=signal.windows.gaussian(291,49)
    win/=win.sum()
    avg=lambda z:signal.fftconvolve(z,win,mode='same')
    local=avg(a)/(.045+avg(measured))
    half=np.exp(2j*np.pi*(nominal-original))
    joint=local+.68*speed['confidence']*half
    centers=np.arange(0,len(original),10)
    offsets=np.arange(72)/72.
    change=np.abs(offsets[:,None]-offsets)
    cost=.5*(np.minimum(change,1.-change)/.029)**2
    scores=(joint[centers,None]*np.exp(-2j*np.pi*offsets)).real
    ptr=np.zeros_like(scores,dtype=np.int16)
    best=scores[0]
    for k in range(1,len(centers)):
        gains=best-cost
        ptr[k]=np.argmax(gains,axis=1)
        best=np.max(gains,axis=1)+scores[k]
    index=np.zeros(len(centers),int)
    index[-1]=np.argmax(best)
    for k in range(len(centers)-1,0,-1):
        index[k-1]=ptr[k,index[k]]
    deviation=np.unwrap(offsets[index],period=1.)
    phase=nominal-_smooth(np.interp(np.arange(len(original)),centers,deviation),15.)
    return phase+np.rint(original[0]-phase[0]),np.abs(joint)

def _pulse(a):
    """Use quarter-beat constraints to refine a tempo and phase path.

    The first pass observes half beats. The second accepts faster physical
    attacks, limiting their influence by robust regression against changes
    in beat duration. A long rest therefore coasts at the local tempo.
    """
    novelty=af._clock_features(a['power'],a['freq'])
    speed=af._clock(novelty)
    quick=af._fast_flux(a['power'],a['freq'])
    x=novelty/np.maximum(.01,np.percentile(novelty,89,axis=0))
    intensity=.32*x[:,0]+.41*x[:,1]+.22*x[:,2]+.05*x[:,3]+.48*quick
    phase,focus=_phase(speed,intensity)
    times=np.arange(len(phase))/HZ
    slot=np.arange(int(np.ceil(phase[0])),int(np.floor(phase[-1]))+1)
    grid=np.interp(slot,phase,times)
    lock=np.interp(grid,times,_clip(.6*speed['confidence']+.4*focus))
    if len(grid)<2:
        slot=np.arange(2)
        grid=np.array([0.,max(times[-1],1.e-6)])
        lock=np.zeros(2)
    half=np.interp(grid,times,speed['phase'])
    primary=abs(half-np.rint(half))<=.25
    if len(grid)<5:
        return dict(grid=grid,slot=slot,primary=primary,lock=lock,clock=speed)
    duration=.5/np.interp(grid,times,speed['rate'])
    y=_smooth(intensity,1.12)
    y=(y-_smooth(y,11))/np.maximum(_smooth(y,43),.3)
    anchors=np.rint(grid*HZ).astype(int)
    o=np.arange(-6,8)
    ix=(anchors[:,None]+o).clip(0,len(y)-1)
    gain=y[ix]-.0032*(o-.65)**2
    peak=np.argmax(gain,axis=1)
    k=ix[np.arange(len(slot)),peak]
    weight=_clip((y[k]-.23)/.93)**.8
    weight*=.56+.44*primary
    # Fit measured attacks, smoothed phase, and smooth first and second
    # differences in a banded positive definite system.
    heard=k/HZ-.006
    drift=np.diff(grid)-.5*(duration[1:]+duration[:-1])
    slope=1.55+.7*lock[:-1]
    curve=11.+9.*lock[1:-1]
    corr=np.zeros(len(grid))
    for _ in range(3):
        robust=weight/np.sqrt(1.+((heard-grid-corr)/.035)**2)
        matrix=np.zeros((3,len(grid)))
        matrix[0]=robust+.15+.31*lock
        matrix[0,:-1]+=slope
        matrix[0,1:]+=slope
        matrix[1,:-1]-=slope
        matrix[0,:-2]+=curve
        matrix[0,1:-1]+=4*curve
        matrix[0,2:]+=curve
        matrix[1,:-2]-=2*curve
        matrix[1,1:-1]-=2*curve
        matrix[2,:-2]+=curve
        rhs=robust*(heard-grid)
        rhs[:-1]+=slope*drift
        rhs[1:]-=slope*drift
        err=curve*np.diff(grid,n=2)
        rhs[:-2]-=err
        rhs[1:-1]+=2*err
        rhs[2:]-=err
        corr=solveh_banded(matrix,rhs,lower=True,check_finite=False)
    grid+=np.clip(corr,-.045,.045)
    grid=np.clip(grid,0,times[-1])
    return dict(grid=grid,slot=slot,primary=primary,lock=lock,clock=speed)

def _relative(x):
    return np.clip(x-np.percentile(x,89,axis=0),-49.,13.)

def _learn(x,prior,yes=.76,no=.17):
    """Shrinkage discriminant fitted to confident frames in this recording.

    Centre and level vary by mix. Sparse or indistinct examples disable
    the discriminant rather than force a second source into existence.
    """
    pos=prior>=yes
    neg=prior<=no
    if min(np.sum(pos),np.sum(neg))<36:
        return prior
    x=np.nan_to_num(x.astype(float))
    center=np.median(x,axis=0)
    scale=np.maximum(np.std(x,axis=0),.002)
    v=np.clip((x-center)/scale,-3.75,3.75)
    means=[]
    cov=np.zeros((v.shape[1],v.shape[1]))
    for mask in (pos,neg):
        part=v[mask]
        mu=part.mean(0)
        means.append(mu)
        cov+=.5*((part-mu).T@(part-mu))/len(part)
    d=means[0]-means[1]
    coeff=np.linalg.solve(.74*cov+.26*np.eye(len(cov)),d)
    distance=d@coeff
    if distance<=.15:
        return prior
    z=(v-.5*(means[0]+means[1]))@coeff
    return expit(z*6.0/distance)

def _activity(field,source,voice,dictionary=None):
    """Separate voiced ensemble, close lead, and accompaniment activity."""
    import voices_ae
    b=field['bands']
    h=field['freq']
    n=len(b)
    def band(lo,hi):
        return _db(_smooth(b[:,:,(h>=lo)&(h<hi)].sum(2),2.1))
    level=np.stack([band(125,650),band(650,1450),band(1450,4100),band(4100,8000)],2)
    rel=_relative(level)
    # Side-channel residue carries soft backing vowels that a loud center
    # track conceals. Reject the very wide, nearly fixed piano image.
    body=rel[:,:,0]
    upper=rel[:,:,1]
    formant=rel[:,:,2]
    hiss=rel[:,:,3]
    diffuse=.38*body[:,10]+.24*upper[:,10]+.27*formant[:,10]+.11*hiss[:,10]
    side=.44*body[:,4]+.21*upper[:,4]+.22*formant[:,4]+.13*hiss[:,4]
    clear=.45*body[:,3]+.30*upper[:,3]+.25*formant[:,3]
    direct_power=.52*body[:,3]+.30*upper[:,3]+.18*formant[:,3]
    tonal=np.maximum(.58*body[:,10]+.42*upper[:,10],diffuse-2.2)
    # The two slower views use longer windows for tonal reliability.
    # They serve as seeds only, not as final attack or release positions.
    project=lambda z:_project(z,n)
    ad=source['frames']
    lead0,back0=map(project,voices_ae._source_gates(voice,source))
    fixed=project(ad['stationary'])
    central=project(voice['centered'])
    close=project(voice.get('close_fraction',voice['centered']))
    wide=project(voice['choir_db'])
    solo=project(voice['lead_db'])
    event=project(ad.get('percussive',np.zeros_like(ad['center'])))
    if dictionary is not None:
        event=np.maximum(event,project(dictionary['pulse']))
    candidate=np.maximum(np.minimum(tonal+1.,side+2.),.62*diffuse+.38*side)
    soft=_clip((candidate+17.8)/10.5)
    soft*=1.-.64*_clip((fixed-.44)/.31)*_clip((-diffuse-6.)/8.)
    quiet=_clip((side+19.)/10.)*_clip((tonal+17.)/9.)
    mixed=_clip((lead0-.24)/.53)
    bprior=.48*back0+.38*soft+.14*quiet
    # When the dry track masks a choir, require diffuse residual energy.
    bprior=np.maximum(bprior,mixed*(.70*quiet+.30*soft))
    dry=_clip((clear+20)/14)
    near=_clip((.49*central+.51*close-.14)/.34)
    lprior=(.58*lead0+.22*near+.20*dry)*_clip((clear+28.)/13.)
    if bool(field['mono']):
        lprior*=0.
    common=np.column_stack([np.clip(wide,-28.,8.),np.clip(solo,-30.,10.),
                     fixed,central,close,event,formant[:,8],upper[:,8]])
    bx=np.column_stack([common,rel[:,10],rel[:,4],rel[:,9],
                     body[:,1],upper[:,1],formant[:,1],hiss[:,1]])
    lx=np.column_stack([common,rel[:,3],body[:,8]-body[:,9],clear,direct_power])
    bmodel=_learn(bx,bprior)
    lmodel=_learn(lx,lprior)
    lead=.54*lprior+.46*lmodel
    back=.56*bprior+.44*bmodel
    soft_mixed=(_clip((_smooth(hiss[:,1],23)+32.)/10.)*
                _clip((_smooth(upper[:,10],23)+22.)/8.)*
                _clip((_smooth(body[:,1],23)+10.)/6.))
    soft_mixed=_clip((soft_mixed-.16)/.43)*_clip((mixed-.30)/.45)
    back+=.42*soft_mixed*(1.-back)
    # Retain a brief local dropout between phrases even when a backing
    # instrument carries similar energy at the same pitch.
    lowbody=_clip((np.maximum(body[:,10],upper[:,10])+22.)/13.)
    back*=.25+.75*lowbody
    lead*=.18+.82*_clip((np.maximum(body[:,3],upper[:,3])+23.)/12.)
    if field['mono']:
        back=np.maximum(back,.76*_clip((upper[:,0]+18.)/11.)*_clip((body[:,0]+17.)/10.))
        lead*=0.
    power=_db(_smooth(b[:,0].sum(1),2.))
    reference=max(np.percentile(power,90),-70.)
    audible=_clip((power-reference+49.)/14.)
    back*=audible
    lead*=audible
    return dict(choir=_smooth(back,1.5),lead=_smooth(lead,1.5),
                instrument=1.-np.maximum(lead,back),drum=event,audible=audible,
                choir_prior=bprior,lead_prior=lprior,choir_model=bmodel,lead_model=lmodel,
                texture=diffuse,body=tonal,side=side,clear=clear,level=level)

def _edge_profile(grid,length):
    step=np.diff(grid)
    center=np.rint(grid[:-1]*HZ).astype(int)
    offsets=np.arange(-7,9)
    edge=(center[:,None]+offsets).clip(0,length-1)
    core=np.rint((grid[:-1,None]+step[:,None]*np.linspace(.14,.90,11))*HZ).astype(int)
    return edge,core.clip(0,length-1),offsets

def _voice_attack(b,h,role):
    """Estimate vowel resets on the selected source, even without a pitch change."""
    if role=='lead':
        raw=.91*b[:,3]+.09*b[:,2]
    else:
        raw=2.7*b[:,10]+.61*b[:,4]+.05*b[:,2]+.055*b[:,1]
    select=(h>=135)&(h<4000)
    z=_smooth(raw[:,select],1.1)
    gains=np.percentile(z,87,axis=0)+1.e-10
    db=_db(z/gains+1.e-3)
    shape=(z/gains+.0003)**.36
    shape/=np.maximum(np.linalg.norm(shape,axis=1,keepdims=True),.05)
    delta=_shift(db,5)-_shift(db,-4)
    rise=np.maximum(0.,delta).mean(1)
    color=np.linalg.norm(_shift(shape,6)-_shift(shape,-5),axis=1)
    # A sibilant preceding the vowel can be a better marker than the
    # fundamental attack alone. A sibilant without voicing is ignored.
    hiss=_db(_smooth(raw[:,h>=4000].sum(1),1.4))
    relative=np.maximum(0.,_shift(hiss,-3)-_shift(hiss,6))
    freq=h[select]
    mean=np.stack([_db(_smooth(z[:,(freq>=lo)&(freq<hi)].sum(1),1.)) for lo,hi
                   in ((130,540),(540,1700),(1700,4000))],1)
    power=mean@np.array([.37,.41,.22])
    from_dip=np.maximum(0,_shift(power,6)-_shift(power,-3))
    before=_shift(power,-11)
    valley=np.maximum(0,np.minimum(before,_shift(power,6))-_shift(power,-3))
    contrast=np.std(delta,1)
    field=(.28*_clip((rise-1.1)/5.)+.20*_clip((color-.22)/.47)+
           .20*_clip((from_dip-.45)/5.4)+.12*_clip((valley-.20)/3.4)+
           .11*_clip((contrast-2.4)/4.8)+.09*_clip((relative-1.4)/8.))
    return _smooth(field,1.12),power

def _softpath(probability,attack):
    """Smooth activity while allowing isolated rests on a genuine dropout."""
    q=np.clip(probability,.006,.994)
    emit=np.stack([np.log(1.-q),np.log(q)],axis=1)*1.36
    n=len(emit)
    if n<2:
        return q
    costs=np.zeros((n,2,2))
    costs[:,1,0]=.88+.42*probability
    costs[:,0,1]=1.3-.95*attack
    f=np.zeros_like(emit)
    b=np.zeros_like(emit)
    f[0]=emit[0]
    for i in range(1,n):
        s=f[i-1,:,None]-costs[i]
        f[i]=emit[i]+np.logaddexp(s[0],s[1])
        f[i]-=max(f[i])
    for i in range(n-2,-1,-1):
        s=(emit[i+1]+b[i+1])[None,:]-costs[i+1]
        b[i]=np.logaddexp(s[:,0],s[:,1])
        b[i]-=max(b[i])
    posterior=f+b
    return expit(posterior[:,1]-posterior[:,0])

def _units(field,a,clock,act,rhythm):
    grid=clock['grid']
    slot=clock['slot'][:-1]
    edge,core,offsets=_edge_profile(grid,len(field['bands']))
    # Use a common observed time for every section of a chord. The
    # percussion stream serves as contrary evidence only where voicing
    # is weak or the measured spectrum does not persist into the unit.
    p=np.asarray(field['bands'])
    h=field['freq']
    quick=af._fast_flux(a['power'],a['freq'])
    mixed=af._curves(**a)
    global_attack=af._strength(mixed['mix'])
    drum=act['drum'][core].mean(1)
    out=dict(grid=grid,slot=slot,primary=clock['primary'][:-1],lock=clock['lock'][:-1],drum=drum)
    for role,event_key in [('choir','back'),('lead','lead')]:
        field_attack,level=_voice_attack(p,h,role)
        own=act[role]
        pos=own[core]
        activity=.81*pos.mean(1)+.19*np.max(pos,axis=1)
        close=act['lead']
        mix=.45 if role=='lead' else .61-.45*close
        wave=mix*global_attack+(1.-mix)*field_attack
        extra=.20 if role=='lead' else .32-.24*close
        wave=wave+extra*np.maximum(0.,quick-wave-.035)
        contrast=wave-_smooth(wave,12)
        e=.70*wave[edge]+.61*contrast[edge]
        e-=.056*(offsets[None,:]-.75)**2/16.
        k=np.argmax(e,1)
        idx=np.arange(len(e))
        aligned=edge[idx,k]
        strength=e[idx,k]
        heard=np.zeros(len(slot))
        if rhythm is not None:
            event_times=np.asarray([v['time'] for v in rhythm['events']])
            if len(event_times):
                conf=np.asarray([v[event_key] for v in rhythm['events']])
                nearest=np.searchsorted(grid[:-1],event_times)
                left=(nearest-1).clip(0,len(slot)-1)
                right=nearest.clip(0,len(slot)-1)
                near=np.where(abs(event_times-grid[left])<abs(event_times-grid[right]),left,right)
                np.maximum.at(heard,near,conf*np.exp(-.5*((event_times-grid[near])/.068)**2))
        change=np.maximum(0.,activity-_shift(activity,-1))
        # A close-track consonant alone cannot renew the ensemble.
        score=.71*strength+.30*heard+.22*change
        score-=.10*drum*_clip((.72-strength)/.48)
        stable=_softpath(activity,_clip(score*1.4))
        posterior=(.74*stable+.26*activity)*act['audible'][core].max(1)
        if role=='lead' and field['mono']:
            posterior*=0.
        # Primary and intervening positions have separate thresholds.
        # Short runs get a smaller penalty on intervening positions.
        weak=~out['primary']
        rapid=_smooth(_clip((score-.30)/.31)*weak,3)
        prior=.335+.14*weak-.22*rapid
        renewal=expit(12.*(score-prior))
        first=1.-np.r_[0.,posterior[:-1]]
        attack=posterior*(first+(1.-first)*renewal)
        out[role]=posterior
        out[role+'_attack']=attack
        out[role+'_hold']=posterior-attack
        out[role+'_raw']=score
        out[role+'_activity']=activity
        out[role+'_observed']=aligned/HZ
    out.update(_repetition(_descriptors(field,clock),out))
    out['choir_attack']=np.maximum(out['choir_attack'],out['choir_fast'])
    out['choir_hold']=out['choir']-out['choir_attack']
    out['held']=out['choir_hold']
    out['both']=np.minimum(out['choir'],out['lead'])
    out['both_attack']=np.minimum(out['choir_attack'],out['lead_attack'])
    out['rest']=1.-out['choir']
    out['instrument']=1.-np.maximum(out['choir'],out['lead'])
    out['silence']=1.-act['audible'][core].mean(1)
    out['instrument_only']=out['instrument']*(1.-out['silence'])
    return out

def analyze(folder,source=None,voice=None,*,dictionary=None,rhythm=None):
    """Analyze choir.wav, optionally reusing source and voice evidence banks.

    grid has N+1 edges in seconds. All other per-unit fields have length N.
    choir and lead are separately bounded activities. X_attack + X_hold = X.
    The primary array identifies the stronger half-beat positions. Its
    parity can change when phase support is weak. instrument measures
    absence of vocals, while instrument_only also excludes silent units.
    The raw scores are unbounded evidence, not calibrated probabilities.
    """
    if source is None:
        import sources_ad
        source=sources_ad.analyze(folder)
    if voice is None:
        import voices_ae
        # The activity estimator needs the length of the bank only.
        # No pitch cache, score or part list is required.
        frames=len(source['frames']['lead'])
        _,stereo,_,period=voices_ae._wave(Path(folder),np.zeros(frames))
        voice=voices_ae._activity(stereo)
        voice.update(period)
    field=_field(folder)
    a=af._audio(folder)
    clock=_pulse(a)
    if rhythm is None:
        rhythm=af._event_list(a)
    act=_activity(field,source,voice,dictionary)
    return _units(field,a,clock,act,rhythm)

def _descriptors(field,clock):
    b=field['bands']
    h=field['freq']
    raw=.30*b[:,10]+.18*b[:,2]+.12*b[:,9]+.08*b[:,1]
    hbins=np.array([135,235,355,545,775,1030,1350,1700,2200,2800,3500,4300,5400,7500])
    mel=_db(_smooth(np.stack([raw[:,(h>=lo)&(h<hi)].sum(1)
               for lo,hi in zip(hbins[:-1],hbins[1:])],1),.85))
    mel=np.maximum(mel,np.percentile(mel,80,axis=0)-32.)
    grid=clock['grid']
    q=np.diff(grid)
    points=grid[:-1,None]+q[:,None]*np.linspace(.12,.98,9)
    ix=np.rint(points*HZ).astype(int).clip(0,len(raw)-1)
    timbre=mel[ix]
    mean=timbre.mean(1)
    centered=mean-mean.mean(1,keepdims=True)
    jump=np.std(centered-_shift(centered,-1),axis=1)
    edge=np.rint(grid[:-1]*HZ).astype(int)[:,None]+np.arange(-3,8)
    edge=edge.clip(0,len(raw)-1)
    rise=_shift(mel,3)-_shift(mel,-3)
    turn=np.std(rise[edge],axis=2)
    dynamics=np.max(np.maximum(0,rise[edge]).mean(2),axis=1)
    gate=np.max(turn,axis=1)
    dip=(_shift(mel,-5)-_shift(mel,3))[edge[:,:-1]]
    drop=dip[:,:,3:7].mean(2)
    relative=drop-.45*dip[:,:,:3].mean(2)
    steady=np.ptp(timbre[:,:,:8].mean(2),axis=1)
    return dict(mean=mean,jump=jump,dynamics=dynamics,turn=gate,
                drop=drop.max(1),nasal=relative.max(1),steady=steady)

def _neighbors(f,score,support):
    """Retrieve distinct occurrences of short acoustic phrases.

    Local spectral shape and change, rather than absolute pitch or time,
    identify a repetition. Comparing in blocks bounds working memory.
    Similarity is discounted when many unrelated windows match equally.
    """
    m=f['mean']
    n=len(m)
    if n<23:
        return np.zeros(n)
    x=np.c_[m,m.mean(1)*1.25,f['jump']*2.75,
            f['dynamics']*1.5,f['turn']*2.5,score*13.]
    y=(x-_smooth(x,4.)).astype('f')
    padded=np.pad(y,((7,7),(0,0)),mode='edge')
    w=np.hanning(19)[2:-2]**.29
    v=np.lib.stride_tricks.sliding_window_view(padded,len(w),axis=0)*w
    v=v.reshape(n,-1).astype('f')
    v/=np.linalg.norm(v,axis=1,keepdims=True)+.001
    linked=np.zeros(n)
    # In a long concert, restrict the search radius to nearby material.
    # A few thousand units normally span many complete phrases.
    for start in range(0,n,192):
        stop=min(n,start+192)
        lo=max(0,start-3600)
        hi=min(n,stop+3600)
        sim=v[start:stop]@v[lo:hi].T
        sim[abs(np.arange(start,stop)[:,None]-np.arange(lo,hi))<22]=-1
        rows=np.arange(len(sim))[:,None]
        pairs=np.argpartition(sim,-3,axis=1)[:,-3:]
        vals=sim[rows,pairs]
        weight=_clip((vals-.43)/.20)*_clip((vals-vals.min(1,keepdims=True)+.04)/.17)
        linked[start:stop]=(weight*support[lo+pairs]).max(1)
    return linked

def _repetition(f,out):
    """Recover weak consonants in locally dense, repeated ensemble phrases."""
    a=out['choir']
    score=out['choir_raw']
    active=a*(1.-.88*out['lead'])
    dyn=_clip((f['dynamics']-1.05)/3.2)
    turn=_clip((f['turn']-3.1)/2.0)
    jump=_clip((f['jump']-1.83)/2.05)
    color=(.60*dyn+.20*turn+.20*jump)*a
    strong=_clip((score-.24)/.30)*a
    soft=np.maximum(strong,_clip((color-.27)/.50))
    density=_smooth(np.minimum(soft,_shift(soft,1)),4.)
    linked=_neighbors(f,score,np.maximum(strong,color))
    control=_clip((.66*density+.34*_smooth(linked,2.)-.22)/.12)
    prox=np.maximum(_shift(soft,-1),_shift(soft,1))
    context=prox*np.maximum(_clip((density-.18)/.18),control*.77)
    onset=.51*dyn+.16*turn+.08*jump+.33*linked+.14*_clip((score-.08)/.30)
    local=_clip((onset-.49)/.35)*_clip((score+.05)/.24)*context
    repeat=.93*_clip((linked-.25)/.51)*_clip((dyn-.20)/.34)*(.32+.68*context)
    heard=np.maximum(local,repeat)*active
    # Some consonants depress the middle formants without a new pitch or
    # a fresh energy rise. A broad decay by itself is a release.
    link=np.maximum.reduce((out['choir_attack'],heard*.97,soft*.67))
    before=np.minimum(_shift(link,-1),_shift(link,-2))
    after=np.minimum(_shift(link,1),_shift(link,2))
    surrounded=_clip((np.sqrt(before*after)-.37)/.34)*active
    drop=f['drop']
    nasal=_clip((drop-1.)/2.)*_clip((7.-drop)/2.)*_clip((f['nasal']-.2)/2.1)
    struck=.78*nasal*_clip((11.-f['steady'])/4.)*surrounded
    gentle=.74*_clip((7.-f['steady'])/3.)*_clip((dyn-.19)/.23)*surrounded
    recovered=np.maximum.reduce((heard,struck,gentle))
    # Isolated gaps inside a string of attacks get a second chance when
    # the band shape also changes. This step is deliberately nonrecursive.
    likely=np.maximum(recovered,out['choir_attack'])
    nearby=np.minimum(_shift(likely,-1),_shift(likely,1))
    outer=np.maximum(_shift(likely,-2),_shift(likely,2))
    acute=_clip((nearby-.27)/.45)*_clip((outer-.36)/.45)
    local=.79*acute*_clip((dyn-.15)/.24)*_clip((score+.02)/.17)*active
    flank=np.zeros_like(a)
    for way in (-1,1):
        x=[_shift(likely,j*way) for j in range(1,5)]
        run=np.maximum(np.minimum.reduce(x[:3]),np.minimum.reduce(x[1:]))
        opp=np.maximum(_shift(likely,-way),_shift(likely,-2*way))
        flank=np.maximum(flank,run*opp)
    evidence=_clip((.65*dyn+.25*jump+.10*turn-.115)/.27)
    late=.78*_clip((flank-.40)/.45)*evidence*active
    return dict(choir_fast=np.maximum.reduce((recovered,local,late)),
                recurrence=linked,rapid=density)
