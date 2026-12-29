"""Vocal attack inference from a stereo recording.

Only the decoded recording is needed. The sub-beat oscillator is tracked
independently of pitch hypotheses so that a melody with syncopation or long
notes cannot push the music off its local pulse.
"""
from pathlib import Path
import json

import numpy as np
from scipy import fft, signal
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d

HZ = 100

def _smooth(x, w):
    return gaussian_filter1d(x, w, axis=0, mode='nearest', truncate=3)

def _shift(x,n):
    return x[(np.arange(len(x))+n).clip(0,len(x)-1)]

def _db(x):
    return 10*np.log10(np.maximum(x,1.e-13))

def _clip(x):
    return np.clip(x,0,1)

def _audio(folder):
    """Measure harmonic and attack envelopes on the recording's stereo axis."""
    fs, y=wavfile.read(Path(folder)/'choir.wav', mmap=True)
    sr=16000
    y=y.astype(np.float32)
    if y.ndim==1:
        y=y[:,None]
    if not len(y):
        raise ValueError('empty input recording')
    y=signal.resample_poly(y[:,:2], sr, fs, axis=0)
    y/=max(float(np.max(np.abs(y),initial=0)),1.e-7)
    mono=y.shape[1]==1 or np.std(y[:,0]-y[:,-1])<.002*np.std(y[:,0])+1.e-9
    hop=sr//HZ
    width=round(.064*sr)
    nfft=1024
    f=fft.rfftfreq(nfft,1/sr)
    # Resolution is limited by the window at low frequencies and vibrato
    # at higher frequencies. Preserve individual notes and vowel bands.
    edges=np.r_[np.arange(65,430,31.25),np.geomspace(455,4100,31),5200,6400,7950]
    ind=np.unique(np.searchsorted(f,edges))
    center=.5*(f[ind[:-1]]+f[ind[1:]])
    frames=np.lib.stride_tricks.sliding_window_view(
            np.pad(y,((width//2,width//2),(0,0))),width,axis=0)[::hop]
    win=np.hanning(width).astype('f')*2/width
    power=np.empty((len(frames),4,len(center)),np.float32)
    for i in range(0,len(frames),192):
        z=fft.rfft(frames[i:i+192]*win,nfft,axis=-1,workers=2)
        mid=abs(z[:,0]+z[:,-1])**2*.25
        side=abs(z[:,0]-z[:,-1])**2*.25
        total=mid+side
        r=side/(total+1.e-13)
        direct=np.exp(-r/.029)
        centered=np.exp(-r/.34)
        if mono:
            direct.fill(0)
        for j,x in enumerate((total,mid*direct,mid*centered*(1.-direct),side)):
            power[i:i+len(z),j]=np.add.reduceat(x,ind,axis=1)[:,:-1]
    return dict(power=power,freq=center,mono=bool(mono))

def _clock_features(power,freq):
    x=power[:,0]
    q=_db(_smooth(x,1.1))
    q=np.maximum(q,np.percentile(q,85,axis=0)-33)
    bands=[]
    for lo,hi in ((60,275),(275,1050),(1050,3300),(3300,8000)):
        sel=(freq>=lo)&(freq<hi)
        y=q[:,sel]
        # Rise measured at the center of the transition.
        x=np.maximum(0,_shift(y,3)-_shift(y,-3))
        strength=x.mean(1)
        bands.append(strength)
    x=np.stack(bands,1)
    return x

def _clock(novelty):
    """Track sub-beat frequency, then estimate phase with complex demodulation.

    Use a smooth frequency path with occasional changes of tempo. Phase is
    observed independently in nearby overlapping windows. A low concentration
    allows performed attacks to override the oscillator in unmetered passages.
    """
    n=len(novelty)
    x=novelty-_smooth(novelty,20)
    meansq=_smooth(x*x,105)
    floor=np.maximum(np.percentile(meansq,75,axis=0)*.08,1.e-7)
    x=x/np.sqrt(meansq+floor)
    weight=np.array([1.,1.4,.90,.70])
    combined=np.average(x,axis=1,weights=weight)
    centers=np.arange(0,n+HZ,HZ)
    radius=9*HZ
    # Evaluate a local Fourier transform over a broad range of half beats.
    win=signal.windows.tukey(2*radius,.65)
    nfft=16384
    bins=np.arange(round(nfft*1.92/HZ),round(nfft*4.56/HZ))
    freqs=bins*(HZ/nfft)
    u=np.pad(x,((radius,radius+HZ),(0,0)))
    scores=np.empty((len(centers),len(bins)))
    for k,t in enumerate(centers):
        segment=u[t:t+len(win)]*win[:,None]
        spectrum=np.abs(fft.rfft(segment,nfft,axis=0))
        strength=spectrum/np.maximum(1.,np.sqrt((segment**2).sum(0)))
        scores[k]=np.average(strength[bins]**1.55+.23*strength[2*bins]**1.55,
                             axis=1,weights=weight)
    scores/=np.maximum(16.,np.percentile(scores,98,axis=1))[:,None]
    scores-=.11*(np.log(freqs/3.1)/.34)**2
    delta=np.log(freqs[:,None]/freqs)
    cost=np.minimum(.045*(delta/.0035)**2,1.08+np.abs(delta))
    best=scores[0]
    ptr=np.zeros(scores.shape,dtype=np.int32)
    for k in range(1,len(centers)):
        q=best-cost
        ptr[k]=q.argmax(1)
        best=scores[k]+np.max(q,axis=1)
    track=np.zeros(len(centers),int)
    track[-1]=np.argmax(best)
    for k in range(len(track)-2,-1,-1):
        track[k]=ptr[k+1,track[k+1]]
    rate=np.interp(np.arange(n),centers,freqs[track])
    phase=np.cumsum(rate)/HZ
    local=np.exp(2j*np.pi*phase)*combined
    # Windowed mean by FFT keeps the running time independent of tempo.
    w=signal.windows.gaussian(721,120)
    w/=w.sum()
    z=signal.fftconvolve(local,w,mode='same')
    mass=signal.fftconvolve(abs(combined),w,mode='same')
    confidence=_clip((abs(z)/(.18+mass)-.15)/.48)
    phi=np.unwrap(np.angle(z))/(2*np.pi)
    # Keep the clock monotone even during a rest or abrupt change.
    grid=phase-phi
    grid=grid[0]+np.r_[0.,np.cumsum(np.clip(np.diff(grid),.70*np.diff(phase),1.30*np.diff(phase)))]
    # Re-lock nearby phase following an unreliable observation.
    err=phase-phi-grid
    grid+=_smooth(err,32)
    grid=grid[0]+np.r_[0.,np.cumsum(np.maximum(.60*np.diff(phase),np.diff(grid)))]
    half=np.interp(np.arange(np.ceil(grid[0]),grid[-1],1),grid,np.arange(n))
    if len(half)>=3:
        # The lowest bands carry bass accents, less sensitive to a loud
        # snare or the melody consistently anticipating the strong beat.
        emphasis=np.average(novelty,axis=1,weights=[.56,.26,.11,.07])
        energy=np.interp(half,np.arange(n),_smooth(emphasis,2.5))
        parity=np.arange(len(half))%2
        pick=int(np.mean(energy[parity==1])>np.mean(energy[parity==0]))
        beats=half[pick::2]/HZ
    else:
        beats=half/HZ
    return dict(phase=grid,beats=beats,confidence=confidence,rate=rate)
def _curves(power,freq,mono=False):
    """Separate changes in vowel spectra from sharp unpitched attacks."""
    lo=(freq>=125)&(freq<650)
    mi=(freq>=650)&(freq<1560)
    hi=(freq>=1560)&(freq<3860)
    top=(freq>=3860)
    bands=np.stack([power[:,:,sel].sum(2) for sel in (lo,mi,hi,top)],2)
    full=_smooth(bands,3)
    r=(full[:,1]/(full[:,0]+1e-12)).clip(0,1)
    upper=_smooth(.48*r[:,1]+.37*r[:,2]+.15*r[:,3],5)
    r=.14*r[:,0]+.29*r[:,1]+.31*r[:,2]+.26*r[:,3]
    lead=_clip((_smooth(r,6)-.31)/.38)
    vocal_level=_db(full[:,0,0]+full[:,0,1])
    vowel_level=_db(full[:,0,2])
    presence=_clip((vocal_level-np.percentile(vocal_level,85)+23)/14)
    presence*=_clip((vowel_level-np.percentile(vowel_level,85)+30)/18)
    if mono:
        lead*=0.
    kick=_clip((full[:,1,0]/(full[:,0,0]+1.e-12)-.38)/.30)
    kick*=_clip((_db(full[:,0,0])-_db(full[:,0,1])-4.)/8.)
    kick*=_clip((.17-upper)/.105)
    # A lone piano strike or kick can be quite central below the first
    # formant. Require a sustained upper-band image in that case.
    acoustic=_clip((upper-.048)/.125)
    acoustic=np.maximum(acoustic,.62*_clip((_db(full[:,0,2])-np.percentile(vowel_level,85)+8)/6))
    acoustic=(.19+.81*acoustic)*(1.-.91*kick)
    if mono or np.percentile(upper,85)<.115:
        acoustic=np.ones_like(acoustic)
    out=dict(r=r,lead=lead,presence=presence,acoustic=acoustic)
    for name,index in [('center',1),('ensemble',2),('mix',0)]:
        raw=power[:,index]
        if index==2:
            raw=raw+power[:,3]*.25+power[:,0]*.11
        xx=_smooth(raw,1.45)
        sel=lo|mi|hi
        db=_db(xx[:,sel])
        db=np.maximum(db,np.percentile(db,85,axis=0)-27)
        w=np.select((lo[sel],mi[sel],hi[sel]),(.88,1.26,1.))
        x=db-np.percentile(db,80,axis=0)
        dx=_shift(x,6)-_shift(x,-6)
        # Sustained formant displacements and the initial rise in voicing
        # are independent cues to the start of a new vowel.
        y=10**(x/30.)
        norm=np.sqrt(np.average(y*y,axis=1,weights=w))
        y/=np.maximum(norm,.10)[:,None]
        dist=np.sqrt(np.average((_shift(y,7)-_shift(y,-7))**2,axis=1,weights=w))
        rise=np.average(np.maximum(0.,dx),axis=1,weights=w)
        amplitude=np.stack([_db(xx[:,j].sum(1)) for j in (lo,mi,hi,top)],1)
        level=amplitude[:,:3]@np.array([.34,.42,.24])
        before=_shift(level,-4)
        after=_shift(level,6)
        behind=_shift(level,-12)
        valley=np.maximum(0.,np.minimum(behind,after)-before)
        shape=np.maximum(0,(after-before))
        high=amplitude[:,3]
        hiss=np.maximum(0.,(_shift(high,-4)-_shift(high,7)))
        hiss*= _clip((_shift(high,-4)-before+9)/15.)
        out[name]=dict(dist=dist,rise=rise,shape=shape,valley=valley,hiss=hiss,level=level)
    return out

def _strength(e,direct=False):
    onset=(.30*np.clip((e['dist']-.24-.09*direct)/(.45+.11*direct),0,1.25)
            +.28*np.clip((e['rise']-.75-.65*direct)/(5+2*direct),0,1.4)
            +.20*np.clip(e['shape']/5,0,1.2)
            +.11*np.clip(e['valley']/2.8,0,1.4)
            +.11*np.clip(e['hiss']/6,0,1.3))
    return _smooth(onset,1.25)

def _fast_flux(power,freq):
    """Brief consonant and formant transitions between adjacent short vowels."""
    z=_db(_smooth(power[:,0],1.0))
    z=np.maximum(z,np.percentile(z,90,axis=0)-40)
    sel=(freq>=140)&(freq<=3900)
    dz=_shift(z,4)-_shift(z,-4)
    rising=np.maximum(dz,0)
    broadband=rising[:,sel].mean(1)
    sibilant=rising[:,freq>=3750].mean(1)
    strong=np.std(dz[:,sel],axis=1)
    return _smooth(.53*_clip((broadband-.65)/3.7)+.29*_clip((sibilant-.7)/6.)
                   +.18*_clip((strong-2.7)/3.1),1.)

def _event_list(a):
    c=_clock(_clock_features(a['power'],a['freq']))
    q=_curves(**a)
    lead=q['lead']
    profile=_smooth(q['r'],12)
    has_voice=_clip((profile-.055)/.105)
    if a['mono'] or np.percentile(profile,85)<.13:
        has_voice=np.ones_like(lead)
    present=_shift(_smooth(q['presence'],4),7)
    v=has_voice*(.24+.76*present)*_shift(q['acoustic'],7)
    lead_weight=_shift(np.maximum(lead,.82*_smooth(lead,28)),6)
    quick=_fast_flux(a['power'],a['freq'])
    mix=_strength(q['mix'])
    center=.65*_strength(q['center'],True)+.35*mix
    ensemble=.62*_strength(q['ensemble'])+.38*mix
    # A rapid isolated decay suggests an instrument rather than a vowel.
    level=q['mix']['level']
    short=_clip((_shift(level,4)-_shift(level,11)-3)/8)
    snap=_clip((_shift(level,4)-_shift(level,16)-5)/6)
    snap*=_clip((_shift(q['r'],6)-_shift(_smooth(q['r'],14),6)-.11)/.22)
    snap*=1.-_clip((_smooth(lead,27)-.16)/.21)
    phase=c['phase']
    main=np.exp(-.5*((phase-phase.round())/.16)**2)
    fine=np.exp(-.5*((2*phase-(2*phase).round())/.23)**2)
    reliability=_clip(np.maximum(c['confidence'],.85*_smooth(c['confidence'],185))*1.85+.12)
    metric=(.10*main+.04*fine-.036)*reliability
    ch=[]
    for e,w,d in [(center,lead_weight,True),(ensemble,1-.85*lead_weight,False)]:
        baseline=_smooth(e,23)
        # A narrow window preserves rapidly changing obstruents that the
        # vowel detector merges. Require contrast in a distinct band too.
        e=e+(.13 if d else .39)*np.maximum(0,quick-.20-e*.64)
        h=e+metric
        peaks,prop=signal.find_peaks(h,distance=10,prominence=.035)
        contrast=prop['prominences']
        score=((.56*e[peaks]+.24*(e[peaks]-baseline[peaks])+.27*contrast+metric[peaks])
                *v[peaks]*(1-.30*short[peaks])*(1-.85*snap[peaks])*w[peaks])
        score=_clip((score-.15-.065*d)*1.40)
        track=np.zeros(len(phase))
        track[peaks]=score
        ch.append(track)
    active=np.maximum(*ch)
    peaks=signal.find_peaks(active,distance=11,height=.21)[0]
    # Use the pulse only between neighboring detected attacks. A weaker
    # consonant can fill a fast run when the short-window spectrum changes
    # independently of the low-frequency pulse.
    fill=set()
    slots=np.rint(2*phase[peaks]).astype(int)
    for i in range(len(peaks)-1):
        left,right=peaks[i:i+2]
        count=slots[i+1]-slots[i]
        if not 2<=count<=4 or min(active[left],active[right])<.32:
            continue
        step=(right-left)/count
        if not 11.8<=step<=20.8 or max(lead_weight[left],lead_weight[right])>.6:
            continue
        local=slots[(slots>=slots[i]-5)&(slots<=slots[i+1]+5)]
        if (np.diff(local)==1).sum()<2:
            continue
        last=left
        for n in range(1,count):
            j=round(left+n*step)
            region=np.arange(max(last+11,j-4),min(right-10,j+5))
            if len(region)==0:
                continue
            k=region[np.argmax(quick[region]-.007*(region-j)**2)]
            contrast=quick[k]-.5*(quick[k-5]+quick[k+5])
            if quick[k]>.37 and contrast>.13 and present[k]>.73 and v[k]>.46:
                score=.25+.34*quick[k]+.09*min(1.,2*contrast)
                ch[1][k]=max(ch[1][k],score)
                last=k
                fill.add(int(k))
    peaks=sorted(set(peaks.tolist())|fill)
    detected=[]
    for k in peaks:
        sl=slice(max(0,k-5),k+6)
        lp,bp=(float(t[sl].max()) for t in ch)
        strength=max(lp,bp)
        unit=1./c['rate'][k]
        t=k/HZ
        anchor=int(round(phase[k]*2))
        err=(phase[k]-anchor*.5)*unit
        wt=.48*reliability[k]*np.exp(-.5*(err/.052)**2)
        # Broad onset filters give the vowel center slightly after its attack.
        when=t-.009-wt*err
        detected.append(dict(time=round(max(0.,float(when)),5),
                             lead=round(lp,4),back=round(bp,4),score=round(strength,4),
                             observed=round(float(t),4),period=round(float(2*unit),5),
                             step=round(float(unit),5),slot=anchor,
                             lock=round(float(c['confidence'][k]),4),quick=k in fill))
    # Flag passages containing closely spaced and independently voiced events.
    if detected:
        t=np.asarray([e['time'] for e in detected])
        for i,e in enumerate(detected):
            local=t[np.abs(t-t[i])<=2.8*e['step']]
            short=np.diff(local)<.73*e['step']
            if np.count_nonzero(short)>=2 or (len(local)>1 and
                    np.min(np.abs(local[local!=t[i]] - t[i]))<.69*e['step']):
                e['step']=round(.5*e['step'],5)
    lock=float(np.percentile(c['confidence'],75))
    return dict(events=detected,beats=np.round(c['beats'],5).tolist(),
                pulse_confidence=round(lock,4),stable=bool(lock>=.15))

def events(folder):
    """Return JSON-safe time, lead/backing confidence and local timing for each event."""
    return _event_list(_audio(folder))

def _note_features(folder,pitches):
    """Pitch-specific matched envelopes for both sides of an articulation."""
    rate=10000
    fs,x=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    if x.ndim==1:
        x=x[:,None]
    x=signal.resample_poly(x[:,:2].astype(np.float32),rate,fs,axis=0)
    x/=max(float(np.max(np.abs(x),initial=0.)),1.e-8)
    width=1240
    nfft=2048
    window=np.hanning(width).astype('f')*2/width
    frames=np.lib.stride_tricks.sliding_window_view(
            np.pad(x,((width//2,width//2),(0,0))),width,axis=0)[::rate//HZ]
    n=len(frames)
    shift=np.zeros(n)
    tuning=Path(folder)/'evidence.npz'
    if tuning.exists():
        with np.load(tuning) as z:
            if 'shift' in z and len(z['shift']):
                sh=z['shift']
                shift=np.interp(np.arange(n)*25/HZ,np.arange(len(sh)),sh)
    order=np.arange(1,7)
    freq=440*2**((pitches[:,None]-69)/12)*order
    coeff=np.array([1.,.42,.40,.22,.15,.12],dtype=np.float32)
    level=np.empty((n,len(pitches),len(order)),np.float32)
    ref=np.empty(n,np.float32)
    for start in range(0,n,128):
        data=frames[start:start+128]
        power=(abs(fft.rfft(data*window,nfft,axis=-1,workers=2))**2).mean(1)
        ref[start:start+len(data)]=power[:,20:220].max(1)
        center=freq[None]*2**(shift[start:start+len(data),None,None]/12)*nfft/rate
        width=np.maximum(1.,center*.018)
        hi=np.minimum(np.ceil(center+width).astype(int),power.shape[1])
        lo=np.clip(np.floor(center-width).astype(int),0,power.shape[1])
        cs=np.pad(power.cumsum(1,dtype='d'),((0,0),(1,0)))
        ii=np.arange(len(data))[:,None,None]
        level[start:start+len(data)]=(cs[ii,hi]-cs[ii,lo])/np.maximum(1.,hi-lo)**.48
    ref=np.maximum(maximum_filter1d(ref,67),np.percentile(ref,80)*.008+1.e-11)
    level=_smooth(level,1.25)
    db=_db(level+ref[:,None,None]*1.e-4)
    loud=_clip((db-_db(ref)[:,None,None]+30)/22)
    support=(.61*loud[:,:,0]+.39*np.average(loud[:,:,1:],axis=2,weights=coeff[1:]))
    before,after=_shift(db,-10),_shift(db,9)
    local=_shift(minimum_filter1d(db,8,axis=0),-1)
    weights=np.minimum(_shift(loud,-10),_shift(loud,9))*coeff
    weights/=(.13+np.sum(weights,axis=2,keepdims=True))
    shape=(weights*_clip((abs(after-before)-1.8)/9)).sum(2)
    dip=(weights*_clip((np.minimum(after,before)-local-1.)/7.)).sum(2)
    opening=_clip((after-_shift(db,-6)-1.7)/11)
    w2=_shift(loud,9)*coeff
    rise=(opening*w2).sum(2)/(.15+w2.sum(2))
    renewal=.44*dip+.31*shape+.25*rise
    hole=_clip((np.minimum(after,before)-local-2.)/7.)
    multiple=(hole[:,:,1:]*weights[:,:,1:]).sum(2)/(.04+weights[:,:,1:].sum(2))
    interruption=hole[:,:,0]**.42*multiple**.58
    # A similar rise repeating every vibrato cycle should not rearticulate
    # an otherwise sustained note. Estimate modulation periodicity per pitch.
    env=_db((level*coeff).sum(2)+ref[:,None]*.001)
    residual=env-_smooth(env,6)
    def mean(x):
        return uniform_filter1d(x,91,axis=0,mode='nearest')
    power=mean(residual**2)
    periodic=np.zeros_like(env)
    for lag in range(12,26,2):
        correlation=mean(residual*_shift(residual,lag))/np.sqrt(
                (.07+power)*(.07+_shift(power,lag)))
        opposite=mean(residual*_shift(residual,lag//2))/np.sqrt(
                (.07+power)*(.07+_shift(power,lag//2)))
        periodic=np.maximum(periodic,.65*correlation-.35*opposite)
    vibrato=_clip((_shift(periodic,-9)-.45)/.32)
    return dict(pitches=pitches,support=_smooth(support,2.),renewal=renewal,
                rise=rise,sustain=_smooth(support,4.2),dip=dip,
                interruption=interruption,vibrato=vibrato)

def _observations(notes,rhythm,feat):
    """Compare each attack with its local harmonic change at all active pitches."""
    events=rhythm['events']
    times=np.asarray([e['time'] for e in events])
    n=len(feat['support'])
    idx=np.rint(times*HZ).astype(int).clip(0,n-1)
    pitch=feat['pitches']
    scope=(idx[:,None]+np.arange(-5,6)).clip(0,n-1)
    w=np.exp(-.5*(np.arange(-5,6)/3.9)**2)
    start=np.array([v['start'] for v in notes])
    mid=np.asarray([v['midi'] for v in notes])
    index=np.searchsorted(pitch,mid)
    old_idx=np.rint(start*HZ).astype(int)
    old_support=feat['sustain'][(old_idx+9).clip(0,n-1),index]
    leads=np.array([v['part']=='V' for v in notes])
    # Nearby starts are weak corroboration only. Duplicate unison rows
    # count at most once for the same sounding pitch.
    centers=np.zeros((len(events),len(pitch)),float)
    entries=np.zeros_like(centers)
    for t,j in zip(start,index):
        candidates=np.flatnonzero(np.abs(t-times)<.24)
        centers[candidates,j]=np.maximum(centers[candidates,j],
                        np.exp(-.5*((t-times[candidates])/.105)**2))
    last={}
    for i in np.argsort(start,kind='stable'):
        part=notes[i]['part']
        t=start[i]
        if t-last.get(part,-1.)>.24:
            j=index[i]
            ix=np.flatnonzero((times>t-.36)&(times<t+.11))
            support=feat['sustain'][(idx[ix]+9).clip(0,n-1),j]
            entries[ix,j]=np.maximum(entries[ix,j],_clip((support-.2)/.32))
        last[part]=max(last.get(part,-1.),notes[i]['end'])
    x=dict(times=times,score=np.array([e['score'] for e in events]),
        lead=np.array([e['lead'] for e in events]),back=np.array([e['back'] for e in events]),
        step=np.array([e['step'] for e in events]),period=np.array([e['period'] for e in events]),
        renewal=np.max(feat['renewal'][scope]*w[None,:,None],axis=1),
        rise=np.max(feat['rise'][scope]*w[None,:,None],axis=1),
        before=feat['sustain'][(idx-9).clip(0,n-1)],
        after=feat['sustain'][(idx+9).clip(0,n-1)],
        starts=centers,index=index,old_support=old_support,entries=entries,
        has_lead=bool(leads.any()),vibrato=feat['vibrato'][idx])
    return x

def _confidence(x,part):
    if part=='V':
        return np.maximum(x['lead'],.39*x['back'])
    if x['has_lead']:
        return np.maximum(x['back'],.32*x['lead'])
    return x['score']

def _realign(notes,x,mode):
    """Monotone per-voice assignment to observed attacks or original boundaries."""
    times=x['times']
    out=[dict(v) for v in notes]
    trace=[]
    for part in sorted({n['part'] for n in notes}):
        use=[k for k,n in enumerate(notes) if n['part']==part]
        knots=np.unique([notes[k][key] for k in use for key in ('start','end')])
        conf=_confidence(x,part)
        onset={}
        for k in use:
            onset.setdefault(notes[k]['start'],[]).append(k)
        options=[]
        weights=[]
        last_end=-1.
        for t in knots:
            if t in onset:
                ids=onset[t]
                j=x['index'][ids]
                new=t-last_end>.24
                delay=times-t
                radius=np.minimum(.19,x['period']*.27)
                radius=np.where(new&(delay<0),np.maximum(radius,.35),radius)
                ix=np.flatnonzero((abs(delay)<=radius)&(conf>=.28))
                support=x['after'][ix][:,j].mean(1)
                rise=x['rise'][ix][:,j].mean(1)
                corroboration=(x['starts'][ix].sum(1)-x['starts'][ix][:,j].sum(1))
                nearby=_clip(corroboration/1.55)
                prior=(delay[ix]/radius[ix])**2
                gain=(.47*conf[ix]+.27*rise+.18*support+.12*nearby-.34*prior)
                # Strong syllables in another part cannot pull a weakly
                # corroborated pitch well before it becomes audible.
                drop=np.maximum(0.,x['old_support'][ids].mean()-support-.09)
                gain-=1.18*drop*(1.-.54*rise)
                gain-=.14*_clip((abs(delay[ix])-.12)/.15)*(1.-rise)
                cutoff=.39 if mode=='balanced' else .47
                gain-=cutoff
                if new:
                    gain+=.09*_clip((rise-.15)/.35)
                    group=x['entries'][ix].sum(1)-x['entries'][ix][:,j].sum(1)
                    gain+=.19*_clip((group-.75)/1.5)*_clip((support-.24)/.20)
                options.append(np.r_[t,times[ix]])
                weights.append(np.r_[0.,gain])
                last_end=max(last_end,max(notes[k]['end'] for k in ids))
            else:
                # A short release-to-onset gap may close. It cannot invert.
                ix=np.flatnonzero((abs(times-t)<.18)&(conf>.3))
                options.append(np.r_[t,times[ix]])
                weights.append(np.r_[0.,-.024-.09*((times[ix]-t)/.18)**2])
        # Require a positive duration for every note. A gap may contract
        # to zero when a consonant and release belong to the same attack.
        best=weights[0]
        back=[]
        for i in range(1,len(knots)):
            gap=knots[i]-knots[i-1]
            limit=min(.85*gap,.108) if knots[i-1] in onset else 0.
            valid=(options[i][:,None]-options[i-1])>=limit-1.e-7
            table=best[None,:]+np.where(valid,0.,-1.e6)
            back.append(np.argmax(table,axis=1))
            best=weights[i]+table.max(1)
        ptr=int(np.argmax(best))
        mapping={}
        for i in range(len(knots)-1,-1,-1):
            mapping[knots[i]]=float(options[i][ptr])
            if i:
                ptr=int(back[i-1][ptr])
        for k in use:
            for side in ('start','end'):
                t=notes[k][side]
                after=mapping[t]
                out[k][side]=after
                if side=='start' and abs(after-t)>.001:
                    trace.append(dict(index=k,part=part,before=float(t),after=after))
    return out,trace

def _repeat_candidates(notes,x,feat,mode):
    """Require energy at the proposed pitch and a local change of timbre."""
    times=x['times']
    # An onset from a different part can back a weak articulation, while
    # stationary pitches require much more evidence to join a group.
    votes=np.zeros_like(x['starts'])
    active=np.zeros_like(votes)
    renew=_clip((x['renewal']-.08)/.37)
    for i,n in enumerate(notes):
        j=x['index'][i]
        ix=np.flatnonzero(abs(times-n['start'])<.085)
        votes[ix,j]=np.maximum(votes[ix,j],np.exp(-.5*((times[ix]-n['start'])/.050)**2))
        ix=np.flatnonzero((times>n['start']+.08)&(times<n['end']-.08))
        active[ix,j]=1.
    valid=_clip((np.minimum(x['before'],x['after'])-.11)/.37)
    witness=np.maximum(votes,.85*active*valid*renew)
    chord=_clip((witness.sum(1,keepdims=True)-witness)/1.55)
    quick=x['step']<.36*x['period']
    threshold={'balanced':.68,'conservative':.775,'detailed':.565}[mode]
    # A sustained voice may mask another voice in the mixture envelope.
    # The latter can still have a deep, simultaneous trough on its own
    # fundamental and overtones. This independent cue needs no group attack.
    local_threshold={'balanced':.615,'conservative':.69,'detailed':.535}[mode]
    local=(.65*feat['interruption']+.15*feat['dip']+.20*feat['rise'])
    local-=.19*feat['vibrato']*_clip((.95-feat['interruption'])/.47)
    local_peaks=[signal.find_peaks(col,height=local_threshold,distance=14)[0]
                 for col in local.T]
    out=[]
    trace=[]
    for i,n in enumerate(notes):
        j=x['index'][i]
        weight=_confidence(x,n['part'])
        spacing=np.clip(x['step']*.57,.109,.205)
        ix=np.flatnonzero((times-n['start']>=spacing)&(n['end']-times>=spacing)&(weight>.34))
        candidates=[]
        for k in ix:
            strength=weight[k]
            v=valid[k,j]
            r=renew[k,j]
            joint=chord[k,j]
            # The lead may use a very different rhythm from backing voices.
            if n['part']=='V':
                joint=.38
            if v<.07 or r<.055 or x['after'][k,j]<.18:
                continue
            amp=_clip((x['after'][k,j]-.22)/.44)
            pulse=.5*float(quick[k])+.5*float(strength>.76)
            confidence=(.34*strength+.29*r+.09*amp+.08*v+.14*joint+.06*pulse)
            confidence-=.37*x['vibrato'][k,j]
            if r<.21 and joint<.65:
                confidence-=.12
            if confidence>=threshold:
                candidates.append((float(confidence),float(times[k]),k,False))
        for frame in local_peaks[j]:
            # The centered energy window peaks just after phonation begins.
            pos=float((frame-2)/HZ)
            if not n['start']+.127<pos<n['end']-.127:
                continue
            k=int(np.argmin(abs(times-pos)))
            if abs(times[k]-pos)<.065:
                pos=float(times[k])
            if min(pos-n['start'],n['end']-pos)<.116:
                continue
            sustain=feat['sustain']
            before=sustain[max(frame-11,0),j]
            after=sustain[min(frame+7,len(sustain)-1),j]
            if min(before,after)<.22:
                continue
            confidence=.51+.43*local[frame,j]
            candidates.append((float(confidence),pos,k,True))
        kept=[]
        for score,pos,k,independent in sorted(candidates,reverse=True):
            if all(abs(pos-t)>=min(spacing[k],spacing[m]) for _,t,m,_ in kept):
                kept.append((score,pos,k,independent))
        before=n['start']
        for score,t,k,independent in sorted(kept,key=lambda z:z[1]):
            nearby=abs(times[k]-t)<.08
            out.append(dict(n,start=before,end=t))
            trace.append(dict(index=i,part=n['part'],midi=int(n['midi']),time=t,
                       score=round(score,4),event=round(float(weight[k]),4) if nearby else 0.,
                       renewal=round(float(x['renewal'][k,j] if nearby else
                                     feat['renewal'][round(t*HZ)+2,j]),4),
                       other=round(float(chord[k,j]),4) if nearby else 0.,
                       independent=independent))
            before=t
        out.append(dict(n,start=before))
    return sorted(out,key=lambda v:v['start']),trace

def infer(notes,folder,mode='balanced',rhythm=None,features=None,align=True):
    """Align existing attacks, then split supported repeated notes.

    mode='align' changes no note count. 'conservative', 'balanced' and
    'detailed' also allow repeated notes from strong to weak evidence.
    Pass a previous events(folder) result to avoid duplicate analysis.
    Set align=False to keep all original boundaries while testing splits.
    """
    if mode not in ('align','balanced','conservative','detailed'):
        raise ValueError('mode must be align, balanced, conservative or detailed')
    trace=dict(mode=mode,input_count=len(notes),output_count=len(notes),aligned=[],splits=[])
    if not notes:
        return [],trace
    if rhythm is None:
        rhythm=events(folder)
    trace['pulse_confidence']=rhythm.get('pulse_confidence')
    if not rhythm['events'] or not rhythm.get('stable',True):
        trace['reason']='no_attacks' if not rhythm['events'] else 'weak_pulse'
        return [dict(n) for n in notes],trace
    pitches=np.asarray(sorted({n['midi'] for n in notes}))
    if features is None:
        features=_note_features(folder,pitches)
    if not np.all(np.isin(pitches,features['pitches'])):
        raise ValueError('pitch feature bank does not cover all input notes')
    x=_observations(notes,rhythm,features)
    aligned,changes=([dict(n) for n in notes],[])
    if align:
        aligned,changes=_realign(notes,x,'conservative' if mode=='conservative' else 'balanced')
    trace['aligned']=changes
    if mode=='align':
        return aligned,trace
    out,cuts=_repeat_candidates(aligned,x,features,mode)
    trace['output_count']=len(out)
    trace['splits']=cuts
    return out,trace
