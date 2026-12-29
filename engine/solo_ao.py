"""A close vocal line from stereo peaks, harmonic motion and syllable cues.

observe(folder) reads choir.wav and optionally uses its 40 ms tuning/scale
estimates. Pass a WAV path to derive every measurement directly from audio.
infer(folder, pulse=...) accepts a subdivision grid but needs no symbolic input.
A reliable stereo contrast is required. A mono mix returns no direct line.
"""
from pathlib import Path
import numpy as np
from scipy import signal, fft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d as _gf, maximum_filter1d as _maximum, minimum_filter1d as _minimum
from scipy.special import expit

DT=.01
SR=12000
FFT=2048
H=np.arange(1,11,dtype='f')

def _db(p):
    return 10*np.log10(np.maximum(p,1.e-13))

def _clip(x):
    return np.clip(x,0.,1.)

def _avg(x,t):
    return _gf(x,t/DT,axis=0,mode='nearest')

def _shift(x,frames):
    return x[(np.arange(len(x))+frames).clip(0,len(x)-1)]


def _spectrum(block,margin=12):
    all_m,all_s=fft.rfft(block,FFT,axis=-1,workers=1).transpose(1,0,2)
    m=all_m[margin:-margin]
    s=all_s[margin:-margin]
    n=len(m)
    a,b=abs(m)**2,abs(s)**2
    hz=SR/FFT
    f=np.arange(a.shape[1],dtype='f')*hz
    # The stereo ratio at one bin can be large by chance. Compare with
    # a local estimate over the whole main lobe of the spectral peak.
    c=_gf(a,1.6,axis=1)
    d=_gf(b,1.6,axis=1)
    ratio=.74*(_db(c)-_db(d))+.26*(_db(a)-_db(b))
    direct=expit((ratio-18.)*.36)
    lifts=_db(a)
    # For interpolation, keep only local maxima. Log amplitude is close
    # to parabolic at the top of a windowed sinusoid.
    peaks=(a[:,1:-1]>a[:,:-2])&(a[:,1:-1]>=a[:,2:])
    peaks=np.pad(peaks,((0,0),(1,1)))
    lo=np.roll(lifts,1,axis=1)
    hi=np.roll(lifts,-1,axis=1)
    offset=.5*(hi-lo)/np.maximum(1e-5,2*lifts-lo-hi)
    offset=offset.clip(-.5,.5)
    freq=f+hz*offset
    # Look for missing fundamentals as well as loud first harmonics.
    scored=lifts+.60*ratio.clip(-10,28)
    cand=[]
    T=np.arange(n)[:,None]
    for count,h in ((7,1),(4,2),(3,3)):
        stop=round(850*h/hz)+1
        good=peaks[:,:stop]&(freq[:,:stop]>=84*h)
        ix=np.argpartition(-np.where(good,scored[:,:stop],-300.),count,axis=1)[:,:count]
        cand.append(np.where(good[T,ix],freq[T,ix]/h,0.))
    f0=np.column_stack(cand)
    # Follow the strongest peak near each predicted overtone.
    partial=f0[:,:,None]*H
    idx=np.rint(partial/hz).astype('i').clip(0,len(f)-1)
    best=np.zeros(idx.shape,'i')
    high=np.zeros(idx.shape,'f')
    t=T[:,:,None]
    for j in (-3,-2,-1,0,1,2,3):
        k=(idx+j).clip(0,len(f)-1)
        v=a[t,k]*peaks[t,k]
        update=v>high
        np.copyto(best,k,where=update)
        np.maximum(high,v,out=high)
    pf=freq[t,best]
    # More tolerance in the highest partials during slides or vibrato.
    error=(pf-partial)/(7.+partial*.004)
    match=np.exp(-.5*error**2)*(partial<.48*SR)
    amp=high*match
    rs=ratio[t,best].clip(-25,65)
    rs=np.where(amp<1.e-10,-25.,rs)
    # An interpolated F0 from all aligned harmonics. Weight the first
    # few most, as the upper partials scatter widely during consonants.
    w=amp**.52*match*expit(.30*(rs-9.))/H**.27
    f0=np.where(w.sum(2)>1.e-6,(w*pf/H).sum(2)/(w.sum(2)+1.e-12),f0)
    notes=69+12*np.log2(np.maximum(f0,1.)/440.)
    # At a stationary sinusoid, forward and backward phase increments
    # cancel. Test that invariant at several time separations. This also
    # works away from exact FFT-bin centers and avoids octave assumptions.
    z=m[t,best]
    phase=(z.conj()**2)/(high+1.e-10)
    rigid=0.
    for lag in (4,7,9,12):
        pre=all_m[margin+t-lag,best]
        post=all_m[margin+t+lag,best]
        norm=.5*(abs(pre)**2+abs(post)**2)
        rigid=rigid+(pre*post*phase).real/np.maximum(norm+1.e-10,.56*high)
    fixed=_clip((.25*rigid-.20)/.76)
    # Mid-side evidence for breath, sibilants and vowel onsets in bands.
    den=FFT/len(block[0,0])*1.5
    energies=[]
    for low,top in ((90,420),(420,1050),(1050,2800),(2800,5500)):
        sl=slice(int(low/hz),int(top/hz))
        u=a[:,sl]
        x=direct[:,sl]
        energies.extend((u.sum(1),(x*u).sum(1),(x*x*u).sum(1)))
    bands=_db(np.column_stack(energies)/den).reshape(n,4,3)
    return dict(f0=notes,db=_db(amp),rs=rs,match=match,bands=bands,fixed=fixed)


def _intonation(mid,side):
    """Conservative tuning and key priors when no pitch bank was supplied."""
    width=2400
    nfft=4096
    hop=round(4*DT*SR)
    samples=np.pad(np.column_stack([mid,side]),((width//2,width//2),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(samples,width,axis=0)[::hop]
    taper=np.hanning(width).astype('f')
    peaks=[]
    for start in range(0,len(frames),128):
        z=fft.rfft(frames[start:start+128]*taper,nfft,axis=-1,workers=1)
        a=(abs(z[:,:,:round(1150*nfft/SR)])**2).sum(1)
        h=a[:,1:-1]
        t,k=np.where((h>a[:,:-2])&(h>=a[:,2:])&(h>.017*a.max(1)[:,None]))
        k+=1
        l,c,r=np.log(a[t[:,None],k[:,None]+np.arange(-1,2)]+1.e-9).T
        hz=(k+.5*(r-l)/np.maximum(1.e-6,2*c-l-r))*SR/nfft
        keep=(hz>83.)&(hz<1050.)
        tone=69+12.*np.log2(hz/440.)
        weight=(a[t,k]/(a.max(1)[t]+.001))**.72
        peaks.append(np.column_stack([t[keep]+start,tone[keep],weight[keep]]))
    t,p,w=np.concatenate(peaks).T
    t=t.astype(int)
    n=len(frames)
    def pool(val):
        return _gf(np.bincount(t,weights=w*val,minlength=n),95.,mode='nearest')
    cosine=pool(np.cos(2*np.pi*p))
    sine=pool(np.sin(2*np.pi*p))
    raw=np.arctan2(sine,cosine)/(2*np.pi)
    good=np.hypot(sine,cosine)>np.maximum(.01,.20*pool(1.))
    if good.any():
        median=np.angle(np.mean(np.exp(2j*np.pi*raw[good])))/(2*np.pi)
        wrapped=median+(raw[good]-median+.5)%1.-.5
        shift=np.interp(np.arange(n),np.flatnonzero(good),wrapped)
    else:
        shift=np.zeros(n)
    key=p-shift[t]
    bins=12*t+np.rint(key).astype(int)%12
    hits=w*np.exp(-.5*((key-np.rint(key))/.24)**2)
    chroma=np.bincount(bins,weights=hits,minlength=12*n).reshape(n,12)
    # Integrate in coarse blocks, then interpolate the local tonal context.
    groups=np.add.reduceat(chroma,np.arange(0,n,10),axis=0)
    profile=_gf(groups,21.,axis=0,mode='nearest')
    profile=np.sqrt(profile/(profile.sum(1,keepdims=True)+1.e-8))
    tones=np.arange(12)
    # Any seven consecutive positions in the circle of fifths form a
    # diatonic collection. Limit the prior for partial or ambiguous keys.
    sets=((7*(tones[None,:]-tones[:,None]))%12<7).astype(float)
    mass=profile@sets.T
    soft=np.exp(13.*(mass-mass.max(1,keepdims=True)))
    support=soft@sets/soft.sum(1,keepdims=True)
    scale=support[np.arange(n)//10][:,np.arange(32,85)%12]
    return dict(shift=shift.astype('f'),scale=scale.astype('f'))


def observe(folder, *, compact=False):
    """Measure peak frequency, strength, directness and overtone support.

    Set compact=True for a smaller, reusable contour bank. Both forms
    can be saved using np.savez and passed to infer as observed.
    """
    folder=Path(folder)
    path=folder if folder.is_file() else folder/'choir.wav'
    try:
        rate,x=wavfile.read(path,mmap=True)
    except ValueError:
        rate,x=wavfile.read(path)
    if not len(x):
        raise ValueError('empty recording')
    duration=float(len(x)/rate)
    if x.ndim==1:x=x[:,None]
    y=x[:,:2].astype('f')
    if x.dtype.kind=='u':y-=float(1<<(8*x.itemsize-1))
    if y.shape[1]==1:
        return dict(mono=True,duration=duration)
    if not np.isfinite(y).all():
        raise ValueError('audio contains non-finite samples')
    y=signal.resample_poly(y,SR,rate,axis=0)
    y/=max(float(np.max(abs(y))),1.e-10)
    m=.5*(y[:,0]+y[:,1])
    s=.5*(y[:,0]-y[:,1])
    stereo=float(np.sqrt((s*s).mean()/((m*m).mean()+1.e-12)))
    if stereo<.028:
        return dict(mono=True,duration=duration)
    width=864
    margin=12
    pad=width//2+margin*round(SR*DT)
    frames=np.lib.stride_tricks.sliding_window_view(
        np.pad(np.column_stack([m,s]),((pad,pad),(0,0))),width,axis=0)[::round(SR*DT)]
    taper=(4*np.hanning(width)/width).astype('f')
    bank={}
    size=len(frames)-2*margin
    for j in range(0,size,192):
        for k,v in _spectrum(frames[j:j+192+margin*2]*taper,margin).items():
            if k not in bank:
                bank[k]=np.empty((size,)+v.shape[1:],v.dtype)
            bank[k][j:j+len(v)]=v
    bank.update(mono=False,duration=duration,stereo=stereo)
    if folder.is_dir() and (folder/'evidence.npz').is_file():
        with np.load(folder/'evidence.npz') as e:
            if 'scale' in e and 'shift' in e:
                scale,shift=e['scale'],e['shift']
                if (shift.ndim==1 and len(shift) and scale.shape==(len(shift),53)
                        and abs(len(shift)*.04-duration)<.1
                        and np.isfinite(scale).all() and np.isfinite(shift).all()):
                    bank.update(scale=scale,shift=shift)
    if 'shift' not in bank:
        bank.update(_intonation(m,s))
    return contour(bank) if compact else bank


def _stationary(f,weight,fixed):
    """Carry rigid partials back to the key strike of a decaying tone.

    A new piano attack has no phase history. If multiple partials become
    stationary in the next few frames at *the same measured F0*, discount
    the initial transient as well. Work in blocks to bound memory use.
    """
    stability=(weight*fixed).sum(2)/(weight.sum(2)+.01)
    richness=(weight>.16).sum(2)
    evidence=_clip((stability-.46)/.25)*_clip((richness-1.)/2.)
    index=np.rint((f-35.)*8.).astype(int).clip(0,408)
    out=np.zeros_like(weight[:,:,0])
    margin=16
    for start in range(0,len(f),512):
        left=max(0,start-margin)
        right=min(len(f),start+512+margin)
        sl=slice(left,right)
        raster=np.zeros((right-left,409),'f')
        t=np.arange(len(raster))[:,None]
        np.maximum.at(raster,(t,index[sl]),evidence[sl])
        close=_maximum(_maximum(raster,3,axis=1),2*margin+1,axis=0)
        use=slice(start-left,start-left+512)
        out[start:start+512]=close[t,index[sl]][use]
    return out,stability


def _peaks(obs):
    """Compare coherent close harmonics, allowing a neutralized root."""
    db,rs,match,bands=(obs[k] for k in ('db','rs','match','bands'))
    f=obs['f0']
    ref=float(np.percentile(bands[:,:,0].max(1),90))
    db=db-ref
    # An electric bass often has a sharp centered fundamental.
    # Demand related overtones and evidence outside its usual register.
    reference=np.array([16,20,22,23,24,24,25,25,25,25],'f')
    power=expit(.30*(db+reference))*match**.63
    fixed=obs['fixed']
    power*=1.-.46*_clip((fixed-.11)/.62)
    center=expit(.38*(rs-20.))
    direct=power*center
    partials=power*(.16+.29*expit(.45*(rs-8.))+.55*center)
    # A cluster of consecutive partials is a stronger cue than the
    # same energy confined to every other partial of a subharmonic.
    folded=partials*np.array([1.35,.94,.85,.74,.66,.59,.54,.50,.45,.40],'f')
    odd=folded[:,:,::2].sum(2)
    even=folded[:,:,1::2].sum(2)
    first=partials[:,:,0]
    direct_high=(direct[:,:,1:]*np.array([1.,.88,.81,.74,.66,.56,.49,.43,.40],'f')).sum(2)
    bright=expit(.29*(db[:,:,0]+9.))*(.2+.8*expit(.45*(rs[:,:,0]-13.)))
    sharp=(odd+even)*.42+.48*np.minimum(odd,even)+.32*first+.34*bright
    sharp+=.28*_clip(direct_high)
    sharp-=.46*expit((48.-f)/1.4)*(1.-_clip(direct_high-.63))
    sharp-=.36*_clip((f-75.)/5.)
    sharp=np.where(f>0,sharp,-5.)
    # A close vowel, consonant or breath can illuminate any of these
    # bands. Broad activity without direct pitched peaks is insufficient.
    d=bands[:,:,2]
    isolation=d-bands[:,:,0]
    near=expit((isolation+np.array([5.,4.,3.,3.]))/.94)*expit((d-ref+np.array([18.,23.,30.,34.]))/2.8)
    diffuse=near@np.array([.26,.24,.27,.23])
    strong=direct_high+.70*direct[:,:,0]
    strong*=expit((f-46.)*.65)
    strong*=.50+.5*_clip(odd)
    key,rigid=_stationary(f,partials,fixed)
    sharp-=.76*np.maximum(0.,sharp)*key
    strong*=1.-.92*key
    return dict(sharp=sharp,direct=direct_high,strong=strong,rigid=rigid,key=key,
                weight=partials,ref=ref,near=near,field=diffuse)


def _voicing(obs,ix,idx,track,alive,rigid):
    """Require a moving harmonic family, beyond a narrow centered peak.

    Summed harmonic energy relative to the whole centered field rejects
    consonants and drum bursts. A stationary, decaying keyboard can also
    concentrate in a harmonic family, but has little F0 motion and high
    phase stability. Smooth over the phrase to retain softer vowels.
    """
    mask=alive.astype(float)
    power=10.**(.10*obs['db'][ix,idx])
    narrow=expit(.36*(obs['rs'][ix,idx]-18.))
    energy=power*narrow**2
    total=energy.sum(1)
    field=(10.**(.10*obs['bands'][:,:,2])).sum(1)
    coverage=total/(field+1.e-10)
    richness=(total-energy.max(1))/(total+1.e-10)
    fixed=.36*(energy*obs['fixed'][ix,idx]).sum(1)/(total+1.e-10)+.64*rigid
    live=_avg(mask,.06)+1.e-7
    mean=_avg(mask*track,.06)/live
    variance=_avg(mask*track**2,.06)/live-mean**2
    motion=np.sqrt(np.maximum(0.,variance))
    clear=_clip((coverage-.10)/.21)
    family=_clip((richness-.002)/.020)
    drift=_clip((motion-.048)/.110)
    mobile=_clip((.68-fixed)/.44)
    periodic=mask*clear*family*drift*mobile
    phrase=_clip((_avg(periodic,.34)-.042)/.102)
    steady=_avg(mask*(1.-drift)*_clip((fixed-.39)/.31),.08)
    singing=phrase*(1.-.93*_clip((steady-.12)/.48))
    singing*=.16+.84*_clip((coverage-.085)/.20)
    return singing,coverage,fixed


def _path(obs,stats):
    f=obs['f0']
    v=stats['sharp']
    field=stats['field']
    ix=np.arange(len(f))
    anchor=_avg(_clip(stats['strong'].max(1)-.18),.16)
    isolated=_avg(field,.17)
    close=_clip((.43*anchor+.57*isolated-.22)/.22)
    broad=_clip((_avg(close,.64)-.16)/.35)
    # Estimate the useful register from unambiguous overtone clusters.
    use=(broad>.7)&(stats['strong'].max(1)>1.35)
    j=v.argmax(1)
    trusted=f[ix[use],j[use]]
    median=float(np.median(trusted)) if len(trusted) else 60.
    spread=max(4.5,float(1.5*np.median(abs(trusted-median)))) if len(trusted) else 6.
    prior=np.minimum(.94,.070*((f-median)/spread)**2)
    emission=v-.53-prior-.57*(1.-broad[:,None])-.19*(1.-close[:,None])
    emission+=.32*field[:,None]+.16*_clip(stats['direct'])-.14
    emission=np.column_stack([np.zeros(len(f),'f'),emission.astype('f')])
    pp=np.column_stack([np.zeros(len(f),'f'),f])
    # Max-sum continuous F0 path. Gaps cost less than abrupt octave jumps.
    ptr=np.zeros_like(pp,dtype='i')
    best=emission[0]
    for a in range(1,len(f)):
        delta=np.abs(pp[a,:,None]-pp[a-1,None,:])
        cost=np.minimum(2.15,.39*delta+.15*delta**2)
        cost[0]=.74
        cost[:,0]=1.04
        cost[0,0]=0.
        prev=best-cost
        ptr[a]=prev.argmax(1)
        best=prev.max(1)+emission[a]
    path=np.zeros(len(f),'i')
    path[-1]=best.argmax()
    for a in reversed(range(1,len(f))):
        path[a-1]=ptr[a,path[a]]
    alive=path>0
    idx=np.maximum(0,path-1)
    def sample(y):
        return y[ix,idx]
    strength=sample(stats['strong'])
    gate=alive*_clip((.54*broad+.46*close-.125)/.44)
    gate=np.maximum(gate,alive*_clip(1.35*broad)*_clip((strength-.49)/.66))
    track=sample(f)
    source,periodicity,fixed=_voicing(obs,ix,idx,track,alive,sample(stats['rigid']))
    source*=1.-.95*sample(stats['key'])
    gate*=source
    # An accompaniment strike can mask the voice for several cycles.
    # Use its own energy rise to avoid calling the return a new syllable.
    instrument=(stats['key']*stats['weight'].sum(2)).max(1)
    rise=_clip((instrument-_shift(instrument,-7)-1.5)/2.7)
    strike=_maximum(rise,19,origin=8)
    return dict(track=track,strike=strike,gate=gate,source=source,
                periodicity=periodicity,fixed=fixed,broad=broad,field=field,confidence=strength,
                weight=sample(stats['weight']),mask=alive,db=sample(obs['db']),rs=sample(obs['rs']),
                near=stats['near'],ref=stats['ref'],median=median,spread=spread)


def contour(observed):
    """Project the full peak bank to the measured vocal path for fast reuse."""
    if observed['mono'] or 'track' in observed:
        return observed
    obs=observed if isinstance(observed,dict) else dict(observed)
    result=_path(obs,_peaks(obs))
    for key in ('mono','duration','stereo','scale','shift'):
        if key in obs:
            result[key]=obs[key]
    return result


def _timing(obs,path,pulse):
    """Weight acoustic transitions by optional beat proximity."""
    n=len(path['track'])
    t=np.arange(n)*DT
    if pulse is None:
        return dict(phase=np.full(n,.45),guide=np.zeros(n),reference=None)
    g=np.asarray(pulse.get('grid',[]),float)
    if (g.ndim!=1 or len(g)<2 or not np.isfinite(g).all() or np.any(np.diff(g)<=0.)
            or g[-1]<=0. or g[0]>=float(obs['duration'])):
        return _timing(obs,path,None)
    def col(key,default):
        v=np.asarray(pulse.get(key,np.full(len(g)-1,default)),float)
        if v.shape!=(len(g)-1,) or not np.isfinite(v).all():
            raise ValueError('invalid pulse field '+key)
        return _clip(v)
    primary=col('primary',.5)
    lead=col('lead_attack',0.)
    stamps=g[:-1]
    nearest=(np.searchsorted(stamps,t-.025)).clip(0,len(stamps)-1)
    phase=np.zeros(n)
    guide=np.zeros(n)
    for j in [nearest,np.maximum(0,nearest-1)]:
        delta=t-.025-stamps[j]
        support=np.exp(-.5*(delta/(.29*np.diff(g)[j].clip(.095,.28)))**2)
        phase=np.maximum(phase,support*(.60+.40*primary[j]))
        guide=np.maximum(guide,support*lead[j])
    return dict(phase=phase,guide=guide,reference=(g,primary,lead))


def _reattack(path,live,tone):
    """Same-pitch cues that can be hidden by a saturated harmonic score.

    The pressure envelope tests for a brief interruption. Independently,
    an abrupt formant change between two otherwise stable vowel shapes
    can mark another syllable without an intervening breath.
    """
    power=10.**(.10*path['db'])*(.14+.86*expit((path['rs']-15.)*.33))
    power*=live[:,None]
    pressure=_avg(np.maximum(_db(power.sum(1)),path['ref']-45.),.013)
    dip=np.minimum(_shift(pressure,-10),_shift(pressure,10))-pressure
    shape=power**.40
    shape=_avg(shape/(np.linalg.norm(shape,axis=1,keepdims=True)+.00001),.021)
    def change(i,j):
        return ((_shift(shape,i)-_shift(shape,j))**2).sum(1)
    stable=change(-13,-5)+change(5,13)
    color=_clip((change(-7,7)-.08)/.37)*_clip((.26-stable)/.20)*_clip((change(-3,3)-.05)/.23)
    sustained=_clip((np.minimum(_shift(path['gate'],-10),_shift(path['gate'],10))-.3)/.35)
    similar=_clip((1.3-abs(_shift(tone,-8)-_shift(tone,8)))/.57)
    return np.maximum(_clip((dip-5.)/7.5),.85*color)*sustained*similar*(1.-.75*path['strike'])


def _cues(obs,path,pulse):
    """Novelty of the vocal tract envelope and detuned F0 around each frame."""
    timing=_timing(obs,path,pulse)
    live=path['mask']*_clip(path['source']/.55)
    track=path['track']
    n=len(live)
    i=np.arange(n)
    if 'shift' in obs:
        shift=obs['shift'][np.minimum(i//4,len(obs['shift'])-1)]
    else:
        shift=0.
    x=track-shift
    loud=path['weight']*(.16+.84*expit((path['rs']-13.)*.36))
    shape=_avg(loud*live[:,None],.023)
    amp=np.sqrt((shape*shape).sum(1))
    vec=shape/(amp[:,None]+.02)
    tone=_avg(x*live,.044)/np.maximum(.01,_avg(live,.044))
    precision=_clip((path['confidence']-.2)/1.15)
    focus=path['gate']*(.68+.32*precision)
    voice=_avg(focus,.022)
    before=_shift(voice,-9)
    after=_shift(voice,8)
    trough=_minimum(voice,5)
    dip=_clip((np.minimum(before,after)-trough)/.50)
    rise=_clip((after-_shift(voice,-3))/.55)
    change=_clip((abs(_shift(tone,7)-_shift(tone,-7))-.55)/1.58)
    jump=change*_clip(np.minimum(before,after)/.38)
    color=_clip((((_shift(vec,7)-_shift(vec,-7))**2).sum(1)-.11)/.82)
    a=np.log(amp+.11)
    attack=_clip((_shift(a,6)-_shift(a,-2)-.18)/1.19)
    closing=_clip((_shift(a,-8)-_shift(a,-2)-.19)/1.03)
    breath=path['near'][:,2:].mean(1)
    fricative=_clip((_shift(breath,-4)-_shift(breath,8)+.07)/.76)
    hit=_avg(_clip(.46*rise+.21*attack+.17*dip+.13*color+.13*fricative+.16*jump),.014)
    repeat=_avg(_clip(.28*rise+.30*dip+.27*attack+.17*closing+.36*color+.12*fricative-.10),.014)
    repeat*=1.-.22*path['strike']
    repeat=np.maximum(repeat,_reattack(path,live,tone))
    return dict(**timing,x=x,live=live,tone=tone,voice=voice,focus=focus,hit=hit,
                jump=jump,repeat=repeat,precise=precision)


def _vowels(path,cues,pp,prior):
    """A short, independently pitched nucleus can occupy very little of a
    beat between consonants. A bounded event likelihood rewards its own
    acoustic evidence even if only a fraction of the beat is periodic.
    """
    x=cues['x']
    n=len(x)
    events=np.zeros((n,len(pp)),'f')
    voiced=cues['focus']>.27
    spans=np.flatnonzero(np.diff(np.r_[0,voiced,0])).reshape(-1,2)
    for j,(a,b) in enumerate(spans):
        width=b-a
        if not 4<=width<15:continue
        left=a-spans[j-1,1] if j else a
        right=spans[j+1,0]-b if j+1<len(spans) else n-b
        if min(left,right)<4:continue
        sl=slice(a,b)
        field=path['field'][sl].mean()
        energy=path['confidence'][sl].mean()
        attack=cues['hit'][max(0,a-7):a+5].max()
        evidence=_clip((field-.22)/.22)*_clip((energy-.32)/.51)
        confirmed=_clip((attack-.36)/.40)*_clip((cues['focus'][sl].mean()-.35)/.37)
        isolated=_clip((min(left,right)-3.)/5.)
        active=evidence*confirmed*(.42+.58*isolated)*_clip((15-width)/5.)
        if active<=0.:continue
        w=cues['focus'][sl]
        fit=np.exp(-.5*((x[sl,None]-pp)/.84)**2)
        shape=w@fit/(w.sum()+1.e-8)
        support=np.maximum(0,shape+.73*prior[a])
        peak=_clip((shape.max()-.34)/.36)
        events[sl]=7.55*active*peak*support/width
    return events


def _emissions(obs,path,cues,scale,activity):
    """Decode note targets separately from glides in the measured pitch."""
    pp=np.arange(37,85)
    f=cues['x']
    n=len(f)
    if 'scale' in obs and obs['scale'].shape[1]==53:
        tuning=obs['scale'][np.minimum(np.arange(n)//4,len(obs['scale'])-1),5:]
    else:
        tuning=.66
    offset=f[:,None]-pp
    # Allow detuning and vibrato, but avoid paying quadratic costs for
    # occasional octave errors or unpitched consonants.
    near=np.exp(-.5*(offset/.76)**2)
    likelihood=1.35*near+.31*np.exp(-.5*(offset/1.8)**2)
    data=cues['focus'][:,None]
    prior=scale*(tuning-.94)-.023*np.minimum(4.,((pp-path['median'])/path['spread'])**2)
    emission=(likelihood-.52+prior+activity)*data-.235*(1.-data)
    # A rest is likelier when a note is both masked and distant from
    # independent, close harmonics within the phrase.
    emission-=.30*(1.-path['broad'][:,None])+.21*(1.-path['gate'][:,None])
    v=np.column_stack([np.zeros(n),emission]).astype('f')
    support=_clip((_avg(cues['focus'],.060)-.05)/.36)
    gap=.29*support[:,None]*(1.-data)
    clear=cues['focus']*_clip((path['confidence']-.22)/.57)
    pickup=.40*cues['guide'][:,None]*clear[:,None]*near
    v[:,1:]+=gap+pickup+_vowels(path,cues,pp,np.broadcast_to(prior,near.shape))
    return pp,v


def _targets(obs,path,cues,*,inertia=1.,scale=.48,activity=0.,guidance=.28):
    """Decode note targets separately from glides in the measured pitch."""
    pp,v=_emissions(obs,path,cues,scale,activity)
    n=len(v)
    # Use a minimum duration to distinguish repeated glides through a
    # semitone from a separate voiced attack.
    duration=9
    cost=np.abs(pp[:,None]-pp[None,:])
    switch=np.empty((len(pp)+1,len(pp)+1),'f')
    switch[1:,1:]=(5.12+.25*cost.clip(0,10)+.28*np.maximum(0,cost-8)+1.8*(cost==1))
    switch[0]=2.74
    switch[:,0]=2.86
    np.fill_diagonal(switch,100.)
    segments=np.flatnonzero(np.diff(np.r_[0,_maximum(path['gate'],61)>.18,0])).reshape(-1,2)
    result=np.zeros(n,'i')
    weak=_clip(.24*cues['phase']+.32*cues['hit']+.16*cues['jump']+guidance*cues['guide'])
    for start,stop in segments:
        size=stop-start
        values=v[start:stop]
        sums=np.vstack([np.zeros(len(pp)+1,'f'),values.cumsum(0)])
        ptr=np.full((size+1,len(pp)+1),-1,'i')
        best=np.full(ptr.shape,-1000.,'f')
        best[0,0]=0.
        for b in range(1,size+1):
            best[b]=best[b-1]+values[b-1]
            if b<duration: continue
            a=b-duration
            k=start+a
            change=inertia*(1.-.74*weak[k])*switch
            change[0,1:]=switch[0,1:]*.89*inertia
            options=best[a]-change
            gain=options.max(1)+sums[b]-sums[a]
            select=gain>best[b]
            ptr[b]=np.where(select,options.argmax(1),-1)
            best[b]=np.where(select,gain,best[b])
        j=int(best[-1].argmax())
        b=size
        while b:
            prev=ptr[b,j]
            a=b-(duration if prev>=0 else 1)
            if j:result[start+a:start+b]=pp[j-1]
            if prev>=0:j=prev
            b=a
    return result


def _slurs(events,path,cues):
    """Suppress short intermediate steps in one continuous portamento.

    Require moving F0 throughout, a continuous pressure envelope, stable
    harmonic shape, and a lack of independent syllable articulation.
    """
    if len(events)<2:
        return events
    f=cues['tone']
    speed=_shift(f,4)-_shift(f,-4)
    trend=_avg(f,.074)
    slow=_shift(trend,6)-_shift(trend,-6)
    amplitude=10.**(.04*path['db'])
    norm=np.linalg.norm(amplitude,axis=1)
    profile=amplitude/(norm[:,None]+1.e-8)
    out=[]
    i=0
    while i<len(events)-1:
        a,b,p=events[i]
        if b-a<26:
            out.append(events[i])
            i+=1
            continue
        j=i+1
        while j<min(i+6,len(events)) and events[j][1]-events[j][0]<25:
            j+=1
        if j==len(events):
            out.append(events[i])
            i+=1
            continue
        u,v,q=events[j]
        count=j-i-1
        change=np.sign(q-p)
        if (u-b>46 or count>4 or not change or (count and abs(q-p)<3)
                or any(events[k][1]!=events[k+1][0] for k in range(i,j))
                or any((events[k+1][2]-events[k][2])*change<=0 for k in range(i,j))):
            out.append(events[i])
            i+=1
            continue
        sl=slice(b-5,u+6)
        stable=(np.linalg.norm(profile[sl].mean(0))>.963 and
                np.percentile(norm[sl],15)>.66*np.percentile(norm[sl],85))
        connected=(path['gate'][sl].mean()>.78 and stable and
                   cues['repeat'][sl].max()<.25 and cues['hit'][sl].max()<.40)
        if count:
            rate=speed[b:u]*change
            connected&=(np.percentile(rate,15)>.25 and np.min(rate)>.0)
        elif b-a<42 or v-u<42:
            connected=False
        if connected:
            # On a small shift, a vibrato crest can cross the nearest
            # semitone long before the pitch center actually moves.
            small=abs(q-p)==1 and min(b-a,v-u)>60
            span,inner,reach=(56,31,36) if small else (32,10,27)
            pitch,rate=(trend,slow) if small else (f,speed)
            left=np.median(pitch[max(a,b-span):b-inner])
            right=np.median(pitch[u+inner:min(v,u+span)])
            lo=max(a+15,b-reach)
            hi=min(v-15,u+reach)
            through=(pitch[lo:hi]-.5*(left+right))*change
            crossing=np.flatnonzero((through[:-1]<=0.)&(through[1:]>0.))
            if len(crossing):
                choices=lo+crossing+1
                split=int(choices[np.argmax(change*rate[choices])])
                out.append([a,split,p])
                events[j]=[split,v,q]
                i=j
                continue
        out.append(events[i])
        i+=1
    return out+[events[-1]]


def _cuts(track,path,cues,*,retrigger=.64):
    edges=np.flatnonzero(np.diff(np.r_[0,track,0]))
    events=[]
    strength=cues['repeat']+.15*cues['phase']+.19*cues['guide']
    for a,b in zip(edges,edges[1:]):
        if track[a]==0: continue
        points=[a,b]
        if b-a>=22:
            pk,_=signal.find_peaks(strength[a:b],height=retrigger,distance=14)
            for p in pk:
                k=a+p
                if p<10 or b-k<9:continue
                if cues['repeat'][k]<.35: continue
                points.append(k)
        points.sort()
        for left,right in zip(points,points[1:]):
            events.append([left,right,int(track[a])])
    # A short lapse of the tracker should not split the same pitch on
    # both sides unless supported by an independent articulation.
    grouped=[]
    for a,b,m in events:
        if grouped:
            u,v,q=grouped[-1]
            if m==q and 0<a-v<11 and strength[v:a+2].max()<retrigger:
                grouped[-1][1]=b
                continue
        grouped.append([a,b,m])
    return _slurs(grouped,path,cues)


def _events(cuts,obs,cues,path,*,snap=.80,tail=1.):
    total=float(obs['duration'])
    reference=cues['reference']
    notes=[]
    for a,b,m in cuts:
        start=a*DT
        stop=b*DT
        if reference is not None:
            grid,primary,lead=reference
            # Prefer measured attacks near strong subdivisions. A clearly
            # displaced vocal attack remains free to leave the grid.
            near=grid[:-1]
            dt=np.diff(grid).clip(.095,.28)
            score=np.abs(near+.027-start)/dt-.145*primary-.13*lead
            j=score.argmin()
            if abs(start-near[j])<.79*dt[j]:
                start+=snap*(near[j]-start)
            k=np.abs(grid-stop-.016).argmin()
            if grid[k]>start+.055:
                stop+=snap*(grid[k]-stop)
        start=max(0.,start)
        stop=min(total,stop)
        if stop<start+.048:stop=min(total,start+.06)
        if notes:
            previous=notes[-1]
            if start<previous['start']+.056:
                start=max(a*DT,previous['start']+.059)
            if start<=previous['end']+.191*tail:
                previous['end']=start
        if stop>start+.047:
            notes.append(dict(part='V',midi=m,start=start,end=stop))
    for r in notes:
        for k in ('start','end'):r[k]=round(float(r[k]),5)
    return notes


def _flex(obs,path,cues,*,lag=.025,inertia=1.,scale=.48,activity=0.,guidance=.28,
          retrigger=.64,tail=1.,snap=.94):
    g,primary,guide=cues['reference']
    n=len(g)-1
    f=cues['x']
    pp,raw=_emissions(obs,path,cues,scale,activity)
    sums=np.vstack([np.zeros(len(pp)+1),raw.cumsum(0,dtype=float)]).astype('f')
    distance=np.abs(pp[:,None]-pp[None,:])
    switch=np.empty((len(pp)+1,len(pp)+1),'f')
    switch[1:,1:]=5.4+.22*distance.clip(0,10)+.28*np.maximum(0,distance-8)+1.2*(distance==1)
    switch[0]=2.40
    switch[:,0]=2.86
    np.fill_diagonal(switch,0.)
    step=np.diff(g).clip(.08,.25)
    fractions=np.linspace(-1.,1.,7)
    scope=np.r_[step,step[-1]]
    shifts=fractions[None,:]*np.minimum(.062,.39*scope[:,None])
    positions=np.rint((g[:,None]+lag+shifts)/DT).astype(int).clip(0,len(f))
    sample=np.minimum(positions[:-1],len(f)-1)
    cue=.20*primary[:,None]+.36*cues['hit'][sample]+.19*cues['jump'][sample]+guidance*guide[:,None]
    bonus=_clip(cue)
    dim=len(fractions)
    states=len(pp)+1
    best=np.full((dim,states),-1.e5,'f')
    best[:,0]=0.
    history=np.zeros((n,dim,states),'i')
    # Boundary phases and tone can both change. Factor the predecessor
    # search so the quadratic pitch transition sees only one phase axis.
    label=np.arange(states)[None]
    reg=(.68*fractions**2).astype('f')
    smooth=.23*(fractions[:,None]-fractions[None,:])**2
    for i in range(n):
        penalty=inertia*switch*(1.-.79*bonus[i,:,None,None].astype('f'))
        penalty[:,0,1:]=switch[0,1:]*inertia
        score=best[:,None,:]-penalty
        choice=score.argmax(2)
        prev=score.max(2)-sums[positions[i]]-reg[:,None]
        length=(positions[i+1,:,None]-positions[i,None,:])
        jump=smooth+np.maximum(0.,7.-length)*.88
        opt=prev[None]-jump[:,:,None]
        index=opt.argmax(1)
        history[i]=index*states+choice[index,label]
        best=opt.max(1)+sums[positions[i+1]]
    ptr=np.zeros(n+1,'i')
    ptr[n]=int(best.argmax())
    for i in reversed(range(n)):
        ptr[i]=history[i].ravel()[ptr[i+1]]
    pitch=np.r_[0,pp][ptr[1:]%states]
    boundaries=positions[np.arange(n+1),ptr//states]
    # A second syllable at the same F0 has direct formant or energy
    # novelty, even when the path stays in the same semitone state.
    around=(boundaries[:-1,None]+np.arange(-7,8)).clip(0,len(f)-1)
    align=np.exp(-.5*((around*DT-g[:-1,None]-lag)/(.28*step[:,None]))**2)
    attack=(cues['hit'][around]*align).max(1)
    repeat=(cues['repeat'][around]*align).max(1)
    renewal=_clip(.47*repeat+.51*guide+.14*attack+.040*primary)
    # A grid by itself supplies no articulation estimates.
    if not np.any(guide):
        renewal=np.maximum(renewal,.89*repeat+.11*attack)
    repeat_cut=(renewal>=retrigger)&(repeat>.15)
    previous=np.r_[0,pitch[:-1]]
    edges=np.r_[np.flatnonzero((pitch!=previous)|((pitch>0)&repeat_cut)),n]
    total=float(obs['duration'])
    events=[]
    for a,b in zip(edges,edges[1:]):
        if not pitch[a]: continue
        start=boundaries[a]*DT*(1.-snap)+snap*g[a]
        stop=boundaries[b]*DT*(1.-snap)+snap*g[b]
        start=max(0.,float(start))
        stop=min(total,float(stop))
        if stop<start+.04:continue
        if events and 0<start-events[-1]['end']<=1.07*step[a]*tail:
            events[-1]['end']=start
        events.append(dict(part='V',midi=int(pitch[a]),start=start,end=stop))
    for row in events:
        row['start']=round(row['start'],5)
        row['end']=round(row['end'],5)
    return events,dict(pitch=pitch,boundaries=boundaries,renew=renewal)


def _report(rows,path,cues,method):
    # The evidence for a written onset may be delayed by a consonant.
    # Report both the boundary and the first voiced frame within it.
    detail=[]
    f=cues['x']
    for row in rows:
        a=max(0,round(row['start']/DT))
        b=min(len(f),max(a+1,round(row['end']/DT)))
        sl=slice(a,b)
        valid=path['gate'][sl]>.25
        selected=np.flatnonzero(valid)+a
        tol=np.abs(f[selected]-row['midi'])
        if len(selected):
            first=float(selected[0]*DT)
            direct=float(np.mean(path['confidence'][selected]))
            match=float(np.mean(tol<.85))
            center=float(np.median(f[selected]))
        else:
            first=center=None
            direct=match=0.
        cue=slice(max(0,a-4),min(len(f),a+10))
        detail.append(dict(first_voiced=round(first,4) if first is not None else None,
                           voiced=round(float(valid.sum())*DT,3),
                           median_midi=round(center,3) if center is not None else None,
                           strength=round(direct,3),in_pitch=round(match,3),
                           novelty=round(float(cues['hit'][cue].max(initial=0)),3)))
    return dict(method=method,count=len(rows),pulse=cues['reference'] is not None,
                center=round(float(path['median']),2),spread=round(float(path['spread']),2),
                voiced_seconds=round(float(path['gate'].sum())*DT,3),
                note_seconds=round(sum(r['end']-r['start'] for r in rows),3),
                observations=detail)


def infer(folder, *, observed=None, pulse=None, inertia=1., scale=.48,
          activity=0., guidance=.28, retrigger=.64, snap=.94, tail=1.,
          flexible=True, lag=.025):
    """Return monophonic V notes in seconds and JSON-safe acoustic diagnostics.

    Pulse accepts grid plus optional primary and lead_attack arrays, all
    inferred from the recording. Set flexible=False to decode in continuous
    time before snapping, or omit the pulse entirely to use acoustic timing.
    """
    obs=observe(folder,compact=True) if observed is None else contour(observed)
    if not isinstance(obs,dict):
        obs=dict(obs)
    if obs['mono']:
        return [],dict(method='no_stereo_contrast',count=0,voiced_seconds=0.,note_seconds=0.,observations=[])
    path=obs
    cues=_cues(obs,path,pulse)
    options=dict(inertia=inertia,scale=scale,activity=activity,guidance=guidance)
    if flexible and cues['reference'] is not None:
        out,_=_flex(obs,path,cues,lag=lag,retrigger=retrigger,snap=snap,tail=tail,**options)
        mode='stereo_harmonic_pulse'
    else:
        track=_targets(obs,path,cues,**options)
        cuts=_cuts(track,path,cues,retrigger=retrigger)
        out=_events(cuts,obs,cues,path,snap=snap,tail=tail)
        mode='stereo_harmonic_peaks'
    return out,_report(out,path,cues,mode)
