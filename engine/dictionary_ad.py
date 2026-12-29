"""Audio-only repeated-source dictionary for a stereo vocal mixture.

The low-band filter learns repeated, broadband waveform atoms. The stereo
dictionary separately learns recurring directions of narrow tones. All
atoms are estimated per recording, with no singer identity assignments.
"""
from pathlib import Path
from pitch_model import run, SIZE, BOTTOM
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, find_peaks, fftconvolve, resample_poly, sosfiltfilt
from scipy.io import wavfile
from scipy.signal.windows import tukey

DT = .04
RATE = 8000
_BASE = 27
_LIMIT = 108
_MIDI = np.arange(_BASE, _LIMIT)
_PITCH = np.arange(32, 85)
_ROOT = _PITCH - _BASE
_BINS = 6
_HZ = 440.*np.exp2((_MIDI-69.)/12.)

def _clip(x):
    return np.clip(x, 0., 1.)

def _avg(x, sec):
    return gaussian_filter1d(x, sec/DT, axis=0, mode='nearest')

def _db(x):
    return 10*np.log10(np.maximum(x,1.e-12))

def _read(folder):
    fs, x = wavfile.read(Path(folder)/'choir.wav')
    if x.ndim == 1:
        x = x[:,None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    if x.dtype.kind == 'u':
        x = x.astype('f')-float(1 << (8*x.itemsize-1))
    y = resample_poly(x[:,:2].astype('f'), RATE, fs, axis=0)
    return y/max(1.e-8,float(np.max(np.abs(y))))

def _atoms(x, frames):
    """Mine phase-aligned low-band transients. A held sinusoid must fail
    the spectral breadth condition, even when phase recurs perfectly.
    """
    low_rate = 1000
    info = np.zeros(frames, 'f')
    if len(x) < RATE*2:
        return x, info, []
    dec = RATE//low_rate
    y = resample_poly(x.mean(1),1,dec)
    low = sosfiltfilt(butter(4,[35,155],btype='bandpass',fs=low_rate,output='sos'),y).astype('f')
    span = round(low_rate*.26)
    pre = round(low_rate*.08)
    power = uniform_filter1d(low**2,span,mode='reflect')
    ix = find_peaks(low, distance=round(low_rate*.07),height=max(1.e-7,np.percentile(abs(low),93)*.7))[0]
    ix = ix[(ix>=pre)&(ix<len(y)-(span-pre))]-pre
    if len(ix) < 6:
        return x, info, []
    patches = np.lib.stride_tricks.sliding_window_view(low,span)[ix]
    unit = patches/(np.linalg.norm(patches,axis=1,keepdims=True)+1.e-8)
    weights = np.abs(rfft(patches*np.hanning(span).astype('f'),axis=1))**2
    width = (weights.sum(1)**2)/(np.sum(weights**2,axis=1)+1.e-12)
    use = width>9.
    ix, unit, width = ix[use],unit[use],width[use]
    if len(ix)<6:
        return x, info, []
    # Bound memory and the number of comparisons on full concerts.
    if len(ix)>1800:
        sel = np.linspace(0,len(ix)-1,1800).astype(int)
        ix, unit, width = ix[sel],unit[sel],width[sel]
    vote = (unit@unit.T>.72)&(np.abs(ix[:,None]-ix[None,:])>.64*low_rate)
    count = vote.sum(1)
    used = np.zeros(len(ix),bool)
    result = x.copy()
    pad = np.pad(low,(0,span-1))
    block = power[np.minimum(np.arange(len(low))+span//2,len(low)-1)]
    denom = np.sqrt(np.maximum(block,max(1.e-9,np.percentile(power,90)*.022))*span)
    history = []
    window = tukey(span,.20).astype('f')
    for i in np.argsort(-count*np.sqrt(width)):
        if count[i] < 5 or used[i]:
            continue
        members = vote[i]&~used
        if members.sum()<4:
            continue
        atom = np.median(unit[members],axis=0)
        atom /= np.linalg.norm(atom)+1.e-8
        sim = fftconvolve(pad,atom[::-1],mode='valid')/denom
        loc = find_peaks(sim,height=.52,distance=round(.18*low_rate))[0]
        loc = loc[loc<len(low)-span-2]
        strong = loc[sim[loc]>.70]
        if len(strong)<5:
            continue
        # Re-estimate using all of the best aligned occurrences.
        samples = np.lib.stride_tricks.sliding_window_view(low,span)
        norm = samples[strong]/denom[strong,None]
        atom = np.median(norm,axis=0)*window
        atom /= np.linalg.norm(atom)+1.e-8
        amp = samples[loc]@atom
        base = resample_poly(atom,dec,1)
        for at, scale in zip(loc,amp):
            lo = int(at*dec)
            result[lo:lo+len(base)] -= (base*scale)[:,None]
            a,b = max(0,round((at/low_rate)/DT)),min(frames,round(((at+span)/low_rate)/DT))
            if a<b:
                info[a:b] = np.maximum(info[a:b],float(_clip(sim[at])))
        used |= np.min(np.abs(ix[:,None]-loc[None,:]),axis=1)<.13*low_rate
        history.append(dict(matches=len(loc),anchor_count=int(members.sum()),
                            effective_bins=round(float(width[i]),2),
                            median_match=round(float(np.median(sim[loc])),4)))
        if len(history)>=6:
            break
    return result, _avg(info,.055), history

def _grid(x, shift):
    """Complex stereo spectrum on the pitch grid. Sub-bin offsets use
    physical frequencies, independent of which pitch eventually wins.
    """
    width = int(.312*RATE)
    nfft = 8192
    hop = int(RATE*DT)
    n = len(shift)
    pad = np.pad(x, ((width//2,width//2+hop),(0,0)))
    data = np.lib.stride_tricks.sliding_window_view(pad,width,axis=0)[::hop]
    win = np.hanning(width).astype('f')
    power = np.zeros((n,len(_MIDI),_BINS),'f')
    vector = np.zeros((n,len(_MIDI),_BINS,3),'f')
    tune = np.zeros((n,len(_MIDI)),'f')
    focus = np.zeros_like(tune)
    hz = _HZ[:,None]*np.exp2(np.arange(-3,3)[None,:]/(12*_BINS))
    for a in range(0,n,64):
        b = min(n,a+64)
        u = rfft(data[a:b]*win,nfft,axis=2,workers=2)
        L, R = u[:,0],u[:,1]
        k = hz[None,:,:]*np.exp2(shift[a:b,None,None]/12.)*nfft/RATE
        freq = np.clip(k,5,L.shape[1]-7)
        r = np.arange(b-a)[:,None,None]
        # Interpolate power and the entries of the 2x2 cross-spectrum.
        # Complex FFT interpolation would cancel alternate phases.
        p,q = np.abs(L)**2,np.abs(R)**2
        total = p+q
        cross = 2.*L*np.conj(R)
        j = np.floor(freq).astype(int)
        sub = freq-j
        def sample(y):
            return (1.-sub)*y[r,j]+sub*y[r,j+1]
        P = sample(total)
        power[a:b] = P
        vector[a:b] = np.stack([sample(p-q),sample(cross.real),sample(cross.imag)],-1)/(P[:,:,:,None]+1.e-9)
        # Estimate the strongest local maximum and the neighboring leakage.
        goal = k[:,:,3]
        delta = np.arange(-12,13)
        index = np.clip(np.rint(goal).astype(int)[:,:,None]+delta,5,L.shape[1]-6)
        rel = 12*np.log2(index/goal[:,:,None])
        peaks = ((total[r,index]>total[r,index-1]) & (total[r,index]>=total[r,index+1]))
        score = total[r,index]*peaks*np.exp(-.5*(rel/.29)**2)
        top = np.take_along_axis(index,np.argmax(score,axis=2)[:,:,None],axis=2)[:,:,0]
        t = r[:,:,0]
        w1,w2,w3 = [np.log(total[t,top+d]+1.e-10) for d in (-1,0,1)]
        correction = np.clip(.5*(w1-w3)/np.minimum(w1+w3-2*w2,-1.e-7),-.5,.5)
        tune[a:b] = 12.*np.log2((top+correction)/goal)
        shoulders = (total[t,top-4]+total[t,top+4])/(total[t,top]+1.e-8)
        focus[a:b] = _clip((.95-shoulders)/.70)*_clip((w2-.5*(w1+w3)-.035)/.078)*(score.max(2)>.06*P.max(2))
    return dict(power=power,vector=vector,tune=tune,focus=focus)

def _atlas(d):
    """Find recording-specific directions of repeatedly stable tones.

    Normalized stereo vectors are Stokes coordinates. For unit directions
    u and v, (1-u.v)/2 is the fraction of power orthogonal to v.
    """
    power, vectors = d['power'],d['vector']
    u = np.sum(power[:,:,:,None]*vectors,axis=2)/(power.sum(2)[:,:,None]+1.e-8)
    p = power.max(2)
    ref = np.maximum(_avg(p.max(1),.2),np.percentile(p,90)*.002+1.e-8)
    level = _clip((_db(p/ref[:,None])+32.)/21.)
    den = _avg(p,.09)+1.e-8
    mu = _avg(u*p[:,:,None],.09)/den[:,:,None]
    coherence = np.sqrt(np.sum(mu**2,axis=2))
    e = np.clip(d['tune'],-.6,.6)
    mean = _avg(e*p,.09)/den
    spread = np.sqrt(np.maximum(_avg(e*e*p,.09)/den-mean**2,0.))
    precise = _clip((.11-spread)/.085)*_clip((coherence-.74)/.22)
    rigid = precise*(.22+.42*np.exp(-.5*(mean/.12)**2)+.36*d['focus'])
    learn = rigid*level
    affinity = np.zeros_like(power)
    models = []
    for k in range(len(_MIDI)):
        ix = np.flatnonzero(learn[:,k]>.54)
        if len(ix)<10:
            continue
        if len(ix)>360:
            ix = ix[np.linspace(0,len(ix)-1,360).astype(int)]
        v = u[ix,k]
        v = v/(np.linalg.norm(v,axis=1,keepdims=True)+1.e-6)
        f = e[ix,k]
        direction = np.clip(v@v.T,-1,1)
        proximity = np.exp((direction-1)/.089-.5*((f[:,None]-f[None,:])/.045)**2)
        remote = np.abs(ix[:,None]-ix[None,:]) > 2./DT
        degree = np.ones(len(ix))
        for _ in range(4):
            support = (proximity*remote)@(learn[ix,k]*degree)
            pick = np.argmax(support*degree)
            if support[pick]<4.:
                break
            weights = proximity[pick]*learn[ix,k]*degree
            axis = np.sum(v*weights[:,None],axis=0)
            axis /= np.linalg.norm(axis)+1.e-7
            center = float(np.sum(f*weights)/(weights.sum()+1.e-7))
            dist = np.maximum(0.,1.-vectors[:,k]@axis)
            tuning = np.exp(-.5*((e[:,k]-center)/.083)**2)
            reliability = float(_clip((support[pick]-1.)/14.))
            # A projection veto vanishes when either the direction or
            # the frequency differs, preserving overlapping moving voices.
            q = np.exp(-dist/.15)*tuning[:,None]*reliability
            affinity[:,k] = np.maximum(affinity[:,k],q)
            degree[proximity[pick]>.16] = 0.
            models.append(dict(midi=int(_MIDI[k]),offset=round(center,4),
                               direction=np.round(axis.astype(float),4).tolist(),
                               support=round(float(support[pick]),2)))
    return dict(affinity=affinity,rigid=rigid,coherence=coherence,spread=spread,
                level=level,models=models,mean=mean)


def _mlp(power):
    # Map the residual energy back to the 1/6-semitone grid expected by
    # the synthetic-spectrum model. A low-noise floor prevents spurious
    # predictions in silence and in strongly attenuated transients.
    mag = np.sqrt(_avg(power,.043)).reshape(len(power),-1)
    level = mag.max(1)
    reference = max(1.e-8,np.percentile(level,86))
    rel = level/reference
    z = mag/np.maximum(level[:,None],reference*.022)
    spec = -np.ones((len(power),SIZE),'f')
    first=(_BASE-BOTTOM)*_BINS-_BINS//2
    spec[:,first:first+z.shape[1]]=np.maximum(-1,1+np.log(z+1.e-6)*.37)
    return run(spec)*_clip(rel[:,None]/.026),rel

def _residual(d, source):
    p=d['power']
    v=d['vector']
    profile=source['profile']
    # A narrow apex with little temporal change often comes from a
    # struck key. Direction recurrence adds a second, independent check.
    rigid=_avg(d['rigid'],.04)[:,:,None]
    fixed=d['affinity']
    cross=v[:,:,:,1]
    side=np.sqrt(np.maximum(0.,(1.-cross)*.5))
    centered=np.exp(-.5*(side/.114)**2)
    low=_clip((155.-_HZ)/65.)[None,:,None]
    bass=_clip((115.-_HZ)/45.)[None,:,None]
    location=.16+.84*_clip((cross+.4)/1.02)
    tone=(1.-.90*rigid)*(1.-.93*fixed)
    mask=(1.-profile)+profile*location*tone
    center_gate=profile*(.58+.40*source['frames']['lead'][:,None,None])
    projection=(1.-.95*bass)*(1.-.82*low*centered)
    mask*=1.-profile*(1.-projection)
    lift=np.clip((_HZ/350.)**.28,.77,1.89)[None,:,None]
    residual=p*(lift*mask)**2
    choir=residual*(1.-center_gate*centered)**2
    lead=residual*centered**2
    return choir,lead,residual,mask

def _measure(d,source):
    choir,lead,res,mask=_residual(d,source)
    NN,level=_mlp(choir)
    R,rawlevel=_mlp(res)
    spectral=_avg(choir.sum(2),.065)
    support=np.sqrt(spectral)
    peak=np.maximum(support.max(1,keepdims=True),np.percentile(support.max(1),87)*.019+1.e-9)
    ratio=support/peak
    intensity=np.maximum(0.,1.+20*np.log10(ratio+1.e-7)/28.)
    floor=np.sqrt(_avg(d['power'].sum(2),.065))
    before=np.maximum(floor.max(1,keepdims=True),np.percentile(floor.max(1),87)*.019+1.e-9)
    relative=_clip((_db(spectral/before**2)+33.)/23.)
    pc=_PITCH[:,None]+12*np.log2(np.arange(1,8))
    idx=np.minimum(np.rint(pc).astype(int)-_BASE,len(_MIDI)-1)
    terms=intensity[:,idx]
    root=terms[:,:,0]
    odd=terms[:,:,[2,4,6]].mean(2)
    octave=terms[:,:,1]
    weight=.42*root+.21*relative[:,_ROOT]+.22*odd+.15*octave
    f=.58*NN+.17*R+.25*weight
    f-=_clip((_db(np.maximum(peak/before,1.e-8))+.0)*-1./14.)*.085
    return dict(choir=NN,raw=R,energy=root,odd=odd,fit=weight,salience=f,level=level)


def _overlap(raw,spatial,rel,local,fixed,spread,separate,profile):
    # Excess power in alternate partials distinguishes an actual octave
    # from a single fundamental with a smooth spectral envelope.
    v=rel[:,:,:9]
    boost=v[:,:,1::2]-.5*(v[:,:,:-1:2]+v[:,:,2::2])
    clarity=_clip((boost-.3)/6.5)*_clip((v[:,:,1::2]+28.)/15.)
    # Above Nyquist an unmeasured neighbor cannot demonstrate a peak.
    clarity*=v[:,:,2::2]>-74.
    even=clarity@np.array([.32,.30,.23,.15],'f')
    # Require independent evidence in a lower odd harmonic. A pure upper
    # pitch can otherwise explain the entire even-harmonic family.
    odd=_clip((v[:,:,2:8:2]+25.)/16.).mean(2)
    paired=np.zeros_like(local)
    p=np.sqrt(raw[:,:-12]*raw[:,12:])
    q=np.sqrt(local[:,:-12]*local[:,12:])
    reliability=1.-.36*fixed[:,:-12]*fixed[:,12:]*profile
    balance=.24+.22*odd[:,:-12]+.62*even[:,:-12]+.19*separate
    paired[:,:-12]=_avg((.75*p+.25*q)*_clip(balance)*reliability,.07)
    # Source overlap at a common F0 induces simultaneous trajectories in
    # several harmonic bands. One divergent harmonic is weak evidence.
    weight=_clip((v[:,:,:5]+22.)/13.)
    divergence=_clip((.998-spatial[:,:,:5])/.115)
    count=(divergence*weight).sum(2)/(weight.sum(2)+.01)
    broad=_clip((.98-spatial[:,:,0])/.24)
    chord=np.maximum(0.,.11+.41*count+.34*broad+.30*spread*(.25+.75*count))
    multiple=_avg(_clip(chord)*(.50*raw+.50*local)*(1.-.51*fixed*profile),.064)
    return multiple,paired

def _observation(d,source, scale, raw):
    choir,lead,res,mask=_residual(d,source)
    vec=d['vector']
    # Avoid turning the shoulders of a suppressed tone into adjacent
    # semitone peaks. Smooth the attenuation on the log-frequency grid.
    p=d['power']
    flat = lambda x: x.reshape(len(x),-1)
    def smoothed(y):
        net = gaussian_filter1d(flat(y),.86,axis=1)
        den = gaussian_filter1d(flat(p),.86,axis=1)
        return p*(net/(den+1.e-8)).reshape(p.shape)
    choir=.24*choir+.76*smoothed(choir)
    res=.24*res+.76*smoothed(res)
    nn, level=_mlp(choir)
    voice, full_level=_mlp(res)
    # Compare octave candidates and other harmonics against local flanks.
    # This is independent of the model's learned subharmonic features.
    grid = _BINS*(_PITCH[:,None]-_BASE+12*np.log2(np.arange(1,8)))+_BINS//2
    grid = np.rint(grid).astype(int)
    intensity = _avg(flat(choir),.055)
    raw_grid = _avg(flat(p),.055)
    def sample(z,low,high):
        ix = np.minimum(grid[:,:,None]+np.arange(low,high),z.shape[1]-1)
        return np.max(z[:,ix],axis=3)
    core=sample(intensity,-2,3)
    orig=sample(raw_grid,-2,3)
    ref=np.maximum(_avg(intensity.max(1),.13),np.percentile(intensity.max(1),87)*.0006+1.e-8)
    rawref=np.maximum(_avg(raw_grid.max(1),.13),np.percentile(raw_grid.max(1),87)*.0006+1.e-8)
    relative=_clip((_db(core/ref[:,None,None])+26.)/22.)
    raw_strength=_clip((_db(orig/rawref[:,None,None])+26.)/22.)
    flank=sample(intensity,-7,-3)+sample(intensity,4,8)
    contrast=_clip((_db(2.*core/(flank+1.e-8))+2.)/11.)
    sharp=relative*(.42+.58*contrast)
    root=sharp[:,:,0]
    odd=sharp[:,:,[2,4,6]]@np.array([.57,.29,.14],'f')
    support=sharp[:,:,1:]@np.array([.30,.27,.15,.13,.08,.07],'f')
    # Quantify how much the residual differs from the original source.
    atom=_avg((p*d['affinity']).sum(2),.08)/(_avg(p.sum(2),.08)+1.e-8)
    fixed=_clip(.64*atom[:,_ROOT]+.36*_avg(d['rigid'][:,_ROOT],.08))
    # Root evidence is required for low harmonics so that a coherent
    # bass note cannot be inferred from a stack of upper notes alone.
    base=(.33*nn+.12*voice+.18*raw+.21*root+.09*relative[:,:,0]+.07*support)
    base+=.08*(scale-.72)
    base-=.28*(maximum_filter1d(base,3,axis=1)-base)
    base-=.095*_clip((.24-root)/.24)
    base-=.07*_clip((.16-odd)/.16)*_clip((.32-root)/.32)
    base-=.13*fixed*_clip((.63-root)/.53)*source['profile']
    base-=.18*_clip((.22-relative[:,:,0])/.22)
    base-=.14*source['lead']*source['frames']['lead'][:,None]
    base-=.12*source['transient']+.10*source['electrical']
    base-=.18*_clip((105.-_HZ[_ROOT])/40.)[None,:]*source['profile']
    local=_avg(_clip(base),.065)
    # Multiple simultaneous directions inside the same pitch slot are
    # evidence of overlap. Octave separation also requires independent
    # odd harmonics and an angular or intonation difference.
    axes=_avg((p[:,:,:,None]*vec).sum(2),.09)/(_avg(p.sum(2),.09)[:,:,None]+1.e-8)
    axes=axes[:,_ROOT]
    direction=np.sqrt(np.sum(axes**2,2))
    spread=_clip((d['spread'][:,_ROOT]-.04)/.16)
    detune=np.abs(d['mean'][:,_ROOT[:-12]]-d['mean'][:,_ROOT[12:]])
    angle=np.sum(axes[:,:-12]*axes[:,12:],axis=2)/(direction[:,:-12]*direction[:,12:]+.001)
    separate=.55*_clip((.94-angle)/.58)+.45*_clip((detune-.025)/.16)
    harmonics=_PITCH[:,None]+12*np.log2(np.arange(1,10)[None,:])
    ih=np.rint(harmonics).astype(int)-_BASE
    valid=(ih<len(_MIDI))
    ih=np.minimum(ih,len(_MIDI)-1)
    spectrum=_avg(p.sum(2),.08)
    ratio=_db(spectrum[:,ih]/(spectrum[:,ih[:,:1]]+1.e-8))
    ratio[:,:,0]=0.
    ratio[:,~valid]=-100.
    shared,octave=_overlap(raw,d['coherence'][:,ih],ratio,local,fixed,
                           spread,separate,source['profile'])
    return dict(local=local, fixed=fixed, shared=shared, octave=octave,
                residual=nn, root=root, odd=odd, support=support, level=level,
                prominence=relative[:,:,0], presence=raw_strength[:,:,0])


def _normed(z):
    return z/(np.linalg.norm(z,axis=1,keepdims=True)+1.e-6)
def _features(z,raw,source):
    # Focus on sustained pitch support rather than exact onset strengths.
    h=.46*z['local']+.22*raw+.19*z['root']+.13*z['presence']
    low=(1.-.66*source['transient'])*(1.-.44*source['electrical'])
    h=_avg((h*low)**1.6,.11).astype('f')
    h=np.maximum(0.,h-.36*np.maximum(0.,maximum_filter1d(h,3,axis=1)-h))
    contrast=_normed(h)
    chroma=_normed(contrast@np.eye(12,dtype='f')[_PITCH%12])
    return contrast,chroma

def _pairs(z,raw,source,step=4):
    # Compare several frames on both sides. The immediate center has
    # low weight, so a quieter syllable can find its louder equivalent.
    full,chrom=_features(z,raw,source)
    grid=np.arange(0,len(full),step)
    H,C=full[grid],chrom[grid]
    n=len(grid)
    count=4
    if n < 8:
        return np.zeros((n,count),int),np.zeros((n,count),int),np.zeros((n,count),'f')
    nearest=np.zeros((n,count),int)
    shifts=np.zeros((n,count),int)
    strength=np.zeros((n,count),'f')
    ix=np.arange(n)
    # Each transposition is searched once. Penalize large displacements
    # and require substantial overlap across nearby phrases.
    for a in range(0,n,300):
        b=min(n,a+300)
        x=np.arange(a,b)
        affinity=np.zeros((len(x),n),'f')
        keys=np.zeros((len(x),n),int)
        offsets=np.array([-7,-4,-2,-1,0,1,2,4,7])
        weights=np.array([.06,.14,.13,.11,.12,.11,.13,.14,.06])
        pad=abs(offsets).max()
        region=np.arange(a-pad,b+pad).clip(0,n-1)
        for shift in range(-6,6):
            def directional_features(q, wrap):
                target=np.roll(q,shift,axis=1)
                if not wrap:
                    if shift>0:target[:,:shift]=0.
                    elif shift<0:target[:,shift:]=0.
                return q[region]@target.T
            block=.64*directional_features(H,False)+.36*directional_features(C,True)
            # The zero lag is excluded. The score uses both chord and
            # neighboring melodic context, with modest local tempo tolerance.
            block=np.pad(block,((0,0),(pad,pad)),mode='edge')
            total=np.zeros_like(affinity)
            for off,w in zip(offsets,weights):
                j=pad+off
                total+=w*block[j:j+len(x),j:j+n]
            if shift:
                total-=.082+.012*abs(shift)
            better=total>affinity
            keys[better]=shift
            np.maximum(total,affinity,out=affinity)
        affinity[np.abs(ix[None,:]-x[:,None])<=round(1.9/(step*DT))]=0.
        for j in range(count):
            pick=np.argmax(affinity,axis=1)
            nearest[a:b,j]=pick
            shifts[a:b,j]=keys[np.arange(len(x)),pick]
            strength[a:b,j]=affinity[np.arange(len(x)),pick]
            affinity[np.abs(ix[None,:]-pick[:,None])<=round(1./(step*DT))]=0.
    # Require alignment through several neighboring frames before a
    # remote chord can contribute. This suppresses accidental matches
    # between isolated notes of the same pitch.
    displacement=nearest-ix[:,None]
    trend=np.zeros_like(strength)
    for k in (-9,-6,-4,-2,2,4,6,9):
        take=(ix+k).clip(0,n-1)
        difference=np.abs(displacement[take,None,:]-displacement[:,:,None])
        agree=shifts[take,None,:]==shifts[:,:,None]
        valid=(ix+k>=0)&(ix+k<n)
        score=np.exp(-.5*(difference/1.55)**2)*agree
        trend+=score.max(2)*valid[:,None]/8.
    strength*=.77+.23*_clip(trend/.55)
    return nearest,shifts,strength

def _reinforce(z,raw,source,step=4):
    nearest,shifts,similarity=_pairs(z,raw,source,step)
    n,m=raw.shape
    t=np.arange(n)
    g=np.minimum((t+step//2)//step,len(nearest)-1)
    offsets=nearest[g]*step-g[:,None]*step
    times=(offsets+t[:,None]).clip(0,n-1)
    p=np.arange(m)[None,None,:]-shifts[g,:,None]
    active=(p>=0)&(p<m)
    p=p.clip(0,m-1)
    weight=_clip((similarity[g]-.59)/.23)**1.35
    mat=weight[:,:,None]*active
    def consensus(x):
        match=x[times[:,:,None],p]
        subset=(match*mat).sum(1)/(mat.sum(1)+1.e-6)
        return _avg(subset,.08)
    local=z['local']
    repeat=consensus(.6*local+.4*maximum_filter1d(local,5,axis=0))
    match=_avg(weight.max(1),.12)
    root_confirm=_clip((z['root']+.44*z['support']-.16)/.40)
    confidence=match[:,None]*root_confirm
    delta=confidence*np.maximum(0.,repeat-local)
    local_vote=_clip(local+.50*delta)

    return dict(pitch=local_vote,repeat=repeat,match=match,
                neighbors=nearest*step,transpositions=shifts,similarity=similarity,
                shared=_clip(z['shared']+.24*confidence*np.maximum(0.,consensus(z['shared'])-z['shared'])),
                octave=_clip(z['octave']+.25*confidence*np.maximum(0.,consensus(z['octave'])-z['octave'])))


def analyze(folder, source=None):
    """Return source-aware acoustic evidence at 25 Hz.

    The pitch columns span MIDI 32 through 84. Each map is bounded in
    [0, 1]. These are ranking scores, not calibrated probabilities.

    pitch     local evidence reinforced by matched phrase evidence
    local     local acoustic estimate without phrase reinforcement
    repeat    support from nearby matches in other passages
    fixed     recurring instrument direction or narrow fixed tone
    octave    evidence for an octave pair indexed by the LOWER pitch
    shared    evidence of multiple directions or tuning spread at a pitch
    pulse     strength of a phase-matched repeat transient (frame vector)
    match     confidence in remote phrase matches (frame vector)

    Shared and octave maps are cues only. A coincident unison cannot be
    counted reliably in a finished stereo mix.
    """
    if source is None:
        from sources_ad import analyze as source_bank
        source = source_bank(folder)
    folder = Path(folder)
    with np.load(folder/'evidence.npz') as packed:
        shift = packed['shift']
        scale = packed['scale']
        raw = packed['raw']
    x = _read(folder)
    if abs(len(x)/RATE-len(shift)*DT) > 2*DT:
        raise ValueError('waveform and tuning curve disagree in duration')
    x, pulse, models = _atoms(x,len(shift))
    d = _grid(x,shift)
    d.update(_atlas(d))
    local = _observation(d,source,scale,raw)
    repeat = _reinforce(local,raw,source)
    local.update(repeat)
    local.update(version=2,pulse=pulse,profile=float(source['profile']),dt=DT,
                 directions=len(d['models']),atom_matches=sum(u['matches'] for u in models),
                 atom_support=np.asarray([u['median_match'] for u in models],dtype='f'))
    return local


def _spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)

def _registers(notes,bank):
    """Infer customary positions from confident fundamentals in this mix."""
    parts=('B','T','A','S')
    p=bank['pitch']
    peaked=(p>.52)&(p>=maximum_filter1d(p,3,axis=1))
    mass=(p*peaked).sum(0)
    if mass.sum()<1.e-8:
        mass=np.ones(len(_PITCH))
    quantiles=np.interp([.12,.38,.63,.88],np.cumsum(mass)/mass.sum(),_PITCH)
    centers=quantiles.copy()
    for i,role in enumerate(parts):
        values=[]
        for note in notes:
            if note['part']!=role:
                continue
            j=int(note['midi'])-int(_PITCH[0])
            a=max(0,round(note['start']/DT))
            b=min(len(p),round(note['end']/DT))
            if 0<=j<len(_PITCH) and b>a and np.mean(p[a:b,j])>.38:
                values.append(note['midi'])
        if len(values)>=4:
            centers[i]=.34*quantiles[i]+.66*np.median(values)
    return np.sort(centers)

def _rows(notes,frames):
    """Integer frame occupancies, ignoring the separate lead microphone."""
    roles=('B','T','A','S')
    rows=np.zeros((frames,4,len(_PITCH)),bool)
    lead=np.zeros((frames,len(_PITCH)),bool)
    for note in notes:
        a=max(0,round(note['start']/DT))
        b=min(frames,round(note['end']/DT))
        j=int(note['midi'])-int(_PITCH[0])
        if b<=a or not 0<=j<len(_PITCH):
            continue
        role=note['part']
        if role=='V':
            lead[a:b,j]=True
        elif role[:1] in roles:
            rows[a:b,roles.index(role[:1]),j]=True
    return rows,lead

def _transfers(bank,rows,step=4):
    """Project observed voices from an aligned repetition. Agreement
    of other voices on both sides determines whether timing is trusted."""
    n,voices,m=rows.shape
    t=np.arange(n)
    index=np.minimum((t+step//2)//step,len(bank['neighbors'])-1)
    prior=np.zeros_like(rows,dtype='f')
    total=np.zeros((n,voices,1),'f')
    available=np.zeros_like(rows,dtype='f')
    tcount=rows.any(2).sum(1)
    for k in range(bank['neighbors'].shape[1]):
        at=bank['neighbors'][index,k]+t-index*step
        inside=(at>=0)&(at<n)
        at=at.clip(0,n-1)
        x=bank['transpositions'][index,k]
        j=np.arange(m)[None,:]-x[:,None]
        valid=(j>=0)&(j<m)
        j=j.clip(0,m-1)
        sim=bank['similarity'][index,k]
        source=rows[at[:,None],:,j].transpose(0,2,1)&valid[:,None,:]
        agree=(rows&source).any(2).sum(1)
        equivalent=(rows.any(1)&source.any(1)).sum(1)
        q=(.70*agree+.30*equivalent)/np.maximum(2,tcount)
        persistence=.61*_avg(q,.13)+.39*_avg(q,.52)
        confidence=_clip((sim-.62)/.22)*inside*(.25+.75*_clip((persistence-.10)/.60))
        origin=bank['local'][at[:,None],j]
        credibility=_clip((origin-.16)/.47)
        evidence=source*confidence[:,None,None]*(.30+.70*credibility[:,None,:])
        available+=source*confidence[:,None,None]
        prior=np.maximum(prior,evidence)
        total+=confidence[:,None,None]*source.any(2)[:,:,None]
    coherence=available/np.maximum(total,.08)
    return _avg(prior*(.57+.43*coherence),.07)

def _transport_candidates(bank,source,rows,lead,mode):
    # The passage-level vote and local audio evidence are independent
    # requirements. A repeated chord alone cannot restore a muted voice.
    votes=_transfers(bank,rows)
    votes*=~rows.any(2,keepdims=True)
    votes*=~rows.any(1,keepdims=True)
    votes*=~lead[:,None,:]
    result=[]
    minimum=.47 if mode=='conservative' else .39
    for role in range(rows.shape[1]):
        for j in range(rows.shape[2]):
            for a,b in _spans(votes[:,role,j]>.33):
                if b-a<7:
                    continue
                sl=slice(a,b)
                support=float(np.mean(votes[sl,role,j]))
                if support<minimum or np.max(votes[sl,role,j])<minimum+.08:
                    continue
                def mean(key):
                    return float(np.mean(bank[key][sl,j]))
                local=mean('local')
                root=mean('root')
                fixed=mean('fixed')
                repeat=mean('repeat')
                if local<.16 or root<.045 or fixed>.66 or repeat<.32:
                    continue
                if local<.31 and (support<.73 or root<.085):
                    continue
                if float(np.mean(source['frames']['vocal'][sl]))<.54:
                    continue
                if float(np.mean(source['frames']['lead'][sl]))>.61:
                    continue
                if float(np.mean(source['transient'][sl,j]))>.32:
                    continue
                details=dict(local=local,root=root,fixed=fixed,repeat=repeat,
                             octave=mean('octave'),shared=mean('shared'),
                             match=support,strength=mean('pitch'))
                details={k:round(v,4) for k,v in details.items()}
                details.update(rule='matched_voice',role=role)
                quality=.43*support+.27*local+.30*repeat+.10
                result.append((quality,a,b,j,details))
    return result

def _offset_factor(bank,source):
    p=bank['pitch']
    match=bank['match'][:,None]
    fixed=bank['fixed']
    vote=np.maximum(0.,bank['repeat']-.34)*match
    solo=source['lead']*source['frames']['lead'][:,None]
    upper=bank['octave']
    acoustic=.60*p+.15*bank['root']+.12*bank['presence']+.13*source['vocal']
    acoustic+=.10*vote+.06*upper
    acoustic-=.19*fixed+.38*solo+.15*source['transient']+.12*source['electrical']
    acoustic-=.20*(1.-source['frames']['vocal'][:,None])
    smoothed=_avg(acoustic,.083)
    adjacent=maximum_filter1d(smoothed,3,axis=1)
    return _clip(smoothed-.46*(adjacent-smoothed))

def _proposals(notes,bank,source,mode):
    """Yield missing, sustained fundamentals. A remote occurrence alone
    cannot satisfy the independent local-evidence checks.
    """
    score=_offset_factor(bank,source)
    n=len(score)
    rows,lead=_rows(notes,n)
    existing=rows.any(1)
    competing=maximum_filter1d(existing|lead,3,axis=1)
    adjacency=competing&~existing
    limit=.575 if mode=='conservative' else .515
    candidates=_transport_candidates(bank,source,rows,lead,mode)
    for j in range(len(_PITCH)):
        x=score[:,j]
        valid=maximum_filter1d(x,3)>(limit-.165)
        valid&=~existing[:,j]
        for a,b in _spans(valid):
            if b-a<7:
                continue
            core=np.flatnonzero(x[a:b]>limit)
            if len(core)<4:
                continue
            a=max(a,a+int(core[0])-3)
            z=np.flatnonzero(x[a:b]>limit)
            if len(z)==0:
                continue
            b=min(b,a+int(z[-1])+4)
            if b-a<7 or np.mean(adjacency[a:b,j])>.22:
                continue
            sl=slice(a,b)
            def mean(k):
                return float(np.mean(bank[k][sl,j]))
            local=mean('local')
            root=mean('root')
            repeat=mean('repeat')
            fixed=mean('fixed')
            vote=repeat*float(np.mean(bank['match'][sl]))
            observed=mean('presence')
            strength=float(np.mean(x[sl]))
            if local<.40 or root<.36 or observed<.31 or fixed>.59:
                continue
            if strength<limit-.06:
                continue
            # Unstable overtones can be mistaken for independent voices.
            # Respect an active parent at the octave or twelfth below.
            collision=False
            for delta in (12,19,24):
                if j>=delta and existing[sl,j-delta].mean()>.54:
                    agreement=bank['octave'][sl,j-delta].mean() if delta==12 else 0.
                    if agreement<.41 and mean('odd')<.48 and strength<limit+.11:
                        collision=True
            if collision:
                continue
            reliable=(local>limit+.015 and strength>limit-.02)
            octave=mean('octave')
            pair=j+12<len(_PITCH) and existing[sl,j+12].mean()>.55 and octave>.34
            if not (reliable or pair or vote>.33):
                continue
            if np.mean(source['frames']['vocal'][sl])<.57:
                continue
            # A microphone-dominant lead often produces several adjacent
            # semitone hypotheses through one slide. It gets a separate lane.
            blocked=source['frames']['lead'][sl]>.66
            if np.mean(blocked)>.51 and mean('shared')<.47:
                continue
            quality=.65*strength+.18*local+.09*vote+.08*octave
            meta=dict(local=local,root=root,fixed=fixed,repeat=repeat,match=vote,
                      octave=octave,shared=mean('shared'),strength=strength)
            details={k:round(v,4) for k,v in meta.items()}
            details['rule']='lower_octave' if pair else ('recurrence' if vote>.33 else 'direct')
            candidates.append((quality,a,b,j,details))
    return sorted(candidates,key=lambda r:-r[0]),rows

def _place(rows,a,b,j,centers,mode,preferred=None):
    # All added notes must fit an empty section and respect vertical
    # ordering with the occupied voices. Use motion at the two boundaries
    # to break ambiguous assignments, without assuming a preset tonality.
    m=int(_PITCH[j])
    room=rows[a:b]
    choices=[]
    for r in range(4):
        if preferred is not None and preferred!=r:
            continue
        if abs(m-centers[r])>9.5:
            continue
        lower=room[:,:r,j+1:].any((1,2))
        upper=room[:,r+1:,:j].any((1,2))
        free=~room[:,r].any(1)&~lower&~upper
        for lo,hi in _spans(free):
            if hi-lo<max(6,.72*(b-a)):
                continue
            start,end=a+lo,a+hi
            cost=.14*abs(m-centers[r])+.70*(1.-(hi-lo)/(b-a))
            if preferred is not None:
                cost-=.57
            prior=rows[max(0,start-12):start,r]
            after=rows[end:min(end+12,len(rows)),r]
            for side in (prior[::-1],after):
                hit=np.flatnonzero(side.any(1))
                if not len(hit):
                    continue
                distance=int(hit[0])
                q=np.flatnonzero(side[distance])
                interval=np.min(np.abs(q-j))
                if interval==0 and distance<3:
                    cost+=2.0
                else:
                    cost+=.055*min(12,interval)-.31+.023*distance
            if cost<(.95 if mode=='conservative' else 1.28):
                choices.append((cost,r,start,end))
    return min(choices) if choices else None

def infer(notes,folder,mode='conservative',bank=None,source=None):
    """Recover missing fundamentals without overwriting any existing note.

    Both banks can be precomputed. Only the recurring accompaniment
    profile enables edits. Modes are conservative and balanced.
    """
    if mode not in ('conservative','balanced'):
        raise ValueError('expected conservative or balanced')
    if source is None:
        from sources_ad import analyze as source_bank
        source=source_bank(folder)
    out=[dict(n) for n in notes]
    trace=dict(method='waveform_dictionary',mode=mode,added=[])
    if source['profile']<.52:
        trace['reason']='no_rigid_layer'
        return out,trace
    if bank is None:
        bank=analyze(folder,source)
    centers=_registers(notes,bank)
    trace['registers']=np.round(centers,2).tolist()
    proposals,rows=_proposals(notes,bank,source,mode)
    trace['candidates']=len(proposals)
    for quality,a,b,j,details in proposals:
        placement=_place(rows,a,b,j,centers,mode,details.get('role'))
        if placement is None:
            continue
        _,r,lo,hi=placement
        role=('B','T','A','S')[r]
        # Frame centers can straddle a fractional event boundary.
        start,end=lo*DT,hi*DT
        # If a transported event aligns with a simultaneous attack or
        # release, inherit that boundary to avoid systematic onset drift.
        if details['rule']=='matched_voice':
            for side in ('start','end'):
                point=start if side=='start' else end
                candidates=[n[side] for n in notes if n['part']!=role and abs(n[side]-point)<.18]
                if candidates:
                    median=float(np.median(candidates))
                    if len(candidates)>=2 or abs(median-point)<.065:
                        if side=='start':
                            start=median
                        else:
                            end=median
        for n in out:
            if n['part']!=role:
                continue
            if n['end']<=start+.021:
                start=max(start,n['end'])
            if n['start']>=end-.021:
                end=min(end,n['start'])
        if end-start<.21:
            continue
        if any(n['part']==role and n['start']<end and n['end']>start for n in out):
            continue
        if any(n['midi']==int(_PITCH[j]) and n['start']<end and n['end']>start for n in out):
            continue
        # A ringing tail or a pre-echo on a different section is not a
        # new onset. Require a gap or an independently matched repetition.
        if details['rule']!='matched_voice' and any(
                n['midi']==int(_PITCH[j]) and
                (abs(n['end']-start)<.10 or abs(n['start']-end)<.10) for n in out):
            continue
        note=dict(part=role,midi=int(_PITCH[j]),start=float(start),end=float(end))
        out.append(note)
        rows[max(0,round(start/DT)):round(end/DT),r,j]=True
        trace['added'].append(dict(note=note,quality=round(float(quality),4),**details))
    return sorted(out,key=lambda n:(n['start'],n['part'],n['midi'])),trace
