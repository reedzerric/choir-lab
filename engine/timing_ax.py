"""Acoustic retiming of existing events, without reading any printed reference.

Call variants(notes, folder) for alternatives, adjust(notes, folder, mode) for
one. A folder contains choir.wav and optionally evidence.npz with an estimated
shift vector at 40 ms intervals. Notes are dictionaries with start, end (in
seconds), part and MIDI pitch. The order and identity of every row are kept.
"""
from pathlib import Path
import argparse, json
import numpy as np
from scipy.fft import rfft
from scipy.io.wavfile import read as wavfile
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx
from scipy.signal import resample_poly
from scipy.optimize import isotonic_regression
from scipy.linalg import solveh_banded

STEP = .01
FS = 12000
H = np.arange(1, 9)

def cap(a):
    return np.clip(a, 0., 1.)

def blur(a, width):
    return gf(a, width, axis=0, mode='nearest')

def lag(a, n):
    return a[np.clip(np.arange(len(a)) + n, 0, len(a)-1)]

def anchor_period(times):
    # Prefer the largest period consistent with near-neighbor intervals
    # including short subdivisions. The periodicity can be weak or absent.
    t, counts = np.unique(times, return_counts=True)
    d = np.diff(t)
    w = np.sqrt(np.minimum(counts[:-1], counts[1:]))
    valid = (d > .075) & (d < 2.)
    w, d = w[valid], d[valid]
    if len(d) < 4:
        return .45, .1
    search = np.geomspace(.10, 1.05, 289)
    total = np.zeros_like(search)
    for j in range(0,len(d),256):
        tau = d[j:j+256,None]/search
        n = np.clip(np.round(tau), 1, 7)
        dev = np.abs(tau-n)
        support = np.exp(-.5*(dev/(.147*n**.6))**2)
        half = np.exp(-.5*((dev-.5)/.09)**2)
        total += w[j:j+256] @ ((support+.11*half)*n**-.17)
    k = np.argmax(total)
    return float(search[k]), float(np.clip(total[k]/np.sum(w),0.,1.))

def fingerprint(folder, pitches):
    """Obtain harmonic and transient powers in 10 ms frames, with lower
    confidence for sharp, centered tones spanning many steady cycles."""
    sr,a = wavfile(Path(folder)/'choir.wav',mmap=True)
    if a.ndim == 1:
        a = a[:,None]
    if len(a) == 0:
        raise ValueError('empty waveform')
    duration = len(a)/sr
    y = resample_poly(a.astype('f'),FS,sr,axis=0)
    y /= np.max(np.abs(y))+1.e-10
    shift = np.zeros(1)
    p = Path(folder)/'evidence.npz'
    if p.exists():
        with np.load(p) as npz:
            if 'shift' in npz and npz['shift'].size:
                shift = np.nan_to_num(npz['shift'].ravel()).clip(-1,1)
    hop = int(STEP*FS)
    N = 1560
    nfft = 2048
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y,((N//2,N//2),(0,0))),N,axis=0)[::hop]
    window = np.hanning(N).astype('f')*2/N
    grid = np.fft.rfftfreq(nfft,1/FS).astype('f')
    midi = np.asarray(pitches,'f')
    freq = 440.*np.exp2((midi[:,None]-69.)/12.)*H[None,:]
    tuned = np.interp(np.arange(len(frames))*STEP/.04,np.arange(len(shift)),shift)
    # Integrate broad pitch windows via interpolation of cumulative power.
    # Keep enough space for a whole section singing with varied vibrato.
    partial = np.zeros((len(frames),len(pitches),len(H)),'f')
    diffuse = np.zeros_like(partial)
    bands = np.unique(np.searchsorted(grid,np.r_[54,90,132,180,np.geomspace(220,5950,36)]))
    rms = np.empty((len(frames),len(bands)-1),'f')
    hit = np.empty((len(frames),len(bands)-1),'f')
    NC = 480
    shortwin = np.hanning(NC).astype('f')*2/NC
    stereo = len(a.shape)==2 and a.shape[1] >= 2 and np.mean((y[:,0]-y[:,-1])**2) > np.mean(y**2)*.0001
    for lo in range(0,len(frames),128):
        hi = min(len(frames),lo+128)
        b,e = max(0,lo-10),min(len(frames),hi+10)
        sel = slice(lo-b,hi-b)
        z = rfft(frames[b:e]*window,nfft,workers=1)
        mid = (z[:,0]+z[:,-1])*.5
        side = (z[:,0]-z[:,-1])*.5
        pm,ps = abs(mid)**2,abs(side)**2
        p = pm + ps
        # A soft alternative suppresses stable narrowband stationary tones
        # and isolated clicks. Stereo spread is evidence, never a prerequisite.
        pp = blur(p,2.)+1.e-14
        sharp = cap((pp/(gf(pp,7.,axis=1)+1.e-12)-.74)/1.55)
        q = blur(mid*lag(mid,4).conj()+side*lag(side,4).conj(),1.75)
        fixed = cap(abs(q)/np.sqrt(pp*lag(pp,4)))
        floaty = cap((1.-fixed)/.27)
        width = cap(np.sqrt(blur(ps,2.)/pp)*2.3)
        prob = (.20+.80*sharp)*(.25+.75*floaty)
        if stereo:
            prob = prob*(.20+.80*width)
        local = freq[None,:,:]*np.exp2(tuned[lo:hi,None,None]/12)
        delta = np.hypot(11.,.024*local)
        def sweep(a):
            # Piecewise linear evaluation of integrated band energies.
            c = np.pad(np.cumsum(a[sel],axis=1,dtype='f8'),((0,0),(1,0)))
            ti = np.arange(hi-lo)[:,None,None]
            def interp(hz):
                u = (hz/grid[1]+.5).clip(0,len(grid)-1.0001)
                j = u.astype('i')
                return c[ti,j]+(u-j)*(c[ti,j+1]-c[ti,j])
            return interp(local+delta)-interp(local-delta)
        partial[lo:hi] = sweep(p)
        diffuse[lo:hi] = sweep(p*prob)
        rms[lo:hi] = np.add.reduceat(p[sel],bands,axis=1)[:,:-1]
        left = (N-NC)//2
        x = rfft(frames[lo:hi,:,left:left+NC]*shortwin,nfft,workers=1)
        hit[lo:hi] = np.add.reduceat((abs(x)**2).mean(1),bands,axis=1)[:,:-1]
    return dict(main=partial,wide=diffuse,band=rms,fast=hit,freq=freq,
                pitches=midi,stereo=bool(stereo),duration=float(duration))

def flux(data):
    """Independent vowel, consonant and transient attack cues."""
    e = data['band']
    v = data['fast']
    def contrast(x,b,a):
        # Distributional contrast after log-frequency smoothing, normalized
        # within the recording so a loud ending cannot dominate quiet phrases.
        w = (x/(blur(x,64)+.035*np.mean(x,axis=0)+1.e-9))**.36
        w = blur(w,b)
        z = lag(w,a)-lag(w,-a)
        return np.maximum(0,z)
    def norm(x):
        return x/(blur(x,75)+.26*x.mean()+1.e-7)
    def entropy(x):
        # A maximum across two neighbors suppresses broadband transients when
        # locating sustained tone changes. New isolated partials survive.
        z = np.sqrt(blur(x,2.5)+1.e-13)
        tonal = np.maximum(0,z-.7*gf(z,1.6,axis=1))
        w = np.sqrt(tonal)
        w /= np.linalg.norm(w,axis=1,keepdims=True)+.0003
        d = np.maximum(0,lag(w,4)-lag(w,-4))
        return norm(np.sum(d**1.35,axis=1))
    quick = norm(contrast(v,.7,1).mean(1))
    crisp = norm(contrast(v[:,0:6],.9,2).mean(1))
    musical = norm(contrast(e[:,:27],2.2,4).mean(1))
    breath = norm(contrast(v[:,27:],1.2,2).mean(1))
    profile = entropy(e[:,1:30])
    return np.stack((quick,crisp,musical,breath,profile),1)

def groups(start, weight, period):
    idx = np.argsort(start,kind='stable')
    g = []
    for i in idx:
        if not g or start[i]-start[g[-1][0]] > min(.09,.19*period):
            g.append([])
        g[-1].append(i)
    group = [np.array(q) for q in g]
    center = np.array([np.average(start[j],weights=weight[j]) for j in group])
    return center,group

def ownership(freq):
    f = freq.reshape(-1)
    width = np.hypot(10.,.021*f)
    a = (f[:,None]-f[None,:])/width
    stack = np.exp(-.5*a*a).sum(1)-1.
    return ((.13+.87/(1.+3*stack))*(f<5800)).reshape(freq.shape)

def emergence(bank, t, h, m, birth, repeat, release, ownership, left, right):
    """Estimate a distribution of newly heard vowel times per partial.

    Endpoint estimates are robust quantiles, with a separate center dip
    required for pitches re-entering on the same frequency. Derivative mass
    is combined within each pitch first so an octave in unison cannot vote
    twice as strongly.
    """
    ids = np.clip(np.rint((t+h)/STEP).astype(int),0,len(bank)-1)
    a = np.sqrt(np.maximum(0,bank[ids[:,None],m[None,:]])+1.e-16)
    a = blur(a,1.4)
    prev = (h<=-.46*left)&(h>=-1.28*left)
    nxt = (h>=.40*right)&(h<=1.36*right)
    base = np.quantile(a[prev],.26,axis=0)
    high = np.quantile(a[nxt],.68,axis=0)
    cut = np.quantile(a[prev],.67,axis=0)
    valley = np.min(a[(h<.26*right)&(h>-.72*left)],axis=0)
    amplitude = np.maximum(cut,high)
    noise = max(2.e-6,np.max(amplitude)*.038)
    quality = ownership*cap((amplitude/noise-.25)/2.)/np.power(H,.31)
    recovery = cap((np.minimum(cut,high)-valley)/(noise+.48*np.minimum(cut,high)))
    repeated = repeat[:,None]
    rising = np.where(repeated,cap((high-valley)/(noise+amplitude))*recovery,
                      cap((high-base)/(noise+base+high))*birth[:,None])
    rising *= quality
    falling = quality*cap((cut-high)/(noise+amplitude))*release[:,None]
    # Cap the contribution of very prominent pitches and scale very weak
    # votes toward zero, which leaves the existing clock in place.
    rising /= .55+np.sum(rising,axis=1,keepdims=True)
    falling /= .55+np.sum(falling,axis=1,keepdims=True)
    slope = np.gradient(a,axis=0)
    rise = np.where(repeated,valley,base)
    ratio = (a-rise)/np.maximum(high-rise,noise*.5)
    rise_signal = np.maximum(0,slope)/(noise+np.maximum(high-rise,.5*noise))
    fall_signal = np.maximum(0,-slope)/(noise+np.maximum(cut-high,.5*noise))
    # The early and late alternatives represent different locations in
    # the same physical vowel, not fixed offsets in seconds.
    measure = []
    for level in (.30,.54,.78):
        vote = rising*rise_signal*np.exp(-.5*((ratio-level)/.21)**2)
        measure.append(np.sum(vote,axis=(1,2)))
    r = (a-high)/np.maximum(cut-high,.5*noise)
    measure.append(np.sum(falling*fall_signal*np.exp(-.5*((r-.5)/.27)**2),axis=(1,2)))
    return np.stack(measure,axis=1)

def collect(notes, bank):
    start = np.array([n['start'] for n in notes])
    end = np.array([n['end'] for n in notes])
    if np.any(end <= start) or not np.isfinite(np.r_[start,end]).all():
        raise ValueError('invalid note interval')
    midi = np.array([n['midi'] for n in notes])
    m = np.searchsorted(bank['pitches'],midi)
    if not np.array_equal(bank['pitches'][m],midi):
        raise ValueError('bank and notes disagree')
    part = np.array([n['part'] for n in notes])
    period,regular = anchor_period(start)
    center,grp = groups(start,np.sqrt(np.minimum(end-start,period)),period)
    gaps = np.r_[max(period,.26),np.diff(center),max(period,.26)]
    # Candidate areas scale with estimated tempo. Adjacent events may lie
    # multiple subdivisions apart. Keep enough evidence for vowel growth.
    h = STEP*np.arange(-int(max(.26,min(.47,.8*period))/STEP),
                        1+int(max(.26,min(.47,.8*period))/STEP))
    ix = np.clip(np.rint((center[:,None]+h)/STEP).astype(int),0,len(bank['main'])-1)
    accents = flux(bank)[ix]
    outputs = []
    births = []
    spread = []
    for i,(t,g) in enumerate(zip(center,grp)):
        left,right = np.clip(.66*gaps[i:i+2],.095,min(.32,.99*period+.09))
        left = min(left,abs(h[0])*.78)
        right = min(right,h[-1]*.73)
        a = t-.62*left
        b = t+.62*right
        enter = set(m[g])
        before = set(m[(start<=a)&(end>a)])
        after = set(m[(start<=b)&(end>b)]) | enter
        subset = np.array(sorted(before|after))
        birth = np.isin(subset,list(enter-before))
        repeat = np.isin(subset,list(enter&before))
        release = np.isin(subset,list(before-after))
        w = ownership(bank['freq'][subset])
        data = [emergence(bank[name],t,h,subset,birth,repeat,release,w,left,right)
                for name in ('main','wide')]
        outputs.append(np.concatenate(data,axis=1))
        births.append([birth.sum(),repeat.sum(),release.sum(),len(enter)])
        spread.append(np.clip(np.minimum(left,right),.1,.32))
    return dict(start=start,end=end,midi=midi,part=part,group=grp,center=center,period=period,
                regular=regular,window=h,accents=accents,vowels=np.array(outputs),
                counts=np.array(births),spread=np.array(spread),duration=float(bank['duration']))

def phase_observations(d):
    """Pool delays of reliable acoustic cues across the recording.

    Amplitude changes and brightness transitions are distinct cues. A
    concentrated drum accent is a useful extra anchor in a rhythmic group.
    Vocal-only phrases are free to move between surrounding accents.
    """
    h,period = d['window'],d['period']
    v = .51*d['vowels'][:,:,:4]+.49*d['vowels'][:,:,4:]
    a = d['accents']
    down = .42*a[:,:,0]+.58*a[:,:,1]
    rise = .65*a[:,:,2]+.35*a[:,:,4]
    strength = down.mean(0)
    center = abs(h)<.35*period
    outer = (abs(h)>.36*period)&(abs(h)<.68*period)
    contrast = (strength[center].max()+.05)/(strength[outer].mean()+.05)
    accented = float(cap((contrast-1.25)/1.35))
    obs = np.concatenate([v,down[:,:,None],rise[:,:,None]],axis=2)
    noise = np.quantile(obs,.27,axis=1,keepdims=True)
    obs = np.maximum(0,obs-noise*np.array([.7,.7,.7,.7,.93,.93]))
    tau = min(.39*period,.204)
    std = tau*np.array([1,1,1,1,.63,.91])
    window = np.exp(-.5*(h[:,None]/std)**2)
    z = obs*window
    # Estimate center and spread for each cue separately. The absolute
    # weights change between a single tone and a chord, so saturate them.
    mass = z.sum(1)
    q = z/(mass[:,None,:]+1.e-12)
    offset = np.sum(q*h[None,:,None],axis=1)
    var = np.sum(q*(h[None,:,None]-offset[:,None,:])**2,axis=1)
    focus = cap((1.17-np.sqrt(var)/std)/.75)
    conf = (.19+.81*focus)*cap(mass/(np.percentile(mass,68,axis=0)+1.e-10))
    pooled = (z/(.22*np.percentile(mass,65,axis=0)+mass[:,None,:]+1.e-9)).sum(0)
    phase = np.sum(pooled*h[:,None],axis=0)/(pooled.sum(0)+.01)
    return dict(offset=offset,confidence=conf,phase=phase,accent=accented,density=obs,
                contrast=contrast)

def smooth_target(d,desired,weight,flex,regularize):
    """Infer changes to the beat spine by robust banded least squares.

    Adjacent attacks with a common pulse count get similar tempo. Multiple
    subdivisions per syllable are allowed. The loss softens across rests,
    irregular gestures and rubato, where forcing a regular pulse is unsafe.
    """
    c=d['center']
    if len(c)<3:
        return desired
    period=d['period']
    gap=np.diff(c)
    n=np.maximum(1.,np.rint(gap/period))
    err=gap/period-n
    supported=np.exp(-.5*(err/(.16*np.sqrt(n)))**2)
    trust=supported*np.exp(-.35*np.maximum(0,n-2))
    balance=flex*trust/np.sqrt(n)
    # (t[i+1]-t[i])/n[i] -(t[i]-t[i-1])/n[i-1] is the local change in speed.
    left=1/n[:-1]
    right=1/n[1:]
    mid=-left-right
    acceleration=np.diff(gap/n)
    adj=np.minimum(trust[1:],trust[:-1])*d['regular']**1.5*regularize
    step=np.zeros(len(c))
    for _ in range(3):
        pressure=weight/np.hypot(1,(desired-step)/(.24*period))
        curve=adj/np.hypot(1,np.diff((gap+np.diff(step))/n)/(.086*period))
        mat=np.zeros((3,len(c)))
        mat[0]=pressure+.016
        rhs=pressure*desired
        mat[0,:-1]+=balance
        mat[0,1:]+=balance
        mat[1,:-1]-=balance
        mat[0,:-2]+=curve*left*left
        mat[0,1:-1]+=curve*mid*mid
        mat[0,2:]+=curve*right*right
        mat[1,:-2]+=curve*left*mid
        mat[1,1:-1]+=curve*right*mid
        mat[2,:-2]+=curve*left*right
        rhs[:-2]-=curve*left*acceleration
        rhs[1:-1]-=curve*mid*acceleration
        rhs[2:]-=curve*right*acceleration
        step=solveh_banded(mat,rhs,lower=True,check_finite=False)
    return step

MODES=('pulse','diction','contact','opening','ring')
def individual(d,signal,weights):
    """Move toward a specific shared attack instead of averaging between
    consonant and vowel peaks. Convert cues to a common syllabic time by
    learning their relative delays, then multiply softened likelihoods.
    """
    h=d['window']
    period=d['period']
    phase=signal['phase']
    prior=weights@phase
    strength=signal['confidence']
    n=len(strength)
    tau=min(.155,.36*period)
    ll=-.5*((h[None,:]-prior)/tau)**2+np.zeros((n,1))
    mass=np.ones(n)*.04
    profiles=signal['density']
    for j in range(len(phase)):
        data=gf(profiles[:,:,j],min(3.,.086*period/STEP),axis=1)
        pos=((h-h[0]+phase[j]-prior)/STEP).clip(0,len(h)-1.0001)
        k=pos.astype(int)
        cue=data[:,k]+(data[:,k+1]-data[:,k])*(pos-k)
        cue/=np.mean(cue,axis=1,keepdims=True)+.00001
        power=strength[:,j]**.5*weights[j]
        mass+=power
        ll+=3.4*power[:,None]*np.log(.55+cue)
    prob=np.exp(ll-ll.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    # The median resists long reverb tails and distant repeated syllables.
    result=np.array([np.interp(.50,np.cumsum(u)-u*.5,h) for u in prob])
    spread=np.sqrt((prob*(h[None,:]-result[:,None])**2).sum(1))
    reliability=mass*cap(1.-spread/(1.2*tau))**.7
    return result,reliability

def estimate(d,signal,mode):
    p=signal['phase']
    a=signal['accent']
    # Alternative hypotheses about the center of a syllable. The two rows
    # represent weak rhythmic support and strong percussive evidence.
    # No hypothesis takes an offset in seconds.
    table={
        'pulse':   ([.34,.22,0,.13,.05,.26],[.08,.23,.09,0,.56,.04], 4.2,7.5,.26),
        'diction': ([.35,.34,0,.15,.02,.14],[.13,.48,.17,.02,.18,.02],.19,.32,.86),
        'contact': ([.28,.06,0,.40,.02,.24],[.10,.28,.13,.02,.37,.1],1.9,3.0,.42),
        'opening': ([.38,.49,.04,.03,0,.06],[.03,.58,.26,0,.13,0],1.45,2.2,.56),
        'ring':    ([.36,.50,.06,.03,.01,.04],[.02,.46,.42,0,.10,0],2.7,4.0,.37),
    }
    first,second,flex,regularize,amount=table[mode]
    weights=(1.-a)*np.array(first)+a*np.array(second)
    center=weights@p
    quality=signal['confidence']*weights
    mass=quality.sum(1)
    residual=signal['offset']-p
    # Remove offset after accounting for average delay of each cue. This
    # prevents a change of instrumentation from resetting the local clock.
    local=(quality*np.clip(residual,-.31*d['period'],.31*d['period'])).sum(1)/(.12+mass)
    c=d['center']
    # Phrase center estimated leave-one-out from neighboring attacks.
    phrase=np.zeros_like(local)
    width=np.clip(9*d['period'],2.4,7.)
    for j,t in enumerate(c):
        lo,hi=np.searchsorted(c,[t-3.0*width,t+3.0*width])
        z=np.exp(-.5*((c[lo:hi]-t)/width)**2)*mass[lo:hi]
        z[j-lo]=0.
        phrase[j]=(local[lo:hi]@z)/(z.sum()+1.2)
    desired=center+amount*local+(.86-amount)*phrase
    if mode=='diction':
        hit,confidence=individual(d,signal,weights)
        trust=cap(confidence*2.)
        desired=desired+trust*(hit-desired)
        mass=.2*mass+1.8*confidence
    smoothed=smooth_target(d,desired,.27+1.65*mass,flex,regularize)
    return np.clip(smoothed,-.37*d['period'],.37*d['period']),float(center)

def sustain_end(d,b):
    """Find terminals likely clipped while a vowel remains voiced. Only
    unconnected ends are eligible. A held overtone must agree across the
    pitch's spectrum, with low reliability on shared harmonics.
    """
    s=d['start'];e=d['end'];m=d['midi'];p=d['part']
    period=d['period']
    heads=set(zip(p,s))
    move=np.zeros(len(e))
    energy=np.sqrt(np.maximum(0,b['main'])+1.e-14)
    for i,t in enumerate(e):
        if (p[i],t) in heads:
            continue
        next_on=np.min(s[(p==p[i])&(s>t)],initial=d['duration'])
        span=min(period*.92,.30,next_on-t)
        if span<.05:
            continue
        same=(m==m[i])
        if np.any(same&(s<t+span)&(e>t)):
            continue
        pitch=np.unique(m[(s<=t+span)&(e>=s[i])])
        idx=np.searchsorted(b['pitches'],pitch)
        k=np.searchsorted(b['pitches'],m[i])
        own=ownership(b['freq'][idx])[np.searchsorted(pitch,m[i])]
        l=s[i]+max(.40*(t-s[i]),t-s[i]-.27)
        a=energy[int(l/STEP):max(int(l/STEP)+1,round((t-.02)/STEP)),k]
        j=int(np.round(t/STEP))
        tail=energy[j:j+int(span/STEP),k]
        if not len(tail) or not len(a):
            continue
        original=np.median(a,axis=0)
        w=own*cap((original/(original.max()+.00001))/.21)/H**.42
        z=cap((tail/(original+original.max()*.03+.00001)-.34)/.43)
        # Require a persistent continuation and slowly decay uncertain tails.
        alive=cap((z@w/(w.sum()+.14)-.35)/.38)
        arrive=np.minimum.accumulate(blur(alive,1.1))
        move[i]=min(.9*span,float(arrive.sum()*STEP))
    return move

def apply_times(notes,d,shift,extension):
    out=[dict(n) for n in notes]
    start=d['start'];end=d['end'];part=d['part']
    for p in np.unique(part):
        ids=np.flatnonzero(part==p)
        knots=np.unique(np.r_[start[ids],end[ids]])
        ordinal=np.searchsorted(knots,start[ids])
        cutoff=np.searchsorted(knots,end[ids])
        dest=knots+np.interp(knots,d['center'],shift)
        weights=np.ones(len(knots))
        weights[ordinal]=8.
        changes=np.zeros_like(knots)
        np.maximum.at(changes,cutoff,extension[ids])
        changes[ordinal]=0.
        dest+=changes
        # Preserve every tied boundary, clear rest and chord relationship.
        delta=np.minimum(np.diff(knots)*.45,.10)
        floor=np.r_[0.,np.cumsum(delta)]
        if floor[-1]>=d['duration']:
            floor*=.94*d['duration']/floor[-1]
        z=isotonic_regression(dest-floor,weights=weights).x
        z=np.clip(z,0.,d['duration']-floor[-1])+floor
        roundout=np.round(z,6)
        if np.all(np.diff(roundout)>0.) and roundout[-1]<=d['duration']:
            z=roundout
        for j,i in enumerate(ids):
            out[i]['start']=float(z[ordinal[j]])
            out[i]['end']=float(z[cutoff[j]])
    return out

def variants(notes,folder,modes=MODES,bank=None):
    modes=tuple(modes)
    if not set(modes).issubset(MODES):
        raise ValueError('unknown mode')
    if not notes:
        return {m:([],dict(mode=m,count=0)) for m in modes}
    if bank is None:
        bank=fingerprint(Path(folder),np.unique([n['midi'] for n in notes]))
    d=collect(notes,bank)
    signal=phase_observations(d)
    results={}
    for mode in modes:
        shift,center=estimate(d,signal,mode)
        ext=sustain_end(d,bank) if mode=='ring' else np.zeros(len(notes))
        out=apply_times(notes,d,shift,ext)
        if any(n['start']>=n['end'] or n['start']<0 for n in out):
            raise ArithmeticError('unordered retiming')
        delta=np.array([n['start'] for n in out])-d['start']
        stats=dict(mode=mode,count=len(out),groups=len(d['center']),
                   period_s=round(d['period'],5),regular=round(d['regular'],4),
                   accented=round(signal['accent'],4),
                   acoustic_delays_ms=np.round(signal['phase']*1000,2).tolist(),
                   phase_ms=round(1000*center,2),
                   change_ms_p10_p50_p90=np.round(np.percentile(delta,[10,50,90])*1000,2).tolist(),
                   sustained_ends=int(np.sum(ext>.02)))
        results[mode]=(out,stats)
    return results

def adjust(notes,folder,mode='diction'):
    return variants(notes,folder,[mode])[mode]

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--prefix',default='ax')
    ap.add_argument('--input',type=Path,default=Path('refined.json'))
    ap.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    a=ap.parse_args()
    rows=json.loads((a.folder/a.input).read_text(encoding='utf-8-sig'))
    a.out.mkdir(parents=True,exist_ok=True)
    for mode,(arr,report) in variants(rows,a.folder,a.modes).items():
        clean=[{k:n[k] for k in ('part','midi','start','end')} for n in arr]
        (a.out/(a.prefix+'_'+mode+'.json')).write_text(
            json.dumps(clean,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        print(json.dumps(report))
