"""Deterministic, independently sampled acoustic probes. No music or recordings."""
import numpy as np
from scipy.signal import fftconvolve

def random_pitch_set(rng):
    width=rng.integers(1,8)
    low=rng.integers(32,58)
    numbers=set([low])
    while len(numbers)<width:
        step=rng.choice([3,4,5,7,9,12,16,19,24],p=[.11,.13,.10,.14,.06,.20,.04,.15,.07])
        if rng.random()<.49:
            target=int(rng.choice(list(numbers)))+step
        else:target=int(rng.integers(low+1,81))
        if target<=82:numbers.add(target)
    return sorted(numbers)

def voice(rng,sr,count,pitch,tuning,gain,thin=False,alternative=False):
    # Several independent frequencies may sing the same nominal note.
    t=np.arange(count)/sr
    table_size=1024
    f0=440*np.exp2((pitch-69)/12)
    nh=min(int(sr*.46/f0),rng.integers(8,36))
    h=np.arange(1,nh+1)
    y=np.zeros(count)
    attack=rng.uniform(.014,.110)
    release=rng.uniform(.020,.155)
    family=int(rng.integers(1,5))
    model=np.maximum(0,np.log2(h*f0))
    widths=np.array([150,300,540])
    centers=[rng.uniform(330,900),rng.uniform(950,2100),rng.uniform(2250,3200)]
    weights=h**-rng.uniform(.78,1.6)
    for fc,w in zip(centers,widths):
        weights*=1+rng.uniform(.4,3.4)*np.exp(-.5*((h*f0-fc)/(w*rng.uniform(.5,1.1)))**2)
    weights*=np.exp(rng.normal(0,.16,nh))
    if thin:weights[1]=max(weights[1],weights[0]*rng.uniform(1.6,4.5))
    if alternative:
        weights*=np.power(h,np.log(rng.uniform(.70,1.21)))
    for j in range(family):
        amps=weights*np.exp(rng.normal(0,.20,nh))
        phase=rng.uniform(-np.pi,np.pi,nh)
        w=np.zeros(table_size//2+1,complex)
        w[h]=amps*np.exp(1j*phase)
        table=np.fft.irfft(w)
        table/=max(1.e-9,table.std())
        vib=rng.uniform(1,20)*np.sin(2*np.pi*rng.uniform(3.4,6.9)*t+rng.uniform(0,6))
        drift=np.interp(t,np.linspace(0,t[-1],7),rng.normal(0,rng.uniform(.3,5),7))
        start=rng.uniform(-20,9)*np.exp(-t/rng.uniform(.021,.105))
        cents=tuning+rng.uniform(-10,10)+vib+drift+start
        idx=np.cumsum(f0*table_size/sr*np.exp2(cents/1200))
        k=idx.astype('i')
        y+=(1.-idx+k)*table[k%table_size]+(idx-k)*table[(k+1)%table_size]
    y/=max(1.e-8,np.sqrt(np.mean(y**2)))
    shape=np.sin(.5*np.pi*np.clip(np.minimum(t/attack,(t[-1]-t)/release),0.,1.))**2
    if alternative:shape=np.sqrt(shape)
    changes=np.interp(t,np.linspace(0,t[-1],6),rng.uniform(-3.,3.,6))
    return y*shape*10**((gain+changes)/20)

def room(rng,sr,x,wet,rt):
    if not wet:return x
    # A colored diffuse tail with discrete early returns and crossfeed.
    t=np.arange(round(sr*min(1.55,rt)))/sr
    out=np.zeros_like(x)
    for ch in (0,1):
        noise=rng.standard_normal(len(t))
        decay=10**(-3*t/rt)
        width=rng.integers(1,7)
        h=np.convolve(noise,np.ones(width),mode='same')*decay
        h[t<rng.uniform(.018,.058)]=0
        h/=np.linalg.norm(h)+1e-12
        t0=rng.integers(round(sr*.006),round(sr*.053),8)
        h[t0]+=rng.uniform(-.44,.44,len(t0))
        feed=rng.uniform(.08,.75)
        out[:,ch]=fftconvolve((1-feed)*x[:,ch]+feed*x[:,1-ch],h)[:len(x)]
    return x+out*(wet*np.sqrt(np.sum(x*x)/(1e-9+np.sum(out*out))))

def mixture(seed,sr=16000,duration=2.4):
    rng=np.random.default_rng(seed)
    pitches=random_pitch_set(rng)
    time0=rng.uniform(.13,.35)
    time1=rng.uniform(.67,.92)*duration
    tune=rng.uniform(-21,21)
    x=np.zeros((round(sr*duration),2))
    meta=[]
    for j,m in enumerate(pitches):
        onset=time0+rng.uniform(0,.10)
        end=time1-rng.uniform(0,.08)
        if j and rng.random()<.26:onset+=rng.uniform(.10,.40)*(time1-time0)
        if j and rng.random()<.23:end-=rng.uniform(.10,.29)*(time1-time0)
        a=round(onset*sr);b=round(end*sr)
        gain=rng.uniform(-5.,3.)
        if j and rng.random()<.16:gain-=rng.uniform(5,14)
        pan=rng.uniform(-.79,.79)
        line=voice(rng,sr,b-a,m,tune,gain,rng.random()<.13)
        x[a:b]+=line[:,None]*np.sqrt([1-pan,1+pan])
        meta.append([int(m),a/sr,b/sr,pan])
    wet=0. if rng.random()<.31 else rng.uniform(.03,.51)
    x=room(rng,sr,x,wet,rng.uniform(.22,1.72))
    if rng.random()<.42:
        x=np.repeat(x.mean(1)[:,None],2,1)
        for n in meta:n[-1]=0.
    x+=rng.standard_normal(x.shape)*np.sqrt(np.mean(x*x))*10**(rng.uniform(-72,-33)/20)
    x=x.astype('f')/max(1e-8,float(np.max(abs(x))))
    return sr,x,meta,float(tune+rng.uniform(-8,8))
