"""Random diagnostic chord and interference mixtures with known latent components.
No external material, catalogue melodies, audio files, score data or fixed songs.
"""
import numpy as np
from scipy.signal import fftconvolve,lfilter
from chamber import FS,HOP,DT,KEYS,CHANNELS,features
FRAMES=108
def pan_add(y,k,v,pan):
    a=max(0,k);b=min(len(y),k+len(v))
    if b<=a:return
    tmp=v[a-k:b-k]
    y[a:b,0]+=tmp*(1-pan)
    y[a:b,1]+=tmp*(1+pan)
def env(rng,n,fn):
    g=rng.normal(size=(int(np.ceil(n*fn/FS))+2,))
    return np.interp(np.arange(n)*fn/FS,np.arange(len(g)),g)
def vowel(rng,pitch,knobs,gain,n,style,prior,detune,drift):
    f0=440*2.**((pitch-69+detune)/12)
    h=np.arange(1,min(40,int(.485*FS/f0))+1)
    f=f0*h
    width=rng.uniform(.72,1.34)
    peaks=knobs*(1+rng.normal(0,.035,len(knobs)))
    amps=np.power(h,-rng.uniform(.84,1.63))
    hvar=np.exp(rng.normal(0,.29,len(h)))
    form=np.array([rng.uniform(1.7,8),rng.uniform(1.8,8.5),rng.uniform(1.2,6.)])*(1+.2*style)
    boosts=np.exp(-.5*((f[:,None]-peaks[None])/(np.array([106,162,260])[None]*width))**2)@form
    amps=amps*hvar*(1+boosts)
    if rng.random()<.13:amps[0]*=rng.uniform(.13,.44)
    if rng.random()<.14:amps[1::2]*=rng.uniform(.14,.55)
    amps/=np.linalg.norm(amps)+1.e-8
    t=np.arange(n)/FS
    delta=rng.uniform(.06,.47)*np.sin(2*np.pi*rng.uniform(4.1,7.6)*t+rng.uniform(0,6.28))*np.clip(t*rng.uniform(2,11),.1,1.)
    delta=delta+rng.uniform(.022,.17)*env(rng,n,8.)
    delta*=drift
    delta+=rng.uniform(-.16,.16)*(t/max(.1,n/FS))
    delta+=np.clip(prior+rng.uniform(-.52,.32),-1.8,1.2)*np.exp(-t/rng.uniform(.012,.068))
    ph=np.cumsum(f0/FS*2**(delta/12))
    phase=rng.uniform(0,6.28,len(h))
    table=np.zeros(1025,dtype=complex)
    table[h]=amps*np.exp(1j*phase)*1024
    cycle=np.fft.irfft(table,2048)
    x=ph*2048;a=x.astype(int)
    samples=cycle[a%2048]*(1-x+a)+cycle[(a+1)%2048]*(x-a)
    r=rng.uniform(.016,.115);s=rng.uniform(.015,.117)
    envelope=np.minimum(1,t/r)*np.minimum(1,(n/FS-t)/s)
    envelope*=np.clip(1+.16*env(rng,n,11),.4,1.7)
    return (samples*(gain*envelope)).astype('f')
def ringing(rng,pitch,n,kind):
    f0=440*2**((pitch-69+rng.normal(0,.019 if kind else .032))/12)
    t=np.arange(n)/FS
    h=np.arange(1,min(19,int(.48*FS/f0))+1)
    amp=h**-rng.uniform(.58,1.8)*np.exp(rng.normal(0,.4,len(h)))
    if rng.random()<.3:amp[1::2]*=.22
    amp/=np.linalg.norm(amp)+1.e-8
    b=rng.uniform(0,.00012 if kind else .00032)
    f=f0*h*np.sqrt(1.+h*h*b)
    sig=np.zeros(n,dtype='f')
    decay=rng.uniform(.65,5.6)
    phase=rng.uniform(0,6.28,len(h))
    for i,a in enumerate(amp):
        det=phase[i]+np.sin(t*2*np.pi*rng.uniform(1.,4.))*rng.uniform(0,.2)
        decay1=decay*(1.+.125*i**.9)
        sig+=a*np.exp(-t*decay1)*np.sin(2*np.pi*f[i]*t+det)
    attack=rng.uniform(.001,.027)
    z=np.minimum(1.,t/attack)*np.minimum(1.,(n/FS-t)/.065)
    sig+=rng.normal(size=n)*.10*np.exp(-75*t)
    return sig*z
def block(rng,root,divisi=False):
    degrees=np.array(rng.choice([[0,3,7,10],[0,4,7,11],[0,4,7,10],[0,3,7,9],[0,5,7,9],[0,4,7,9]]))
    if rng.random()<.5:degrees=degrees[:3]
    choices=np.array(sorted(set(root+12*k+int(x) for k in range(-2,4) for x in degrees)))
    n=rng.choice([1,2,3,4,5,6],p=[.06,.11,.14,.53,.11,.05]) if divisi else rng.integers(1,5)
    if n>1 and rng.random()<.13:
        b=rng.integers(44,60)
        return sorted([int(b+12*rng.integers(0,2)) for _ in range(n)])
    target=np.linspace(rng.uniform(44,54),rng.uniform(62,75),n)+rng.normal(0,2.4,n)
    if n==1:target=np.array([rng.uniform(43,76)])
    sorted_out=[]
    for step in target:
        p=choices[np.argmin(abs(choices-step))]
        if rng.random()<.08:p+=rng.choice([-2,1,2,-1])
        sorted_out.append(int(np.clip(p,35,80)))
    return sorted(sorted_out)
def chord_probe(seed):
    rng=np.random.default_rng(seed)
    L=FRAMES*HOP;seconds=L/FS
    samples=np.zeros((3,L,2),dtype='f')
    Y=np.zeros((FRAMES,53,len(CHANNELS)),dtype='f');ft=np.arange(FRAMES)*DT
    tune=rng.normal(0,.065);tune=np.clip(tune,-.22,.22)
    vpan=rng.uniform(.055,.45)*rng.choice([-1.,1.])
    spread=rng.uniform(.10,.45)
    center=rng.uniform(.88,1.15)
    det=rng.uniform(.026,.205)
    drift=rng.uniform(.33,1.08)
    singers=int(rng.choice([1,2,3,4,6],p=[.055,.29,.30,.24,.115]))
    direct=float(abs(rng.normal(0,.035)))
    level=np.exp(rng.normal(0,.38,4))
    if rng.random()<.105:level[1]*=.27
    pc=rng.random();accompanied=pc>.14
    choir=pc<.81
    lead=pc>.70 or rng.random()<.30
    if rng.random()<.05:lead=False;choir=False
    key=rng.integers(43,55)
    beat=rng.uniform(.126,.372)
    key_changes=[int(key+q) for q in rng.choice([0,2,3,4,5,7,9,10,12],size=8)]
    def root(t):return key_changes[int(t/(beat*4))%8]
    def vowel_batch(role):
        solo=role==1;ch=samples[role]
        a=rng.uniform(-.15,.35);previous=[]
        basegain=rng.uniform(.38,1.60) if not solo else rng.uniform(.72,2.3)
        while a<seconds:
            dur=float(beat*rng.choice([1,2,3,4,5],p=[.43,.27,.13,.12,.05]))
            if rng.random()<.132:
                a+=dur;previous=[];continue
            pitchset=block(rng,root(a),True) if not solo else [int(rng.integers(47,76))]
            if previous and rng.random()<.65:
                pitchset=previous.copy()
                if rng.random()<.77:
                    indices=rng.choice(len(pitchset),size=rng.integers(1,len(pitchset)+1),replace=False)
                    for i in indices:pitchset[i]=int(np.clip(pitchset[i]+rng.choice([-5,-3,-2,-1,1,2,3,4,5]),36,80))
                pitchset=sorted(pitchset)
            knobs=np.array([rng.uniform(300,930),rng.uniform(800,2080),rng.uniform(2060,3170)])*center
            for idx,m in enumerate(pitchset):
                if len(pitchset)>1 and rng.random()<.055:continue
                slot=int(np.clip(round(idx/max(len(pitchset)-1,1)*3),0,3))
                start=a+rng.normal(.015,.017)
                end=a+dur+rng.uniform(-.045,.06)
                if rng.random()<.06:end-=.11*dur
                v=Y[:,m-32]
                use=(ft>=start-.004)&(ft<end-.012)
                already=v[use,2].copy()
                v[use,role]=1;v[use,2]=1
                v[use,5]=np.maximum(v[use,5],already)
                v[:,4]=np.maximum(v[:,4],np.clip(1-abs(ft-start)/.073,0,1))
                if idx<len(previous):prior=(previous[idx]-m)*rng.uniform(.03,.42)
                else:prior=rng.uniform(-.85,.26)
                gain=basegain*level[slot]*np.exp(rng.normal(0,.31))
                count=1 if solo else singers
                for k in range(count):
                    onset=start+(rng.normal(0,.019) if not solo else 0)
                    n=int(max(.075,end-onset+rng.normal(0,.025))*FS)
                    pan=direct*rng.choice([-1.,1.]) if solo else np.clip(vpan*(.5-slot/3)+rng.normal(0,spread),-.7,.7)
                    amplitude=gain*rng.uniform(.64,1.21)/np.sqrt(count)
                    shift=tune+rng.normal(0,det)
                    y=vowel(rng,m,knobs,amplitude,n,slot/3,prior,shift,drift)
                    pan_add(ch,int(onset*FS),y,pan)
                if rng.random()<.53:
                    N=int(rng.uniform(.026,.094)*FS);h=rng.normal(0,1,N)
                    e=np.hanning(N)*gain*rng.uniform(.01,.24)
                    pan_add(ch,int((start-.049)*FS),np.diff(h,prepend=0.)*e,pan)
            a+=dur;previous=pitchset
    if choir:vowel_batch(0)
    if lead:vowel_batch(1)
    # Random sampled resonances, low tones and short broadband impacts.
    if accompanied:
        pianopan=rng.uniform(-.55,.55)
        inst=samples[2]
        for low in (False,True):
            if low and rng.random()<.38:continue
            a=rng.uniform(-.4,.18)
            gain=rng.uniform(.12,1.23) if not low else rng.uniform(.26,1.55)
            while a<seconds:
                dur=beat*int(rng.integers(1,5))
                if rng.random()<.14:a+=dur;continue
                if low:
                    p=int(root(a)+rng.choice([0,-12,-12,-24,-17,-5]))
                    bases=[int(np.clip(p,23,48))]
                else:bases=sorted(set(block(rng,root(a))))
                for m in bases:
                    onset=a+rng.normal(0,.027)
                    life=dur*rng.uniform(.7,1.75)+rng.uniform(.03,.35)
                    k=int(FS*onset);n=int(FS*life)
                    if 32<=m<85:Y[(ft>=onset)&(ft<onset+life*.82),m-32,3]=1
                    v=ringing(rng,m,n,low)
                    pan=rng.uniform(-.04,.04) if low else np.clip(pianopan*(m-56)/18+rng.normal(0,.09),-.73,.73)
                    pan_add(inst,k,v*(gain*rng.uniform(.52,1.45)),pan)
                a+=dur
        for j in range(int(seconds/beat)):
            if rng.random()<.45:continue
            k=int((j*beat+rng.normal(0,.012))*FS);t=np.arange(int(FS*.34))/FS
            noise=rng.normal(0,1,len(t));hit=np.diff(noise,prepend=0.)*np.exp(-t*rng.uniform(19,72))
            if rng.random()<.44:hit=2.9*np.sin(2*np.pi*(rng.uniform(38,108)*t+rng.uniform(.82,2.2)*(1-np.exp(-t*39))))*np.exp(-20*t)+.22*hit
            pan_add(inst,k,rng.uniform(.07,1.55)*hit,rng.uniform(-.18,.18))
    for i in range(3):
        if not np.any(samples[i]):continue
        life=rng.uniform(.32,1.96);t=np.arange(round(FS*life))/FS
        tail=rng.normal(0,1,(len(t),2))*np.exp(-6.91*t[:,None]/life)
        tail[:round(.012*FS)]=0;tail/=np.sqrt((tail**2).sum(0,keepdims=True))
        for k in range(6):
            v=int(FS*rng.uniform(.009,.08))
            tail[v]+=rng.normal(0,.18,2)
        y=fftconvolve(samples[i].mean(1,keepdims=True),tail,axes=0)[:L]
        samples[i]+=y*rng.uniform(.022,.21 if i==1 else .48)
    x=samples.sum(0);x/=max(1.e-8,float(np.std(x)))
    x+=rng.normal(0,rng.uniform(.0005,.039),x.shape)
    x=np.tanh(x*rng.uniform(.028,.36))
    if rng.random()<.095:x[:]=x.mean(1,keepdims=True)
    return x,Y
