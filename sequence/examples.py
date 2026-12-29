"""Independent oscillator and masking exercises for the unit-level classifier.
Every event is newly randomized. No listening files or target labels are read.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import fftconvolve
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'learn'))
from acoustic_probes import FS,KEYS,vowel,ringing,pan_add,env
UNITS=24
MIDIS=KEYS
def make(seed):
    r=np.random.default_rng(seed)
    span=float(r.uniform(.125,.211))
    d=span*(1+r.normal(0,.022,UNITS)+r.uniform(-.12,.12)*np.linspace(-1,1,UNITS))
    edges=.265+np.r_[0,np.cumsum(d)]
    n=int((edges[-1]+.43)*FS)
    # Four independent registers, plus a possible single direct source.
    y=np.zeros((UNITS,len(KEYS),10),np.uint8)
    mix=np.zeros((3,n,2),dtype='f')
    region=r.uniform(-4.,3.)
    root=int(r.integers(45,57))
    scale=np.array([0,2,4,5,7,9,11])
    if r.random()<.25:scale=np.array([0,2,3,5,7,8,10])
    scale=np.sort((root+scale)%12)
    base=r.integers(0,7)
    def harmony(j):
        number=np.array([0,2,4,6])
        if r.random()<.16:number[1]=3
        z=scale[(number+j)%7]
        return z[:r.choice([3,4],p=[.68,.32])],int(z[0])
    changes=[];k=0
    while k<UNITS:
        pcs,b=harmony((base+int(r.integers(0,7)))%7)
        stop=int(k+r.choice([2,4,6,8],p=[.10,.47,.12,.31]))
        for _ in range(k,min(stop,UNITS)):changes.append((pcs,b))
        k=stop
    cmodes=[[1,1,1,1],[1,1,0,0],[0,0,1,1],[1,1,1,0],[1,0,1,0],[0,1,1,1],[1,0,0,1],[0,0,0,0]]
    kind=int(r.choice(len(cmodes),p=[.68,.062,.039,.038,.034,.033,.034,.08]))
    solo=kind==7 or r.random()<.28
    choir=kind!=7
    def pitches(before,a,idx,octs=False):
        pcs,rt=changes[idx]
        centers=np.array([69,64,58,51])+region
        if before is not None:centers=.52*before+.48*centers
        shift=r.normal(0,2)
        vals=[]
        for j in range(4):
            valid=MIDIS[np.isin(MIDIS%12,pcs)]
            if r.random()<.22:valid=MIDIS[np.isin(MIDIS%12,scale)]
            if j==3 and r.random()<.35:valid=MIDIS[MIDIS%12==rt]
            if j and vals[-1]>=44:valid=valid[valid<=vals[-1]]
            x=centers[j]+shift+r.normal(0,2.3)
            if not len(valid):valid=MIDIS
            vals.append(int(valid[np.argmin(abs(valid-x))]))
        if octs:
            top=vals[0]
            if top<60:top+=12
            vals=[top,top,top-12,top-12]
        elif r.random()<.27:
            j=int(r.integers(0,3));p=r.choice(vals[j:j+2])
            vals[j]=vals[j+1]=p
        return np.maximum(36,np.minimum(79,np.array(vals)))
    # repeated timbre and independent syllable renewals at each register
    events=[]
    busy=r.random()<.30
    single_chord=r.random()<.06
    def arrange(lead=False):
        if lead and not solo or not lead and not choir:return
        at=int(r.choice([0,0,0,1,2,4,8]))
        prev=None
        current=kind
        melody=r.random()<.22
        fast=busy
        while at<UNITS:
            if r.random()<.10:
                at+=int(r.choice([1,2,2,3,4,8]));prev=None
                if at>=UNITS:break
            span0=int(r.choice([1,2,3,4,6,8],p=([.62,.27,.035,.055,.01,.01] if fast else [.12,.49,.07,.21,.075,.035])))
            if r.random()<.14:fast=not fast
            end=min(UNITS,at+span0)
            if lead:
                center=58+region+r.uniform(-6,8) if prev is None else .72*prev[0]+.28*(60+region)
                valid=MIDIS[np.isin(MIDIS%12,scale)]
                pitch=np.array([np.clip(valid[np.argmin(abs(valid-(center+r.normal(0,3.2))))],42,79)])
                live=[1]
            else:
                if r.random()<.065:
                    current=r.choice([0,0,1,2,3,4,5,6]);melody=r.random()<.23
                live=cmodes[current]
                pitch=pitches(prev,at,at,melody)
            if prev is not None:
                if single_chord or r.random()<.34:pitch=prev.copy()
                elif not lead and r.random()<.38:
                    k=(r.random(4)<.36)
                    pitch[k]=prev[k];pitch=np.sort(pitch)[::-1]
            knobs=np.array([r.uniform(310,860),r.uniform(940,2140),r.uniform(2080,3120)])
            delay=r.normal(.009,.022)
            for i,play in enumerate(live):
                if not play:continue
                k=4 if lead else i
                m=int(pitch[i]);ev=events
                same=next((e for e in ev[-5:] if e[0]==k and e[1]==m and e[3]==at),None)
                if same is not None and (r.random()<.16 or single_chord and r.random()<.45):
                    same[3]=end
                else:
                    events.append([k,m,at,end,knobs,delay])
            prev=pitch;at=end
    arrange(False);arrange(True)
    tune=np.clip(r.normal(0,.058),-.23,.22)
    unsteady=r.uniform(.25,1.22)
    sigma=r.uniform(.021,.164)
    density=int(r.choice([1,2,3,4,6],p=[.06,.33,.24,.22,.15]))
    count=r.integers(max(1,density-1),density+2,4)
    locations=r.uniform(.015,.29)*np.linspace(-1,1,4)*r.choice([-1,1])
    wide=r.uniform(.10,.41)
    roles=r.normal(0,.20,(4,8))
    seat=np.clip(locations[:,None]+r.normal(0,wide,(4,8)),-.63,.63)
    # Equal powers are uncommon, particularly under the moving upper part.
    rate=np.exp(r.normal(0,.28,5))
    rate[4]=r.uniform(.87,2.08)
    if r.random()<.40:rate[int(r.integers(4))]*=r.uniform(.2,.65)
    prior=np.full(5,0)
    behind=r.normal(.02,.020)
    progress=r.uniform(-.045,.045)
    for k,m,a,b,knobs,skew in events:
        yd=y[a:b,m-32];yd[:,k]=1;yd[0,k+5]=1
        soloist=k==4;family=1 if soloist else 0
        st=edges[a]+behind+progress*a/UNITS+skew+r.normal(.008,.017)
        finish=edges[b]+behind+progress*b/UNITS+r.normal(-.008,.026)
        previous=(prior[k]-m)*r.uniform(.06,.45) if prior[k] else r.uniform(-.8,.32)
        prior[k]=m
        times=1 if soloist else count[k]
        gain=r.uniform(.52,1.31)*rate[k]
        lead_pan=r.normal(0,.023)
        for s in range(times):
            knock=st+(0 if soloist else r.normal(0,.014))
            n0=int(max(.066,finish-knock+r.normal(0,.016))*FS)
            pan=lead_pan if soloist else seat[k,s]
            strength=gain*(1. if soloist else np.exp(roles[k,s])/np.sqrt(times))
            x=vowel(r,m,knobs*(1+(2-k)*.042),strength,n0,1,previous,tune+r.normal(0,sigma),unsteady)
            pan_add(mix[family],int(knock*FS),x,pan)
        # Synthetic plosives, aspiration, noise and brief unvoiced transitions.
        if r.random()<.67:
            delta=r.uniform(.01,.09)
            q=int(delta*FS)
            noise=r.normal(0.,1.,q)
            v=np.diff(noise,prepend=0.)*np.hanning(q)
            v*=r.uniform(.012,.3)*gain
            pan_add(mix[family],int((st-delta*.87)*FS),v,lead_pan if soloist else locations[k])
    loud=r.uniform(.05,1.25)
    if r.random()<.10:loud=0.
    centered=r.uniform(.12,.53)*r.choice([-1.,1.])
    for low in (True,False):
        if not loud or low and r.random()<.25:continue
        at=0
        while at<UNITS:
            end=min(UNITS,at+int(r.choice([1,2,3,4,6],p=[.13,.44,.07,.29,.07])))
            pcs,root=changes[at]
            if low:
                bottom=int(r.choice([28,35,39]))
                vals=[bottom+((root-bottom)%12)]
            else:
                valid=MIDIS[np.isin(MIDIS%12,pcs)&(MIDIS>43)]
                low0=int(r.integers(0,max(1,len(valid)-6)))
                vals=valid[low0:low0+int(r.integers(1,6))]
            for m in vals:
                start=edges[at]+r.normal(0,.019)
                dur=(edges[end]-start)*r.uniform(.68,1.5)+r.uniform(.05,.39)
                X=ringing(r,int(m),max(620,int(FS*dur)),low)
                pos=r.uniform(-.055,.055) if low else np.clip((m-58)*centered/20.+r.normal(0,.067),-.61,.61)
                pan_add(mix[2],int(start*FS),X*loud*r.uniform(.54,1.83),pos)
            at=end
    if r.random()<.72:
        impact=r.uniform(.35,1.74)
        T=np.arange(FS//3)/FS
        kick=np.exp(-T*21)*np.sin(2*np.pi*(r.uniform(46,92)*T+1.45*(1-np.exp(-T*39))))
        burst=r.normal(0,1,len(T))*np.exp(-T*r.uniform(14,45))
        for j in range(UNITS):
            a=int(edges[j]*FS)
            if j%4==0 or r.random()<.07:pan_add(mix[2],a,impact*r.uniform(.9,2.3)*kick,0.)
            if j%4==2 or r.random()<.13:pan_add(mix[2],a,impact*r.uniform(.08,.88)*burst,.04)
            if j%2==0:
                hat=r.normal(0,1,len(T))*np.exp(-T*27)
                pan_add(mix[2],a,r.uniform(.01,.24)*np.diff(hat,prepend=0.),r.uniform(-.46,.46))
    for i in range(3):
        life=r.uniform(.35,1.94)
        t=np.arange(round(FS*life))/FS
        ir=r.normal(0,1,(len(t),2))*np.exp(-6.91*t[:,None]/life)
        ir[:int(.012*FS)]=0.;ir/=np.sqrt((ir*ir).sum(0,keepdims=True))
        for _ in range(4):ir[r.integers(90,990)]+=r.normal(0,.21,2)
        f=fftconvolve(mix[i].mean(1,keepdims=True),ir,axes=0)[:n]
        mix[i]+=f*r.uniform(.015,.21 if i==1 else .41)
    x=mix.sum(0)
    x/=max(.0001,float(x.std()))
    x+=r.normal(0,r.uniform(.001,.019),x.shape)
    x=np.tanh(x*r.uniform(.045,.46))
    if r.random()<.08:x[:]=x.mean(1,keepdims=True)
    if r.random()<.16:x=x[:,::-1]
    return x,edges,y
