"""Separate repeated narrow spectral atoms from moving harmonic families."""
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx
import contour
P=np.arange(32,85)
HOP=.014
def clip(x):return np.clip(x,0,1)
def smooth(x,d=.03):return gf(x,d/HOP,axis=0,mode='nearest')

def field(data):
    sec,f,p,w,r,i,k,s,t=data.T
    fp=69.+12*np.log2(f/440.)
    q=(p>-71.)&(fp>=29)&(fp<112)&(s<1.70)
    data=data[q];fp=fp[q]
    sec,f,p,w,r,i,k,s,t=data.T
    frame=np.rint(sec/HOP).astype('i');length=frame[-1]+1
    peak=np.full(length,-85.,'f')
    np.maximum.at(peak,frame,p)
    peak=np.maximum(-42,smooth(peak,.075))[frame]
    # Stable spectra are compared per narrow frequency, including overtones.
    # Estimate the local direction through a set of snapshots in each band.
    bins=np.round(fp*3).astype('i')
    g=bins+frame*350
    def fold(z):return np.bincount(g,weights=z,minlength=length*350).reshape((length,350)).astype('f')
    amp=np.exp((p-peak)*.087)
    weight=smooth(fold(amp),.049)
    def ave(z):return (smooth(fold(amp*z),.049)/(weight+1.e-6))[frame,bins]
    pan=ave(r);imag=ave(i);wide=ave(1-2*w)
    power=np.sqrt(clip(pan**2+imag**2+wide**2))
    delta=fp-bins/3
    mean=ave(delta);std=np.sqrt(np.maximum(0,ave(delta**2)-mean**2))
    stable=clip((power-.79)/.21)*clip((.060-std)/.046)*clip((ave(t)-.81)/.175)
    m=bins/3.+mean
    # Frequency and pan must both recur in remote time intervals. This is
    # especially useful for partials of a fixed keyboard, including stretched tuning.
    return dict(frame=frame,pitch=fp,hz=f,db=p,rel=p-peak,pan=pan,imag=imag,wide=wide,
                level=w,strength=power,offset=std,stable=stable,average=m,sharp=k,shoulder=s,fixed=t)
def catalogue(d):
    role=d['stable'];freq=d['average']
    conf=clip((d['rel']+35.)/18.)*role
    keep=(conf>.56)
    # Subdivide every semitone into bins of roughly 6 cents. Regions of
    # recurring tuning can be distinct from any equal-tempered key.
    bins=np.rint(freq*16).astype('i')
    frame=d['frame'];near=np.zeros(len(freq),'f')
    coarse=np.floor(freq*.67).astype(int)
    order=np.argsort(coarse,kind='stable')
    group,at=np.unique(coarse[order],return_index=True)
    for l,r in zip(at,np.r_[at[1:],len(freq)]):
        ids=order[l:r]
        take=ids[keep[ids]]
        if len(take)<15:continue
        cand=take[np.argsort(-conf[take])[0:min(640,len(take)):2]]
        x=np.stack((d['pan'][cand],d['imag'][cand],d['wide'][cand]),-1)
        s=freq[cand];time=frame[cand]
        sr=np.maximum(.024,.042*(300/d['hz'][cand])**.25)
        aff=np.exp(-.5*((s[None,:]-s[:,None])/sr[:,None])**2+(x@x.T-1)*11.)
        remote=(np.abs(time[:,None]-time[None,:])>1.8/HOP)
        support=aff*remote*conf[cand][None]
        vis=np.ones(len(cand))
        for _ in range(10):
            votes=(support@vis)*vis
            j=votes.argmax()
            if votes[j]<2.15:break
            a=aff[j]*conf[cand]*vis
            v=(a@x)/a.sum();v/=max(np.linalg.norm(v),1.e-6)
            fk=(a@s)/a.sum()
            dist=d['pan'][ids]*v[0]+d['imag'][ids]*v[1]+d['wide'][ids]*v[2]
            model=np.exp(9.8*(dist-1)-.5*((freq[ids]-fk)/(.045+11./d['hz'][ids]))**2)
            model*=clip(votes[j]/9.)
            near[ids]=np.maximum(near[ids],model)
            vis[aff[j]>.045]=0.
    return near

def stamps(raw):
    d=field(raw)
    recurring=catalogue(d)
    # Soft suppression instead of a hard stereo subtraction.
    center=np.sqrt(d['level'])
    rel=d['rel'];f=d['hz']
    power=d['strength']
    stable=d['stable']
    width=clip((center-.025)/.11)
    near=clip((.115-center)/.105)
    tune=np.exp(-.5*((d['average']-np.rint(d['average']))/.06)**2)
    instrument=clip(.71*recurring+.15*stable+.25*stable*tune)
    height=clip((d['db']+70)/18)
    power=clip((rel+42)/30)*height
    lower=clip((f-70)/230)
    meter=clip(1.-d['shoulder']/1.7)*clip((d['sharp']-.43)/.93)
    clean=clip((d['fixed']-.30)/.61)
    look=clip((d['offset']-.011)/.049)
    floating=clip(.45*look+.39*(1-stable)+.32*clip((.98-d['strength'])/.28))
    diffuse=.60*floating+.25*width+.15*meter
    led=near*(.4+.6*clean)*(1.-instrument)
    choir=diffuse*(1-.95*instrument)*(.2+.8*width)
    # Center subtraction is not available for a collapsed mix.
    if np.mean(width[power>.65])<.03:
        led*=0.
        choir=(.37+.63*floating)*(.28+.72*meter)*(1-.74*instrument)
    sal=power**1.27*(.44+.56*meter)*(.55+.45*clean)
    return d,np.stack((sal,sal*choir,sal*led,sal*instrument,sal*floating),1)

def stacks(p,steps=12,block=128):
    from scipy.ndimage import maximum_filter1d as mx
    pitch,frame,val=[p[n] for n in ('pitch','frame','values')]
    N=frame[-1]+1;L=len(P)
    data=np.zeros((N,L,11),dtype='f')
    # Reward harmonic series with coherent short-term fluctuations. The
    # offsets of overtones must agree at the sub-semitone level.
    base=np.arange(L*steps)+(32-28)*steps-steps//2
    order=np.arange(1,14)
    delta=np.rint(steps*12*np.log2(order)).astype('i')
    at=base[None]+delta[:,None]
    hz=440*np.exp2(((base-41*steps)/steps)/12)
    kind=(np.repeat(hz[None],13,0)*order[:,None]<4850).astype('f')
    q=order[:,None]**-.36*kind
    q=q.astype('f')
    odd=(order%2==1)[:,None]
    even=(order%2==0)[:,None]
    low=(order<4)[:,None]
    high=(order>=4)[:,None]
    masks=np.stack((odd*q,even*q,low*q,high*q),2).astype('f')
    bounds=np.round((pitch-28)*steps).astype(int)
    for start in range(0,N,block):
        stop=min(start+block,N)
        k=slice(start,stop);n=stop-start
        lo,hi=np.searchsorted(frame,[start,stop])
        s=np.zeros((n,105*steps,5),'f')
        np.maximum.at(s,(frame[lo:hi]-start,bounds[lo:hi]),val[lo:hi])
        s=mx(s,3,axis=1)
        broad=mx(s,5,axis=1)
        s=.65*s+.35*broad
        # Favor a high partial only when a lower one is present nearby.
        pure=s[:,at,1]
        mat=(pure*q).sum(1)
        pick=np.arange(n)[:,None]
        row=mat.reshape(n,L,steps)
        tune=np.exp(-.5*((np.arange(steps)/steps-.5)/.36)**2)
        peaki=(row*(.76+.24*tune)).argmax(2)
        loc=np.arange(L)[None,:]*steps+peaki
        kset=at[:,loc].transpose(1,2,0)
        full=s[pick[:,:,None],kset]
        m=masks[:,loc].transpose(1,2,0,3)
        y=full[:,:,:,1]
        z=(y[:,:,:,None]*m).sum(2)
        weight=q[:,loc].transpose(1,2,0)
        ca=(full*weight[:,:,:,None]).sum(2)
        peak=pure.reshape(n,13,L,steps).max(-1)
        incoherent=(peak*q[:,::steps]).sum(1)
        harmonic=ca[:,:,1]
        specificity=harmonic/(.065+incoherent)
        contrast=harmonic-row.mean(2)
        # Bounded observations. The separate instrument and solo fields
        # remain independent so a choir note can coexist with either one.
        data[k]=np.concatenate((ca,z,contrast[:,:,None],specificity[:,:,None]),2)
    return data

def project(z):
    raw,choir,lead,inst,float_,odd,even,low,high,edge,specific=np.moveaxis(z,-1,0)
    # Require evidence at an odd partial when the octave above is stronger.
    def offset(x,k):
        y=np.zeros_like(x)
        if k>0:y[:,:-k]=x[:,k:]
        else:y[:,-k:]=x[:,:k]
        return y
    a=smooth(choir,.035);maximum=mx(a,5,axis=1)
    own=clip((smooth(odd,.04)-.57)/1.37)
    root=clip((smooth(low,.04)-.39)/1.31)
    lines=clip((smooth(edge,.032)-.41)/1.23)
    texture=clip((smooth(high,.045)-.76)/1.52)
    focus=clip((smooth(specific,.036)-.61)/.32)
    level=clip((a-1.08)/2.16)
    broad=clip((maximum-a-.05)/.86)
    double=clip((offset(a,12)-a+.25)/.86)
    sub=clip((offset(a,-12)-a+.20)/.88)
    inst0=clip((smooth(inst,.025)-.26)/1.06)
    p=.28*level+.22*own+.19*root+.17*lines+.16*texture+.10*focus
    p*=1-.79*broad
    p*=1-.71*(1-own)*double-.17*sub
    p-=.11*inst0*(1.-own)
    return dict(pitch=p,odd=own,root=root,moving=level,clarity=lines,edge=texture,
                harmonic=focus,other=inst0,solo=smooth(lead,.024),energy=smooth(raw,.033))
def grid_values(z,grid,delay=.035):
    base=(grid[:-1]+delay)
    phase=np.diff(grid)
    idx=np.rint((base[:,None]+phase[:,None]*np.linspace(.15,.84,8))/HOP).astype(int)
    idx=idx.clip(0,len(z['pitch'])-1)
    return {k:x[idx].mean(1) for k,x in z.items()}
def analyze(folder,grid=None):
    d,s=stamps(contour.peaks(contour.load(folder)))
    z=stacks(dict(frame=d['frame'],pitch=d['pitch'],values=s))
    r=project(z)
    return grid_values(r,grid) if grid is not None else r
