"""Joint harmonic ownership on mono 12 kHz audio. Executed by the isolated worker.

Rows follow rerun.pkl [0][3] in path-major order. A lower frequency must
have its own fundamental and further harmonics outside the suspected
multiple's comb. Test divisions 2..6 down to 65 Hz even if absent from
the supplied candidates. Parent is the strongest plausible lower Hz,
harmonic its multiple (both zero if none). Independence measures evidence
against a shared comb. Retain is a pre-SATB decision, weight is continuous.
A synchronous exact doubling and a single timbre with stronger even
harmonics cannot be distinguished in general. Vowel changes, reverberation,
chord coincidences and vibrato can also confound these diagnostics.
"""
from pathlib import Path
import pickle
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
from scipy.fft import rfft
from scipy.special import softmax
from scipy.ndimage import gaussian_filter1d

w=Path(__file__).parent
def clip(x):
    return np.clip(x,0,1)

def analyze(paths,y):
    obs=np.concatenate(paths).astype(float)
    k=obs[:,0].astype(int)
    f=obs[:,2]
    n=len(f)
    cuts=np.cumsum(list(map(len,paths)))[:-1]
    def smooth(a,sigma=2):
        return np.concatenate([gaussian_filter1d(v,sigma,axis=0) for v in np.split(a,cuts)])
    rank=np.argsort(k)
    groups=np.split(rank,np.flatnonzero(np.diff(k[rank]))+1)
    # Probe off-list roots too. Prefer a nearby tracked root if available.
    mult=np.arange(2,7)
    roots=f[:,None]/mult
    tracked=np.zeros_like(roots,dtype=bool)
    for ix in groups:
        if len(ix)<2: continue
        distance=abs(roots[ix,:,None]/f[ix]-1)
        tracked[ix]=distance.min(axis=2)<.038
        roots[ix]=np.where(tracked[ix],f[ix][distance.argmin(axis=2)],roots[ix])
    win=np.hanning(1920)
    y=np.pad(y,960)
    h=np.arange(1,53)
    hz=f[:,None]*h
    valid=hz<=4900
    g=np.arange(1,13)
    allhz=np.column_stack([hz,(roots[:,:,None]*g).reshape(n,-1)])
    a=np.zeros_like(allhz)
    p=np.zeros_like(a)
    q=np.zeros_like(a)
    # Refine local peaks by parabolic interpolation in log magnitude.
    for s in range(0,n,384):
        sl=slice(s,s+384)
        frames,inv=np.unique(k[sl],return_inverse=True)
        spec=np.abs(rfft(y[frames[:,None]*480+np.arange(1920)]*win,8192,axis=1))
        step=12000/8192
        freq=allhz[sl].clip(12,4900)
        width=4+.007*freq
        def sample(at):
            return spec[inv[:,None],np.rint(at/step).astype(int)]
        t=np.linspace(-1,1,17)
        grid=np.stack([sample(freq+v*width) for v in t])
        at=np.rint((freq+t[grid.argmax(axis=0)]*width)/step)*step
        l,c,r=[np.log(sample(at+i*step)+1e-11) for i in (-1,0,1)]
        dp=np.clip(.5*(l-r)/np.minimum(l+r-2*c,-1e-8),-.6,.6)
        p[sl]=at+dp*step
        bg=np.median([sample(freq+v*(width+10)) for v in (-1.5,-1,1,1.5)],axis=0)
        a[sl]=np.exp(c-.25*(l-r)*dp)*(allhz[sl]<=4900)
        q[sl]=clip(1-bg/(a[sl]+1e-10))*clip((2*c-l-r)/.035)
    amp,peak,support=[v[:,:len(h)] for v in (a,p,q)]
    pa,pp,pq=[v[:,len(h):].reshape(n,len(mult),-1) for v in (a,p,q)]
    # Nonshared partials validate a root independently of the putative child.
    unshared=(g%mult[:,None])!=0
    scale=np.maximum(pa[:,:,:1],amp[:,:1,None]*.35)+1e-9
    pq=pq*unshared*clip(pa/(scale*.09))
    anchor=pp[:,:,:1]
    agreement=np.exp(-.5*((pp-anchor*g)/(3+.006*pp))**2)
    pq*=agreement
    count=pq[:,:,1:8].sum(axis=2)
    presence=pq[:,:,0]*clip((count+.45*tracked)/1.35)*clip(pa[:,:,0]/(.13*amp[:,:1]+1e-9))
    presence*=clip((roots-60)/5)*np.where(tracked,1,.9)
    # Fit f0 separately from each comb using low-order supported peaks.
    def fit(freq,quality,order):
        wt=quality/np.sqrt(order)
        estimate=(wt*freq/order).sum(axis=-1)/(wt.sum(axis=-1)+1e-10)
        return np.where(wt.sum(axis=-1)>.01,estimate,freq[...,0])
    pf=fit(pp,pq,g)
    evidence=support*clip(np.sqrt(amp/(.09*amp.max(axis=1,keepdims=True)+1e-9)))
    cf=fit(peak[:,:6],evidence[:,:6],h[:6])
    closeness=np.exp(-.5*((pf*mult-cf[:,None])/(5+.006*f[:,None]))**2)
    strength=presence*closeness
    best=(.6*strength+.4*smooth(strength)).argmax(axis=1)
    row=np.arange(n)
    def take(x):
        return x[row,best]
    harmonic=mult[best]
    parent=take(pf)
    likely=take(.58*strength+.42*smooth(strength))
    # A coherent offset from the parent over multiple partials is evidence
    # for separate tuning. Compare candidate motion to parent motion.
    partial=h[:6]
    delta=np.abs(peak[:,:6]-parent[:,None]*harmonic[:,None]*partial)
    coherent=evidence[:,:6]*np.exp(-.5*((peak[:,:6]-cf[:,None]*partial)/(2+.003*hz[:,:6]))**2)
    separate=clip((delta-1.8-.0015*hz[:,:6])/(4+.002*hz[:,:6]))
    tuning=(coherent*separate).sum(axis=1)/np.maximum(2,coherent.sum(axis=1))
    # Contrast the child's partials with neighboring nonshared partials.
    # A common level change cancels in the ratio. Demand sustained excess
    # or time variation across more than just the child's fundamental.
    j=harmonic[:,None]*np.arange(1,6)
    v=take(pa)
    def gather(idx):
        return np.take_along_axis(v,np.clip(idx-1,0,11),axis=1)
    side=.5*(gather(j-1)+gather(j+1))
    floor=.035*v[:,0:1]+1e-8
    contrast=20*np.log10((amp[:,:5]+floor)/(side+floor))
    usable=(j<12)*coherent[:,:5]
    excess=(clip((contrast-3)/10)*usable).sum(axis=1)/np.maximum(2,usable.sum(axis=1))
    balance=(contrast*usable).sum(axis=1)/np.maximum(2,usable.sum(axis=1))
    competing=likely>=.32
    # Aggregate motion over a vibrato cycle only where the same competing
    # multiple is supported. A pitch crossing may briefly erase separation.
    mask=(harmonic[:,None]==mult)*likely[:,None]**2
    def local(x,sigma):
        return take(smooth(x[:,None]*mask,sigma))/np.maximum(.001,take(smooth(mask,sigma)))
    change=np.sqrt(local((balance-local(balance,5))**2,3))
    dynamics=clip((change-1.5)/5)
    motion=np.sqrt(local(tuning**2,3))
    independent=clip(.35*tuning+1.5*motion+.68*local(excess,2)+.52*dynamics)
    independence=np.where(competing,independent,1.)
    parent=np.where(competing,parent,0.)
    harmonic=np.where(competing,harmonic,0)
    # A competing root can explain only shared energy. Allocate power
    # fractions jointly to all tracked families at a common partial.
    burden=clip((likely-.28)/.48)*(1-independence)
    retain=burden<.5
    claim=(1-.96*burden)*(.2+.8*evidence[:,:6].mean(axis=1))
    collision=np.zeros_like(hz)
    for ix in groups:
        if len(ix)<2: continue
        nearest=np.rint(peak[ix,None,:]/cf[ix][None,:,None]).astype(int)
        j=np.clip(nearest-1,0,len(h)-1)
        competitors=ix[None,:,None]
        diff=peak[ix,None,:]-peak[competitors,j]
        align=np.exp(-.5*(diff/(4+.002*hz[ix,None,:]))**2)
        align[np.eye(len(ix),dtype=bool)]=0
        rival=(align*claim[competitors]*evidence[competitors,j]/np.sqrt(1+j)).sum(axis=1)
        own=claim[ix,None]*evidence[ix]/np.sqrt(h)
        collision[ix]=rival/(own+rival+1e-9)
    clean=evidence*(1-.8*collision)
    extra=np.minimum(1,clean[:,1:9].sum(axis=1)/1.7)
    raw=(.5*clean[:,0]+.5*extra)*(.54+.46*extra)
    weight=(.45*raw+.55*smooth(raw))*(1-.94*burden)
    octave=likely
    # Broad regions smooth over sparse harmonics. Discount energy likely
    # shared with a competing track. Do not infer narrow resonance locations.
    centers=np.arange(500,4501,250)
    power=(amp*(.18+.82*support)*(1-.7*collision))**2
    def band(c):
        b=np.exp(-.5*((hz-c)/300)**2)*valid
        return (power*b).sum(axis=1)/(b.sum(axis=1)+1e-10)
    e=smooth(np.stack([band(c) for c in centers],axis=1))
    envelope=10*np.log10(.00001+e/(e.max(axis=1,keepdims=True)+1e-12))
    midi=69+12*np.log2(f/440)
    # Relative upper resonance centroid and upper-to-mid spectral tilt,
    # robustly centered among similar f0s to reduce pitch leakage.
    upper=e[:,6:]
    centroid=upper@centers[6:]/(upper.sum(axis=1)+1e-12)
    tilt=envelope[:,8:14].mean(axis=1)-envelope[:,1:6].mean(axis=1)
    z=np.zeros((n,2))
    feat=np.column_stack((centroid,tilt))
    for m in np.unique(np.rint(midi)):
        ids=np.rint(midi)==m
        pool=feat[abs(midi-m)<3]
        med=np.median(pool,axis=0)
        z[ids]=(feat[ids]-med)/np.maximum([100,3],1.483*np.median(abs(pool-med),axis=0))
    # Deliberately small acoustic adjustment. Brightness is vowel-dependent.
    shift=(np.clip(z,-2,2)@[.85,.45])*weight
    pitch=.65*midi+.35*smooth(midi)
    logits=-.5*((pitch[:,None]+shift[:,None]-[72,65,58,49])/[5,5,5,5.5])**2
    scores=softmax(logits,axis=1)
    return dict(retain=retain,parent=parent,harmonic=harmonic,independence=independence,tracked=take(tracked)&competing,tuning=tuning,excess=excess,dynamics=dynamics,scores=scores,weight=weight,envelope=envelope,centers_hz=centers,
                centroid_hz=centroid,tilt_db=tilt,collision=octave,shift=shift,k=k,hz=f)

if __name__=='__main__':
    with (w/'rerun.pkl').open('rb') as fp: paths=pickle.load(fp)[0][3]
    sr,x=read(w/'choir.wav')
    y=resample_poly(x.astype(float).mean(axis=1)/32768,12000,sr)
    result=analyze(paths,y)
    assert all(np.isfinite(v).all() for v in result.values())
    assert np.allclose(result['scores'].sum(axis=1),1)
    weight=result['weight']
    assert np.all((weight>=0)&(weight<=1))
    np.savez_compressed(w/'owned.npz',**result)
    print('weights',np.percentile(weight,[0,5,25,50,75,95,100]))
    print('SATB weighted shares',weight@result['scores']/weight.sum())
    print('adjustment',np.percentile(result['shift'],[5,50,95]))
    for mask in [result['collision']>.7,result['collision']<.1]:
        if mask.any():print('rows, median weight',mask.sum(),np.median(weight[mask]))
