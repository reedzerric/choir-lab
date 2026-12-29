"""Local audio-only diagnostics for suspected 2nd to 4th harmonics.

Use analyze(paths, mono12k). Rows are path-major. Independent and its four
component scores are heuristic, not probabilities. Rows with no supported
parent pass through at 1, with component scores 0 (not tested). Ambiguous
flags weak/short coverage, borderline scores and strong disagreements.
Synchronous exact octaves may be indistinguishable from a single singer.
A changing vowel, reverb or unrelated coincident partial can mimic separation.
"""
from pathlib import Path
import pickle
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
from scipy.fft import rfft
from shared import candidates
w=Path(__file__).parent
def clip(x): return np.clip(x,0,1)
def mean(x,weight):
    return (x*weight).sum(axis=1)/(weight.sum(axis=1)+1e-10)
def scatter(x,wt):
    return np.sqrt(mean((x-mean(x,wt)[:,None])**2,wt))

def spectra(y):
    # Center the window before FFT. The resulting coefficient phase refers
    # to sample t, even when the selected analysis bin changes across frames.
    win=np.hanning(1153).astype('f')
    pad=np.pad(np.asarray(y,dtype='f'),576)
    frames=np.lib.stride_tricks.sliding_window_view(pad,1153)[::240]
    s=np.empty((len(frames),1639),np.complex64)
    for i in range(0,len(s),256):
        u=frames[i:i+256]*win
        x=np.zeros((len(u),4096),dtype='f')
        x[:,:577]=u[:,576:]
        x[:,-576:]=u[:,:576]
        s[i:i+256]=rfft(x)[:,:1639]
    return s

def measure(spec,k,f,p,m):
    # 720 ms neighborhoods. Use the path's local pitch, allowing only
    # small excursions so adjacent notes do not enter as free observations.
    t=np.arange(-18,19)
    it=2*k[:,None]+t
    order=np.arange(1,13)
    shared=order%m[:,None]==0
    target=np.where(shared,f[:,None]/m[:,None],p[:,None])*order
    bins=np.rint(target*4096/12000).astype(int)
    z=spec[np.clip(it,0,len(spec)-1)[:,:,None],np.minimum(bins,1638)[:,None,:]]
    mag=np.abs(z)
    unit=z/(mag+1e-13)
    root=mag[:,:,0]
    idx=np.arange(len(k))
    top=mag[idx,:,m-1]
    # Require audible root and child locally. Cap weights to prevent a
    # single loud attack dominating a sequence.
    def gate(x):
        return clip(x/(.55*np.max(x,axis=1,keepdims=True)+1e-9))
    pair=gate(root)*gate(top)*(it>=0)*(it<len(spec))
    pair*=np.exp(-.5*(t/12)**2)
    wt=pair[:,:,None]*clip(mag/(.12*np.maximum(root,top)[:,:,None]+1e-8))
    wt*=((target<4650)&(order<=3*m[:,None]))[:,None,:]
    coverage=wt.sum(axis=1)
    reliability=clip(coverage/8)/np.sqrt(order)
    high=reliability*shared
    low=reliability*(~shared)*(order>1)
    def group(x,a): return (x*a).sum(axis=1)/np.maximum(.28,a.sum(axis=1))

    # Relative complex phase removes any common motion of a harmonic
    # family. Circular concentration ignores constant initial offsets.
    rel=unit*np.conj(unit[:,:,:1])**order
    spread=1-np.abs(mean(rel,wt))
    def relative(v):
        # Unshared upper partials provide a local control for errors in
        # root phase, irregular phonation and broad common spectral motion.
        return group(v,high)-.48*group(v,low)
    phase=clip((relative(spread)-.055)/.47)

    # Estimate differential instantaneous pitch from successive phase
    # increments, then project onto a bank of 3-9 Hz sinusoids. Wrapping
    # and leakage are most severe for high partials, so favor the first.
    d=np.angle(rel[:,1:]*np.conj(rel[:,:-1]))*50/(2*np.pi)
    cents=d*1731/target[:,None,:]
    dw=np.sqrt(wt[:,1:]*wt[:,:-1])
    residual=(cents-mean(cents,dw)[:,None,:])*dw
    basis=np.exp(-2j*np.pi*t[1:,None]*np.arange(3,9.1,.5)/50)
    amp=2*abs(residual.transpose(0,2,1)@basis).max(axis=2)/np.maximum(5,dw.sum(axis=1))
    vibrato=clip((relative(np.minimum(amp,60))-5)/20)

    # Compare changes in child level to the lower fundamental and
    # nonshared partials. Constant differences in gain cancel out.
    db=20*np.log10(mag+1e-9)
    delta=db-db[:,:,:1]
    variation=scatter(delta,wt)
    amplitude=clip((relative(variation)-1.1)/3.8)

    # Envelope evolution is shape variation after framewise normalization
    # within each comb. A uniform gain change contributes zero.
    def shape(a):
        level=(db*a[:,None,:]).sum(axis=2)/(a.sum(axis=1,keepdims=True)+1e-9)
        deviation=scatter(db-level[:,:,None],wt)
        return group(deviation,a)*clip((a.sum(axis=1)-a.max(axis=1))/.28)
    envelope=clip((shape(high)-.45*shape(low+reliability*(order==1))-.85)/3.0)
    quality=clip(pair.sum(axis=1)/12)*clip(low.sum(axis=1)/.42)
    return phase,vibrato,amplitude,envelope,quality

def analyze(paths,y):
    obs=np.concatenate(paths).astype(float)
    parent,harmonic=candidates(paths,y)
    tested=np.flatnonzero(harmonic)
    spec=spectra(y)
    features=np.zeros((5,len(obs)))
    for i in range(0,len(tested),192):
        ix=tested[i:i+192]
        features[:,ix]=measure(spec,obs[ix,0].astype(int),obs[ix,2],parent[ix],harmonic[ix])
    phase,vibrato,amplitude,envelope,quality=features
    # Pitch and level evidence are partially correlated within each pair.
    # Phase drift alone can reflect detuning. Independent vibrato plus
    # drift can pass even when level and timbre remain stationary.
    raw=.40*phase+.24*vibrato+.20*amplitude+.16*envelope
    independent=np.where(harmonic==0,1,.5+(raw-.5)*quality)
    ambiguous=(harmonic>0)&((quality<.6)|(abs(independent-.5)<.15)|
                            (abs(.5*(phase+vibrato-amplitude-envelope))>.65))
    return dict(independent=independent,phase=phase,vibrato=vibrato,
                amplitude=amplitude,envelope=envelope,parent=parent,
                harmonic=harmonic,retain=independent>=.5,ambiguous=ambiguous,
                quality=quality,k=obs[:,0].astype(int),hz=obs[:,2])

if __name__=='__main__':
    with (w/'rerun.pkl').open('rb') as stream: paths=pickle.load(stream)[0][3]
    sr,y=read(w/'choir.wav')
    y=resample_poly(y.mean(axis=1)/32768,12000,sr)
    d=analyze(paths,y)
    for key,x in d.items():
        assert np.isfinite(x).all() and x.shape==(sum(map(len,paths)),)
        if key not in ('k','hz','parent','harmonic'):
            assert np.all((x>=0)&(x<=1))
    np.savez_compressed(w/'temporal.npz',**d)
    mask=d['harmonic']>0
    print('tested retained ambiguous',mask.sum(),d['retain'][mask].sum(),d['ambiguous'].sum())
    for key in ('independent','phase','vibrato','amplitude','envelope','quality'):
        if mask.any():print(key,np.percentile(d[key][mask],[10,50,90]))
