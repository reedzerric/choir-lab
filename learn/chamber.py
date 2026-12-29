"""Independent pitched-source classifier for stereo and mono ensemble audio.

Features include temporal drift of overtones, proximity to concert tuning,
phase coherence, interchannel width, harmonic contrast and subharmonics.
Diagnostic oscillator mixtures are the sole source of training labels.
"""
import numpy as np
from scipy import signal,fft
from scipy.ndimage import maximum_filter1d,uniform_filter1d,gaussian_filter1d
from scipy.io import wavfile
from pathlib import Path
FS=10000
DT=.04
HOP=400
KEYS=np.arange(32,85)
RATIOS=np.array([1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,.5,1.5,2.5,1/3,2/3,4/3],dtype='f')
CHANNELS=['choir','lead','voice','instrument','attack','multiple']
def features(x,pitch=KEYS,ref=None):
    """Return compact [time, pitch, feature] int8 array for 10 kHz stereo samples."""
    x=np.asarray(x,dtype='f')
    if x.ndim==1:x=x[:,None]
    if x.shape[1]==1:x=np.repeat(x,2,1)
    L=len(x);N=(L+HOP-1)//HOP;nfft=4096;df=FS/nfft
    def stft(count):
        win=(np.hanning(count)*2/count).astype('f')
        frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,((count//2,count//2),(0,0))),count,axis=0)[::HOP][:N]
        return fft.rfft(frames*win,nfft,axis=-1)
    z=stft(1936)
    mid=(z[:,0]+z[:,1])*.5
    side=(z[:,0]-z[:,1])*.5
    power=abs(mid)**2+abs(side)**2
    short=stft(872)
    fast=(abs(short[:,0])**2+abs(short[:,1])**2)*.5
    level=np.max(power[:,28:712],axis=1)
    if ref is None:ref=np.percentile(level,87)
    scale=max(ref,1.e-14)
    floor=scale*1.e-8
    def logp(u):return np.clip(.21715*np.log((u+floor)/scale)+1.0,-2.1,1.65)
    # Choose a local spectral peak and sample either shoulder. Frequency
    # error is measured BEFORE any rounding to a semitone.
    hz=440*2.**((pitch[:,None]-69)/12)*RATIOS[None]
    mask=((hz<.472*FS)&(hz>44))[None]
    rate=(hz/df).astype('f')
    t=np.arange(N)[:,None,None]
    ii=np.rint(rate[:,:,None]*np.exp2(np.linspace(-.41,.41,5)[None,None,:]/12)).astype(int).clip(2,nfft//2-2)
    v=np.take(power,ii,axis=1)
    best=ii[np.arange(len(pitch))[:,None],np.arange(len(RATIOS)),np.argmax(v,3)]
    main=np.rint(rate).astype(int).clip(1,nfft//2-1)
    m=power[t,best]
    link=fast[t,main]
    low=power[t,best-1];hi=power[t,best+1]
    peak=(np.clip(.5*(low-hi)/np.minimum(low+hi-2*m,-floor),-.5,.5)+best-rate)*df
    neighborhood=np.take(power,np.rint(rate[:,:,None]*np.exp2(np.array([-.86,.86])[None,None,:]/12)).astype(int).clip(1,nfft//2-1),axis=1)
    edge=neighborhood.max(3)
    center=mid[t,best];dx=side[t,best]
    width=abs(dx)**2/(m+floor)
    balance=(center*dx.conj()).real*2/(m+floor)
    # Look at the same Fourier bin in both neighbors of each peak.
    l=mid[(t-1).clip(0),best]
    r=mid[(t+1).clip(0,N-1),best]
    product=r*l.conj()
    phase=product*np.exp(-4j*np.pi*DT*hz).astype('complex64')[None]/(.5*(abs(r)**2+abs(l)**2)+floor)
    # Frequency stability across about two-tenths of a second.
    rel=(uniform_filter1d(abs(mid)**2,5,axis=0)+floor)
    local=mid*np.exp((-2j*np.pi*(DT*df))*np.arange(nfft//2+1)[None,:]*np.arange(N)[:,None]).astype('complex64')
    # Relative peak concentration distinguishes noisy edges from narrow, voiced tones.
    loc=uniform_filter1d(power,17,axis=1)
    snr=.24*np.log((m+floor)/(loc[t,best]+floor))
    at=abs(uniform_filter1d(local,5,axis=0))**2/rel
    pn=at[t,best]
    alt=logp(power[t,main])-logp(m)
    pack=np.stack((logp(m),logp(link),np.clip(logp(m)-logp(edge),-1.,1.),np.clip(alt,-1,0),
        np.clip(peak/(.90+.009*hz),-1.8,1.8),np.clip(abs(peak)/(.23+.003*hz),0,2)-1,
        np.clip(.23*np.log(width+.00004)+.82,-1.6,1),balance*1.75,
        phase.real,abs(phase),pn,snr),axis=-1)
    pack*=mask[...,None]
    pack=pack.reshape(N,len(pitch),-1)
    # Relative energy at the candidate and overall band activity.
    l0=logp(np.max(power[:,26:780],1))
    band=logp(np.max(power[:,280:1320],1))
    st=logp(np.max(fast[:,30:320],1))
    loss=logp(np.max(abs(side[:,50:710])**2,1))-l0
    note=(pitch[None,:]-58)/16
    extra=np.stack(np.broadcast_arrays(l0[:,None],band[:,None],st[:,None],loss[:,None],note),2)
    f=np.concatenate((pack,extra),2)
    return np.clip(np.rint(f*54),-126,126).astype(np.int8)
def logistic(x):return 1/(1+np.exp(-np.clip(x,-20.,20.)))
def apply(data,weights):
    """NumPy equivalent of the training network. No torch dependency here."""
    def linear(y,i):return y@weights[i+'_w']+weights[i+'_b']
    def act(u):return u*logistic(u)
    z=np.ascontiguousarray(data,dtype='f')
    y=act(linear((z-weights['mean'])*weights['inv'],'input'))
    for i,d in enumerate(weights['dilation']):
        key='c'+str(i)
        w=weights[key+'_w']
        h=np.pad(y,((d,d),(0,0),(0,0)),mode='edge')
        z=weights[key+'_b']+h[:-2*d]@w[0]+h[d:-d]@w[1]+h[2*d:]@w[2]
        y=act(z)+.66*y
    return logistic(linear(y,'output'))
def score_audio(x,sr,path=None):
    y=signal.resample_poly(x.astype('f'),FS,sr,axis=0)
    y/=float(np.max(abs(y))+1.e-9)
    n=(len(y)+HOP-1)//HOP
    weights=dict(np.load(path or Path(__file__).with_suffix('.npz')))
    out=np.zeros((n,len(KEYS),len(CHANNELS)),dtype='f')
    for a in range(0,n,144):
        l=max(a-30,0);r=min(n,a+174)
        z=features(y[l*HOP:r*HOP]);pred=apply(z,weights)
        j=min(a+144,n)
        out[a:j]=pred[a-l:j-l]
    return {key:s for key,s in zip(CHANNELS,out.transpose(2,0,1))}
def analyze(folder,path=None):
    sr,x=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    return score_audio(x,sr,path)
