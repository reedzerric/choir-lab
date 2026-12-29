"""Polyphonic spectral observations with an audio-derived tuning curve."""
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d as gf
from pitch_model import HZ, GRID, PITCH, run
ROOT=Path(__file__).parent
DT=.04
def wav_spectra(path,rate=12000,nfft=8192):
    sr,y=wavfile.read(path)
    if y.ndim==1:y=y[:,None]
    y=resample_poly(y.astype(np.float32),rate,sr,axis=0)
    y/=max(.001,abs(y).max())
    hop=round(DT*rate)
    width=round(rate*.25)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,((width//2,width//2),(0,0))),width,axis=0)[::hop]
    win=np.hanning(width).astype('f')
    mag=np.empty((len(frames),nfft//2+1),'f')
    for j in range(0,len(frames),128):
        f=rfft(frames[j:j+128]*win,nfft)
        mag[j:j+128]=np.sqrt((abs(f)**2).mean(1))
    return mag,rate/nfft
def tune(mag,df):
    # Pitch class circular centroid from salient sub-kHz ridges.
    sp=mag[:,:round(1200/df)+1]
    hi=sp.max(1)
    centre=sp[:,1:-1]
    valid=(centre>sp[:,:-2])&(centre>=sp[:,2:])&(centre>hi[:,None]*.105)
    r,j=np.nonzero(valid);j+=1
    left,middle,right=np.log(sp[r[:,None],j[:,None]+np.arange(-1,2)]+1e-7).T
    f=(j+(.5*(left-right)/np.minimum(-1e-7,left+right-2*middle)).clip(-.5,.5))*df
    pitch=69+12*np.log2(f/440)
    weight=(sp[r,j]/(hi[r]+max(.001,.018*hi.max())))**1.6*(f>=70)
    def pool(v):
        return gf(np.bincount(r,weights=v*weight,minlength=len(sp)),1.9/DT)
    X,Y=pool(np.cos(pitch*2*np.pi)),pool(np.sin(pitch*2*np.pi))
    good=np.hypot(X,Y)>.12*np.median(pool(np.ones(len(r))))
    if not good.any():return np.zeros(len(mag))
    nominal=np.angle(complex(X.sum(),Y.sum()))/(2*np.pi)
    phase=np.arctan2(Y[good],X[good])/(2*np.pi)
    simple=(phase-nominal+.5)%1-.5+nominal
    unwrapped=np.unwrap(phase*2*np.pi)/(2*np.pi)
    unwrapped-=np.round(np.median(unwrapped-simple))
    track=np.where(abs(unwrapped-nominal)<.7,unwrapped,simple)
    return np.interp(np.arange(len(mag)),np.flatnonzero(good),track)
def features(mag,df,curve):
    rows=np.arange(len(mag))[:,None]
    l=HZ[None,:]*2**(curve[:,None]/12)/df
    a=np.floor(l).astype(int).clip(0,mag.shape[1]-2);b=(l-a).clip(0,1)
    vals=mag[rows,a]*(1-b)+mag[rows,a+1]*b
    vals[:,HZ>df*(mag.shape[1]-3)]=0
    # Reduce frame-to-frame beating within sections.
    vals=np.sqrt(gf(vals**2,.92,axis=0))
    level=vals.max(1)
    floor=np.percentile(level,85)*.018+1e-6
    vals=vals/np.maximum(floor,level[:,None])
    v=np.maximum(-1,1+np.log(vals+1e-5)*.37)
    return v.astype('f'),level/floor
def extract(path):
    mag,df=wav_spectra(path)
    curve=tune(mag,df)
    features1,level=features(mag,df,curve)
    post=run(features1)
    post*=np.minimum(1,level[:,None])
    return post,level,curve,features1
if __name__=='__main__':
    prob,level,shift,spec=extract(ROOT/'choir.wav')
    print('tuning cents',np.percentile(shift,[1,25,50,75,99])*100)
    print('average active pitches', [round((prob>t).sum()/len(prob),2) for t in [.1,.2,.35,.5,.65,.8]])
    print('weighted pitch-class salience',np.round(np.bincount(PITCH%12,prob.sum(0)*DT)))
    np.savez_compressed(ROOT/'post.npz',prob=prob,level=level,shift=shift,spec=spec)
