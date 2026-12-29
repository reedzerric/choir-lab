"""Acoustic evidence summarized between inferred pulse instants.
Frame and pulse scores are acoustic features, not probability estimates.
"""
import numpy as np,json
from pathlib import Path
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
from scipy.fft import rfft
from scipy.signal import resample_poly
from resolve import read,write,W,clip,DT,smooth
from pitch_model import PITCH

def spectrogram(length=.36, rate=8000, nfft=8192):
    sr,a=wavfile.read(W/'choir.wav',mmap=True)
    x=resample_poly(a.astype('f'),rate,sr,axis=0)
    x/=max(np.max(np.abs(x)),1)
    n=round(length*rate/2)*2
    frame=round(rate*DT)
    block=np.lib.stride_tricks.sliding_window_view(np.pad(x,((n//2,n//2),(0,0))),n,axis=0)[::frame]
    win=np.hanning(n).astype('f')
    for i in range(0,len(block),64):
        fr=block[i:i+64]
        a,b=np.moveaxis(rfft(fr*win,nfft,workers=2),1,0)
        p=np.abs(a)**2+np.abs(b)**2
        yield i,p,a,b,rate/nfft

def harmonic_analysis(shift):
    N=len(shift);M=len(PITCH)
    U=9
    pitch=440*2**((PITCH[None,:]+shift[:,None]-69)/12)
    harm=np.arange(1,U+1)
    Hz=pitch[:,:,None]*harm
    shape=(N,M,U)
    power=np.zeros(shape,'f')
    deviation=np.zeros_like(power);diff=np.zeros_like(power)
    mono=np.zeros_like(power)
    floor=np.zeros(N);loud=np.zeros(N)
    for ii,P,L,R,df in spectrogram():
        sl=slice(ii,ii+len(P))
        floor[sl]=np.median(P[:,round(39/df):round(60/df)],axis=1)
        loud[sl]=P[:,round(65/df):round(1350/df)].max(1)
        peak=(P>np.roll(P,-1,axis=1))&(P>np.roll(P,1,axis=1))
        peak[:,[0,1,-2,-1]]=False
        for h in range(U):
            goal=Hz[sl,:,h]
            offset=.48 if h==0 else .51
            # Subsample broadly at high frequencies, examine every candidate maximum at low fundamentals.
            steps=np.linspace(-offset,offset,19)
            approx=goal[:,:,None]*2**(steps/12)/df
            near=mx(P*peak,3,axis=1)
            t=np.arange(len(P))[:,None,None]
            j=np.rint(approx).astype(int).clip(2,P.shape[1]-2)
            best=np.argmax(near[t,j]*np.exp(-.5*(steps/.31)**2),axis=-1)
            k=np.take_along_axis(j,best[:,:,None],axis=-1)[:,:,0,None]+np.arange(-1,2)
            maximum=np.argmax(P[t,k]*peak[t,k],axis=-1)
            kk=np.take_along_axis(k,maximum[:,:,None],axis=-1)[:,:,0]
            t=t[:,:,0]
            cents=12*np.log2(kk*df/goal)
            scalar=peak[t,kk]*(abs(cents)<.72)*(goal<3800)*np.exp(-.5*(cents/.42)**2)
            power[sl,:,h]=P[t,kk]*scalar
            deviation[sl,:,h]=cents
            diff[sl,:,h]=(abs(R[t,kk])**2-abs(L[t,kk])**2)*scalar
            mono[sl,:,h]=(abs(R[t,kk]+L[t,kk])**2*.5)*scalar
    return power,diff,deviation,mono,loud,floor

def measure():
    with np.load(W/'evidence.npz') as f:pack={k:f[k] for k in f.files}
    shift=pack['shift']
    power,diff,dev,mono,loud,floor=harmonic_analysis(shift)
    # Estimate direct sound by subtracting the local decay expected from earlier frames.
    smooth_power=smooth(power,.08)
    scale=np.percentile(loud,85)+1e-10
    ref=np.maximum(smooth(loud,.24),.012*scale)
    past=np.zeros_like(smooth_power)
    for i in range(1,len(power)):
        past[i]=np.maximum(smooth_power[i-1],past[i-1]*.768)
    direct=np.maximum(smooth_power*.24,smooth_power-.67*past)
    amp=np.sqrt(smooth_power/ref[:,None,None]+1e-10)
    snr=np.sqrt(smooth_power/np.maximum(smooth(floor,.2),scale*.000001)[:,None,None])
    balance=smooth(diff,.13)/(smooth(power,.13)+scale*1.e-7)
    mono=smooth(mono,.13)/(smooth(power,.13)+scale*1.e-7)
    tune=smooth(dev*power,.12)/(smooth(power,.12)+scale*1.e-7)
    B=np.sqrt(np.maximum(smooth_power,1.e-6*scale))
    def delta(x,n):return np.roll(x,-n,axis=0)-np.roll(x,n,axis=0)
    att=delta(20*np.log10(B),3)
    attack=clip((.56*att[:,:,0]+.44*np.quantile(att[:,:,:5],.70,axis=2)-1.8)/10)
    attack[:4]=attack[-4:]=0
    contrast=clip((snr-1.7)/6)*clip((20*np.log10(amp)+38)/15)
    # Estimate per-pitch spectral range from the recording itself. Loosen
    # the ordinary power test for deep fundamentals when the floor is low.
    F=amp[:,:,0]
    lo=np.minimum(.055,np.maximum(.008,np.quantile(F,.82,axis=0)*.26))
    fund=clip(.5+.30*np.log2((F+.0001)/lo))
    fund*=clip((snr[:,:,0]-1.2)/3.1)
    support=contrast[:,:,2]*.6+contrast[:,:,4]*.26+contrast[:,:,6]*.14
    measured=clip(.67*fund+.19*support+.14*contrast[:,:,1])
    e=pack['evidence'];raw=smooth(pack['raw'],.1)
    score=.43*e+.25*raw+.32*measured
    for i in (12,19,24):
        shared=clip((e[:,:-i]-.48)/.24)
        score[:,i:]-=.11*shared*clip((.44-raw[:,i:])/.31)
    score-=.58*clip(mx(score,3,axis=1)-score)
    score+=.05*(pack['scale']-.65)
    score=clip(score)*clip(pack['level'][:,None])
    np.savez_compressed(W/'clarity.npz',F=F,fundamental=fund,partial=support,score=score,
                        direct=np.sqrt(direct[:,:,0]/ref[:,None]),power=B,attack=attack,
                        tune=tune[:,:,0],pan=balance[:,:,0],mid=mono[:,:,0],snr=snr[:,:,0])
    print('Weighted activity, pitch and spatial features',score.shape)
if __name__=='__main__':measure()
