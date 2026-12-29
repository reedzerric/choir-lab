"""Estimate articulation and stereo position of sung consonants."""
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d as gf, percentile_filter
from resolve import W,write,read,spans
DT=.01
def raw(path):
    sr,y=wavfile.read(path,mmap=True)
    if y.ndim==1:y=np.repeat(y[:,None],2,axis=1)
    stride=round(DT*sr)
    width=4*stride
    win=np.hanning(width).astype('f')/32768
    freq=np.fft.rfftfreq(width,1/sr)
    bands=np.array([55,130,200,310,420,575,750,920,1200,1520,1850,2250,2700,3300,3950,4550,5200,5850,6600,7500,8400,9350,10400,11800,13500,15600,18000])
    groups=np.searchsorted(freq,bands)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,((width//2,width//2),(0,0))),width,axis=0)[::stride]
    mag=np.empty((len(frames),2,len(bands)-1),'f')
    phase=np.empty((len(frames),len(bands)-1),'f')
    noise=np.empty((len(frames),2,5),'f')
    for i in range(0,len(frames),100):
        f=rfft(frames[i:i+100]*win,axis=2,workers=2)
        p=abs(f)**2+1e-10
        ch=(f[:,0]*f[:,1].conj()).real
        b=np.add.reduceat(p,groups,axis=2)[:,:,:-1]
        mag[i:i+len(f)]=b
        phase[i:i+len(f)]=np.add.reduceat(ch,groups,axis=1)[:,:-1]/np.maximum(np.sqrt(b[:,0]*b[:,1]),1.e-8)
        for j,(a,c) in enumerate([(8,12),(12,15),(15,18),(18,21),(21,24)]):
            noise[i:i+len(f),:,j]=np.exp(np.mean(np.log(p[:,:,groups[a]:groups[c]]),axis=2))
    return mag,phase,noise
def analyze(mag,phase,noise):
    db=lambda v:10*np.log10(np.maximum(1.e-12,v))
    spec=db(gf(mag,2,axis=0))
    sal=db(gf(noise,1.8,axis=0))
    high=db(gf(noise[:,:,2:].mean(2),2.,axis=0))
    low=db(gf(mag[:,:,:8].sum(2),3,axis=0))
    activity=np.clip((low.mean(1)-np.percentile(low,75)+41)/24,0.,1.)
    snr=high-gf(low,30,axis=0)
    # Relative sibilance and absolute noise rise both matter for a consonant.
    shape=high-percentile_filter(high,21,size=(71,1))
    contrast=snr-percentile_filter(snr,26,size=(201,1))
    hiss=gf((shape+.56*contrast)*activity[:,None],1.65,axis=0)
    pan=high[:,0]-high[:,1]
    vel=np.roll(spec,-8,0)-np.roll(spec,8,0)
    colors=np.std(vel[:,:,:16],axis=2)
    attack=(np.roll(low,-7,axis=0)-low)
    return dict(colors=colors,hiss=hiss,pan=pan,level=low,attack=attack,spec=spec,noise=sal,phase=phase)
def scan(items,x):
    for note in items:
        a,b,m,p=note['start'],note['end'],note['midi'],note['part']
        i=int(round(a/DT))
        frames=np.arange(max(0,i-21),min(len(x['hiss']),i+7))
        if len(frames)==0:continue
        q=x['hiss'][frames]
        j=frames[np.argmax(np.mean(q,axis=1))]
        print('%3s%2d %6.2f %4.2f %2d/%2d %4.1f %2d'%(p,m,a,b-a,*np.round(x['hiss'][j]),x['pan'][j],j-i))
if __name__=='__main__':
    v=analyze(*raw(W/'choir.wav'))
    np.savez_compressed(W/'articulation.npz',**v)
    print('Frame shapes',{k:list(x.shape) for k,x in v.items()})
