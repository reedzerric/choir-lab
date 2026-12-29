"""Time-frequency ridge extraction. Candidate recording only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from scipy import signal,fft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
R=12000
def load(folder):
    sr,x=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    y=signal.resample_poly(x.astype('f'),R,sr,axis=0)
    y/=np.max(abs(y))+1.e-6
    if y.ndim==1:y=y[:,None]
    if y.shape[1]==1:y=np.repeat(y,2,1)
    return y

def peaks(y,nwin=1656,hop=168,nfft=4096):
    # Retain local spectral peaks and spatial information not the full spectrum
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,((nwin//2,nwin//2),(0,0))),nwin,0)[::hop]
    win=np.hanning(nwin).astype('f')*(2/nwin)
    fields=[]
    step=nfft*1.75/nwin
    ii=int(np.round(step))
    for a in range(0,len(frames),96):
        b=frames[a:a+96]
        spec=fft.rfft(win*b,nfft,axis=2)
        m=.5*(spec[:,0]+spec[:,1])
        d=.5*(spec[:,0]-spec[:,1])
        v=abs(m)**2+abs(d)**2
        p=(v[:,1:-1]>v[:,:-2])&(v[:,1:-1]>v[:,2:])&(v[:,1:-1]>(v.max(1,keepdims=True)+1e-8)*1e-5)
        k,j=np.where(p)
        j+=1
        q=(j>=22)&(j<.453*nfft)
        k,j=k[q],j[q]
        scl=v[k,j]
        side=abs(d[k,j])**2/scl
        cross=2*d[k,j]*m[k,j].conj()/scl
        place=abs(spec[k,0,j])/(abs(spec[k,0,j])+abs(spec[k,1,j]))
        up=np.log(v[k,j+1]+1.e-12)
        low=np.log(v[k,j-1]+1.e-12)
        h=np.log(scl+1.e-12)
        sharp=(2*h-low-up)*(nfft/nwin)**2
        rate=(j+.5*(up-low)/np.maximum(1.e-5,2*h-low-up))*R/nfft
        spread=.5*(v[k,j-ii]+v[k,j+ii])/scl
        k1=k.clip(1,len(b)-2)
        left=spec[k1-1,:,j];right=spec[k1+1,:,j]
        corr=np.sum(left.conj()*right,1)*np.exp(-4j*np.pi*rate*hop/R)
        total=(abs(left)**2+abs(right)**2).sum(1)
        fixed=2*corr.real/np.maximum(1.e-11,total)
        power=10*np.log10(scl+1.e-14)
        fields.append(np.stack(((a+k)*hop/R,rate,power,side,cross.real,cross.imag,sharp,spread,fixed),1).astype('f'))
    return np.concatenate(fields)

def freq_summary(data):
    sec,f,p,w,r,i,k,s,t=data.T
    # how many peaks are extremely close to a consistent pan axis?
    print('count',len(f),'DB',np.percentile(p,[10,40,70,85,95,99,99.9]))
    print('sharpness',np.percentile(k,[10,40,70,85,95,99,99.9]))
    print('fixed',np.percentile(t,[10,40,70,85,95,99,99.9]))
    for ix in ((p>-56)&(f>140),(p>-46)&(f>120)&(f<850),(p>-55)&(f>720),(p>-54)&(f>120)&(f<1900)&(s<.32)&(t>.95)):
        mag=np.sqrt(w)
        for a in [mag,r,i]:
            h,b=np.histogram(a[ix],bins=200,range=(-1.,1.))
            z=(b[1:]+b[:-1])/2
            print('modes',' '.join('%.3f:%d'%(z[j],h[j]) for j in np.argsort(-h)[:9]))
        print('fractions',len(r[ix]),np.round(np.percentile(w[ix],[5,10,25,50,75,90,95]),4),np.round(np.mean(np.abs(i[ix])<.1),4))
if __name__=='__main__':
    import sys
    if len(sys.argv)>2:np.save(sys.argv[1],peaks(load(sys.argv[2])))
    freq_summary(np.load(sys.argv[1]))
