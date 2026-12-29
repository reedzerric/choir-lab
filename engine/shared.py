from pathlib import Path
import numpy as np,pickle
from scipy.io.wavfile import read
from scipy.signal import resample_poly,find_peaks
from scipy.fft import rfft
w=Path(__file__).parent
def candidates(ts,y):
 obs=np.concatenate(ts);k=obs[:,0].astype(int)
 y=np.pad(y,1440);win=np.hanning(2880)
 parent=np.zeros(len(obs));multiple=np.zeros(len(obs),int)
 for ix in np.split(np.argsort(k),np.flatnonzero(np.diff(np.sort(k)))+1):
    start=k[ix[0]]*480
    mag=abs(rfft(y[start:start+2880]*win,12000))[:3001]
    pp=find_peaks(mag,height=.045*mag.max(),distance=6)[0]
    pp=pp[pp>=65]
    if not len(pp):continue
    for i in ix:
        h=obs[i,2]
        if not np.any(abs(pp-h)<max(9,.021*h)):continue
        best=0
        for n in [2,3,4]:
            low=h/n
            if low<65:continue
            b=pp[abs(pp-low)<max(12,low*.055)]
            if not len(b):continue
            grid=np.arange(.978*low,1.022*low,.5)
            j=np.arange(1,7)
            predicted=grid[:,None]*j
            hits=(abs(predicted[:,:,None]-pp)<np.maximum(9,.021*predicted)[:,:,None]).any(2)
            valid=hits[:,0]&hits[:,n-1]&((hits[:,j%n!=0]).sum(1)>=2)
            if not valid.any():continue
            fit=hits.sum(1)-abs(grid/low-1)*10
            fit[~valid]=-1
            m=fit.argmax()
            if fit[m]>best:
                best=fit[m];parent[i]=grid[m];multiple[i]=n
 return parent,multiple
if __name__=='__main__':
 sr,y=read(w/'choir.wav');y=resample_poly(y.mean(1)/32768,12000,sr)
 ts=pickle.load(open(w/'rerun.pkl','rb'))[0][3]
 p,h=candidates(ts,y)
 np.savez(w/'shared.npz',parent=p,harmonic=h)
 print(np.bincount(h))
