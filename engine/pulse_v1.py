from pathlib import Path
import numpy as np, json
from scipy import signal,fft,ndimage
from scipy.io import wavfile
root=Path(__file__).parent
j=json.loads((root/'joint.json').read_text())
blind=json.loads((root/'blind.json').read_text())
fs,x=wavfile.read(root/'choir.wav')
a=signal.resample_poly(x.astype(np.float32).mean(axis=1),1,6)
fs//=6
hop=fs//50
def spec(n,nfft):
 w=signal.windows.hann(n).astype('f')
 z=np.lib.stride_tricks.sliding_window_view(np.pad(a,n//2),n)[::hop]
 return abs(fft.rfft(w*z,n=nfft))[:,:nfft//2]/n
def smooth(x,s):
 return ndimage.gaussian_filter1d(x,s,axis=0)
f=spec(480,512)
l=np.log1p(f)
flux=smooth(np.maximum(l[3:]-ndimage.maximum_filter1d(l[:-3],3,axis=1),0).mean(1),1.5)
flux=np.pad(flux,(1,2))
flux=flux/(smooth(flux,55)+.00001)
def periodicity(v):
 c=signal.correlate(v-1,v-1)[len(v)-1:]
 c/=c[0]
 print(sorted([(round(float(c[t]),3),t/50) for t in signal.find_peaks(c)[0] if 13<t<160],reverse=True)[:5])
periodicity(flux)
for z in np.array_split(flux,5):periodicity(z)
print(np.percentile(flux,[10,50,70,80,90,95,99]))
g=spec(1280,4096)
hz=np.arange(g.shape[1])*fs/4096
print(np.percentile(g,[50,80,90,99]))
from functools import lru_cache
def shift(x,i): return np.roll(x,-i,axis=0)
@lru_cache(None)
def features(m):
 base=440*2**((m-69)/12)
 harmonics=[base*k for k in range(1,6) if base*k<3800]
 v=np.stack([g[:,abs(hz-h)<max(5,h*.031)].max(1) for h in harmonics],axis=1)
 v=smooth(20*np.log10(v+2),1.8)
 trough=shift(v,-3)
 pre=(shift(v,-10)+shift(v,-14))/2
 post=(shift(v,4)+shift(v,8))/2
 recovery=np.minimum(pre,post)-trough
 def robust(z):return .55*np.median(z,axis=1)+.25*z[:,0]+.2*np.mean(z.clip(-12,12),axis=1)
 dip=robust(recovery)
 rise=robust(post-trough)
 evidence=np.zeros(len(v))
 for b in blind:
  if b['midi']==m and b['keep']:
   t=round(b['start']*50)
   if t<len(v):evidence[t]=1
 evidence=ndimage.maximum_filter1d(evidence,11)
 attack=rise+4*(flux-1)+1.5*evidence
 score=dip+4*(flux-1)+1.5*evidence+.2*rise.clip(-6,10)
 return score,attack,dip
scores=[]
for x in j:
 sc,at,dip=features(x['midi'])
 lo,hi=round(x['start']*50)+18,round(x['end']*50)-18
 for t in signal.find_peaks(sc,distance=20)[0]:
  if lo<=t<=hi:scores.append(sc[t])
if scores:print('peak counts',len(scores),np.percentile(scores,[25,50,65,75,85,95,99]))
out=[]
moved=0
for part in 'SATB':
 notes=[dict(n,source=i) for i,n in enumerate(j) if n['part']==part]
 for i,n in enumerate(notes):
  prev=notes[i-1] if i else None
  contiguous=prev and prev['end']==n['start']
  repeated=contiguous and prev['midi']==n['midi']
  sc,at,dip=features(n['midi'])
  t=round(n['start']*50)
  lo=max(t-6,round(prev['start']*50)+10 if contiguous else round(prev['end']*50) if prev else 0)
  hi=min(len(at)-1,t+6,round(n['end']*50)-10)
  if hi<=lo:continue
  criterion=sc if repeated else at
  times=np.arange(lo,hi+1)
  best=int(times[np.argmax(criterion[times]-.27*abs(times-t))])
  if criterion[best]>(2.5 if repeated else 4) and criterion[best]>criterion[t]+.6:
   n['start']=best/50
   moved+=1
   if contiguous:prev['end']=best/50
 for n in notes:
  sc,at,dip=features(n['midi'])
  lo,hi=round(n['start']*50)+18,round(n['end']*50)-18
  peaks=signal.find_peaks(sc,distance=21,height=3.1)[0]
  breaks=[int(t)/50 for t in peaks if lo<=t<=hi and dip[t]>1.45 and at[t]>3 and (flux[t]>1.04 or dip[t]>3.2)]
  cuts=[n['start'],*breaks,n['end']]
  out.extend(dict(n,start=a,end=b) for a,b in zip(cuts,cuts[1:]))
 voice=[n for n in out if n['part']==part]
 assert all(a['end']<=b['start'] for a,b in zip(voice,voice[1:]))
 print(part,len(notes),len(voice))
out.sort(key=lambda n:n['start'])
assert all(0<=n['start']<n['end'] and j[n['source']]['midi']==n['midi'] for n in out)
assert set(n['source'] for n in out)==set(range(len(j)))
print('output',len(out),'moved',moved)
(root/'pulse_v1.json').write_text(json.dumps(out,indent=2))
