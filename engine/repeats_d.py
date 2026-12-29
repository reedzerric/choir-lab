import numpy as np, json
from pathlib import Path
from scipy.io.wavfile import read
from scipy.ndimage import gaussian_filter1d as smooth,maximum_filter1d
from scipy.signal import find_peaks
from scipy.fft import rfft
d=Path(__file__).parent
notes=json.loads((d/'combine_v3.json').read_text())
fs,y=read(d/'choir.wav')
hop=fs//50
x=np.pad(y.mean(1,dtype='f')/32768,hop*2)
frames=np.lib.stride_tricks.sliding_window_view(x,hop*4)[::hop]
w=np.hanning(hop*4).astype('f')
sp=np.concatenate([abs(rfft(z*w,axis=1)[:,:900])**2 for z in np.array_split(frames,50)])
def db(x):return 10*np.log10(x+1e-9)
hiss=db(smooth(sp[:,400:].sum(1),1.4))
hiss=maximum_filter1d(hiss-smooth(hiss,9),size=10,origin=3)
cache={}
def features(m):
 if m in cache:return cache[m]
 f=440*2**((m-69)/12)/12.5
 p=[]
 for j in range(1,min(13,int(330/f)+1)):
  c=f*j
  b=max(1.1,c*.028)
  p.append(sp[:,round(c-b):round(c+b)+1].sum(1))
 v=db(smooth(np.array(p).T,1.65,axis=0))
 pre=np.roll(v,9,axis=0)
 post=np.roll(v,-8,axis=0)
 rise=np.mean(np.clip(post-v,-7,15),1)
 fall=np.mean(np.clip(pre-v,-7,15),1)
 shape=(np.abs(post-pre)).mean(1)
 score=.7*rise+.49*fall+.32*shape+.26*np.minimum(hiss,12)
 cache[m]=score,rise,fall,shape
 return cache[m]
starts=np.array([n['start'] for n in notes])

dur=np.array([n['end']-n['start'] for n in notes])
periods=np.arange(.43,.81,.01)
def local_period(t):
 mask=(abs(starts-t)<10)&(dur>.32)&(dur<2.7)
 beats=dur[mask,None]/periods
 return periods[np.argmax(np.sum(np.exp(-((beats-beats.round())/.22)**2),0)-.7*((periods-.61)/.14)**2)]
result=[]
events=[]
bounds=[]
for n in notes:
 a,b=n['start'],n['end']
 p=local_period((a+b)/2)
 margin=max(.46,.77*p)
 score,rise,fall,shape=features(n['midi'])
 candidates=[]
 for i in find_peaks(score,distance=16,height=3.3)[0]:
  t=float(i/50)
  if t<a+margin or t>b-margin:continue
  phase=np.array([t-a,b-t])/p
  beat=np.mean(np.exp(-((phase-phase.round())/.23)**2))
  near=starts[abs(starts-t)<.10]
  if rise[i]<.7 or fall[i]<-.8:continue
  strength=score[i]+1.5*beat+.45*min(2,len(near))+.25*min(3,rise[i],fall[i])
  if strength<6.1:continue
  if len(near):t=round(float(np.median(near)),3)
  candidates.append((strength,t))
 cuts=[a,b]
 for strength,t in sorted(candidates,reverse=True):
  if min(abs(t-x) for x in cuts)>=margin-.04:
   cuts.append(t)
   events.append((n['part'],t,round(float(strength),1)))
 cuts.sort()
 for l,r in zip(cuts,cuts[1:]):
  result.append(dict(n,start=l,end=r))
  bounds.append((a,b))
# Align independently detected attacks that land within 80 ms.
mapping={}
for t in sorted(set(t for _,t,_ in events)):
 if t in mapping:continue
 group=[x for _,x,_ in events if t<=x<=t+.08]
 fixed=[x for x in group if x in starts]
 anchor=round(float(np.median(fixed or group)),3)
 mapping.update({x:anchor for x in group if x not in starts})
# Only move a *new* interior cut. Its time may also be a pre-existing
# release in another part, which must retain the original duration.
for n,(a,b) in zip(result,bounds):
 for key in ['start','end']:
  if a<n[key]<b:n[key]=mapping.get(n[key],n[key])
 if not a<=n['start']<n['end']<=b:
  raise ValueError('Split crossed its parent attack or release.')
result.sort(key=lambda x:x['start'])
assert abs(sum(x['end']-x['start'] for x in result)-dur.sum())<1e-6
(d/'repeats_d.json').write_text(json.dumps(result,indent=2))
print(len(result),len(set(mapping.get(t,t) for _,t,_ in events)))
