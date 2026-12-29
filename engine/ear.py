"""Infer SATB lines from the supplied stereo file and its acoustic candidate table."""
from pathlib import Path
import numpy as np, json
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from itertools import combinations
from collections import Counter
root=Path(__file__).resolve().parent
r,x=wavfile.read(root/'choir.wav')
c=json.loads((root/'blind.json').read_text())
hop=.1
n=int(r*hop)
# Decimate via 4-sample boxcar, apply a centered 300ms Hann, pool L/R power.
x=x[:len(x)//4*4].reshape(-1,4,2).mean(1,dtype=np.float32)
r//=4;n//=4
x=np.pad(x,((n,2*n),(0,0)))
w=np.hanning(3*n).astype('f')[:,None]
from scipy.fft import rfft
a=np.array([np.linalg.norm(rfft(x[i:i+3*n]*w,r//2,axis=0)[:1600],axis=1) for i in range(0,len(x)-3*n,n)])
p=np.arange(36,82)
f=440*2**((p-69-.15)/12)
# Fit several spectral envelopes at each pitch. Allow wide choir pitch dispersion.
D=[]
for h in range(1,6):
 freq=f[:,None]*h
 D.append(np.exp(-.5*((2*np.arange(a.shape[1])-freq)/np.hypot(3,freq*.025))**2))
D=np.vstack([sum(t*d for t,d in zip(tone,D)) for tone in [[1,.24,.14,.07,.03],[.7,1,.42,.24,.13],[.3,.65,1,.38,.3]]]).astype('f')
D/=np.linalg.norm(D,axis=1,keepdims=True)
cross=D@D.T
proj=a@D.T
fit=proj.copy()
for _ in range(16):
 fit*=proj/(fit@cross+1)
s=fit.reshape(len(a),3,-1).sum(1)
s=gaussian_filter1d(s,1,axis=0)
level=s.max(1,keepdims=True)
s/=np.maximum(level,np.percentile(level,65)*.04)
sal=np.bincount(p%12,s.sum(0))
print(sal.astype(int))

time=(np.arange(len(a))+.5)*hop
prior=np.zeros_like(s)
parts=np.zeros((*s.shape,4))
for d in c:
 j=d['midi']-p[0]
 if not 0<=j<len(p):continue
 t=(time>=d['start']-.04)&(time<=d['end']+.04)
 b=(.77 if d['keep'] else .22)+.003*d['note_score']
 prior[t,j]=np.maximum(prior[t,j],b)
 parts[t,j]=np.maximum(parts[t,j],[d[k]/100 for k in 'BTAS'])
fund=a@(D[:len(p)]* (np.abs(2*np.arange(a.shape[1])-f[:,None])<f[:,None]*.1+6)).T
fund=gaussian_filter1d(fund,1,axis=0)
fund/=np.maximum(fund.max(1,keepdims=True),np.percentile(level,65)*.04)
scale=max([np.array([0,2,4,5,7,9,11])+k for k in range(12)],key=lambda m:sal[m%12].sum())%12
print(scale)
q=1.75*np.sqrt(s)+.87*np.sqrt(fund)+prior*.72-1.29-.4*(~np.isin(p%12,scale))
q-=np.maximum(.0,.1-fund)*7
# Reject likely overtones when lower candidate is strong
q[:,12:]-=.52*prior[:,:-12]*s[:,:-12]
q[:,19:]-=.6*prior[:,:-19]*s[:,:-19]
voices=np.arange(4)
def states(t):
 js=np.where(q[t]>-.52)[0]
 js=np.sort(js[q[t,js].argsort()[::-1][:6]])
 out=[(0,0,0,0)]
 for k in range(1,min(len(js),4)+1):
  for sub in combinations(p[js],k):
   if any(b-a<2 for a,b in zip(sub,sub[1:])):continue
   for inds in combinations(voices,k):
    item=[0]*4
    for i,v in zip(inds,sub):item[i]=v
    out.append(item)
 z=np.array(out)
 j=np.maximum(0,z-p[0])
 value=q[t,j]+.24*parts[t,j,voices]-.12*((z-[49,57,63,70])/[5,4,4,5])**2
 return z,np.where(z,value,0).sum(1)-.36*(np.diff(np.sort(z),axis=1)==2).sum(1)
old=np.zeros((1,4),int)
cost=np.zeros(1)
trace=[]
for t in range(len(q)):
 z,score=states(t)
 diff=np.abs(z[:,None,:]-old)
 pen=np.where(diff==0,0,np.where(diff>24,1.95,1.65+.19*diff)).sum(2)
 for k in range(3):
  pen+=2.4*((z[:,None,k]==old[:,k+1])&(z[:,None,k]>0))
  pen+=2.4*((z[:,None,k+1]==old[:,k])&(z[:,None,k+1]>0))
 trans=cost-pen
 idx=trans.argmax(1)
 cost=score+trans.max(1)
 trace.append((z,idx))
 old=z
i=cost.argmax()
track=[]
for z,idx in reversed(trace):
 track.append(z[i])
 i=idx[i]
track=np.array(track[::-1])
events=[]
for part,line in zip('BTAS',track.T):
 edges=np.flatnonzero(np.diff(np.r_[0,line,0]))
 for u,v in zip(edges,edges[1:]):
  if not line[u] or v-u<2:continue
  events.append(dict(start=round(u*hop,2),end=round(v*hop,2),midi=int(line[u]),part=part))
events.sort(key=lambda e:e['start'])
print(len(events),Counter(e['part'] for e in events))
(root/'ear.json').write_text(json.dumps(events,indent=1))
