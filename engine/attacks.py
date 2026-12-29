"""Blind rearticulation pass. Split only, never extend, delete or repitch."""
from pathlib import Path
import json
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from collections import Counter

root=Path(__file__).resolve().parent
events=json.loads((root/'ear.json').read_text())
r,x=wavfile.read(root/'choir.wav')
x=x[:len(x)//4*4].reshape(-1,4,2).mean(1,dtype=np.float32)
r//=4
step=.02
n=round(r*step)
width=8*n
x=np.pad(x,((width//2,width//2),(0,0)))
win=np.hanning(width).astype('f')[:,None]
pitches=np.unique([a['midi'] for a in events])
freq=440*2**((pitches-69-.15)/12)
bins=np.arange(1501)*r/4096
bands=[]
for f in freq:
 for k in range(1,6):
  bands.append(np.exp(-.5*((bins-f*k)/np.hypot(5,f*k*.024))**2))
bands=np.array(bands,dtype=np.float32)
# Compute band powers in batches, preserving stereo energy.
spec=[]
from scipy.sparse import csr_matrix
bands[bands<.01]=0
filters=csr_matrix(bands)
for j in range(0,len(x)-width,100*n):
 frames=np.array([x[i:i+width]*win for i in range(j,min(j+100*n,len(x)-width),n)])
 power=(abs(rfft(frames,4096,axis=1)[:,:len(bins)])**2).sum(2)
 spec.append((filters@power.T).T)
spec=np.vstack(spec).reshape(-1,len(freq),5)
spec=gaussian_filter1d(spec,1.75,axis=0)
def edges(y):
 # Mean power before/after a potential consonant or breath.
 c=np.cumsum(np.pad(y,((20,20),(0,0)),mode='edge'),axis=0)
 return (c[13:-27]-c[3:-37])/10,(c[36:-4]-c[26:-14])/10
def find(a):
 h=spec[:,np.searchsorted(pitches,a['midi']),:]
 first,last=round(a['start']/step),round(a['end']/step)
 if last-first<39:return []
 h=h[first:last].astype(float)
 h+=np.median(h[:,0])*.0005+1
 l,r=edges(h)
 weights=np.array([1,.45,.35,.25,.15])
 def db(y):return 10*np.log10(np.maximum(1,y))
 left=db(l@weights)-db(h@weights)
 right=db(r@weights)-db(h@weights)
 # Favor a trough supported by the fundamental and several harmonics.
 dip=.6*np.minimum(left,right)+.4*np.minimum(db(l)-db(h),db(r)-db(h))[:,0]
 support=np.minimum(db(l)-db(h),db(r)-db(h))
 timbre=np.std(np.clip(db(r)-db(l),-12,12),axis=1)
 score=dip+.24*np.maximum(0,np.median(support,axis=1))+.38*timbre
 idx=find_peaks(score,distance=21,prominence=2.2,height=6.3)[0]
 return [(round((i+first+2)*step,2),round(float(score[i]),1)) for i in idx if 17<=i<=last-first-20 and dip[i]>3 and right[i]>2.6]
out=[]
for a in events:
 points=find(a)
 if points:print(a['part'],a['midi'],a['start'],a['end'],points)
 cut=[a['start']]+[t for t,_ in points]+[a['end']]
 out.extend(dict(a,start=u,end=v) for u,v in zip(cut,cut[1:]))
out.sort(key=lambda d:d['start'])
for part in 'SATB':
 seq=[a for a in out if a['part']==part]
 assert all(a['end']<=b['start'] for a,b in zip(seq,seq[1:]))
for a in events:
 seq=[b for b in out if b['part']==a['part'] and a['start']<=b['start']<a['end']]
 assert seq[0]['start']==a['start'] and seq[-1]['end']==a['end']
 assert all(b['end']>b['start'] and b['midi']==a['midi'] for b in seq)
 assert all(u['end']==v['start'] for u,v in zip(seq,seq[1:]))
print(len(out),Counter(a['part'] for a in out))
(root/'attacks.json').write_text(json.dumps(out,indent=1))
