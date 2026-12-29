import json, numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import rfft
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'combine_v3.json').read_text())
c=json.loads((p/'blind.json').read_text())
sr,x=wavfile.read(p/'choir.wav')
x=resample_poly(x.mean(1).astype('f'),1,8); sr//=8
t=np.arange(0,len(x)/sr,.04)
z=np.lib.stride_tricks.sliding_window_view(np.pad(x,720),1440)[::240][:len(t)]
X=np.abs(rfft(z*np.hanning(1440).astype('f'),n=4096,workers=2))
f=np.arange(X.shape[1])*sr/4096
parts='SATB'
V=np.zeros((len(t),4),int)
for n in d:
 V[(t>=n['start'])&(t<n['end']),parts.index(n['part'])]=n['midi']
def hz(m):return 440*2.**((m-69)/12)
def runs(a):
 return np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2)
def feature(m):
 F=hz(m)*np.arange(1,8)
 # Local peak amplitudes and offsets
 offset=[]; peaks=[]; contrast=[]; mask=[]
 for h in F[F<2800]:
  bins=np.where(abs(f-h)<max(4,h*.023))[0]
  peak=X[:,bins].max(1)
  offset.append(1200*np.log2(f[bins[X[:,bins].argmax(1)]]/h))
  side=np.where((abs(f-h)>max(7,h*.032))&(abs(f-h)<max(18,h*.094)))[0]
  peaks.append(peak)
  contrast.append(20*np.log10((peak+1)/(np.median(X[:,side],1)+1)))
  base=hz(V)
  mask.append(np.any((V>0)&(abs(h-np.maximum(1,np.rint(h/base))*base)<max(8,.043*h)),axis=1))
 P=np.stack(peaks,1); C=np.stack(contrast,1); M=np.stack(mask,1)
 A=20*np.log10((1+P)/(1+X.max(1)[:,None]))
 good=(A>-25)&(C>4)
 return A,C,(good&~M).sum(1),good.sum(1),M[:,0],np.stack(offset,1)[:,0]
ranges={q:[min(n['midi'] for n in d if n['part']==q),max(n['midi'] for n in d if n['part']==q)] for q in parts if any(n["part"]==q for n in d)}
from functools import lru_cache
feature=lru_cache(None)(feature)

from scipy.ndimage import binary_closing
pool=[]
dense=((V>0).sum(1)>=2)&(V.max(1)-np.where(V>0,V,100).min(1)>=4)
for m in sorted(set(n['midi'] for n in c)):
 if m<min(v[0] for v in ranges.values()) or m>max(v[1] for v in ranges.values()):continue
 evidence=np.zeros(len(t))
 independence=np.zeros(len(t))
 for n in c:
  if n['midi']!=m:continue
  r=(t>=n['start'])&(t<n['end'])
  evidence[r]=np.maximum(evidence[r],n['note_score'])
  independence[r]=np.maximum(independence[r],n['independence'] or 0)
 if not np.any(dense&(evidence>0)):continue
 A,C,R,G,M,O=feature(m)
 for j,q in enumerate(parts):
  if q not in ranges:continue
  lo,hi=ranges[q]
  if not lo<=m<=hi:continue
  fit=(V[:,j]==0)&(V[:,j+1:]<m).all(1)&((V[:,:j]>m)|(V[:,:j]==0)).all(1)
  for a,b in runs(binary_closing(dense&(evidence>=32)&fit,iterations=4)&fit):
   if b-a<7:continue
   sl=slice(a,b)
   amp,cont,res,good,masked,offset=[np.mean(arr[sl]) for arr in (A[:,0],C[:,0],R,G,M,abs(O))]
   semitone=(abs(V[sl]-m)==1).any(1).mean()
   if semitone>.22 or (evidence[sl]>0).mean()<.65 or amp<-26 or cont<9 or offset>32:continue
   octave=((V[sl]==m-12).any(1)).mean()>.55
   if octave:
    lower=feature(m-12)[0][sl,0]
    if independence[sl].max()<40 or amp-lower.mean()<6 or good<1.65 or cont<17:continue
   elif res<1.45 and not (res>.75 and cont>17 and amp>-16 and q=='T'):continue
   neighbors=[n for n in d if n['part']==q and (0<=t[a]-n['end']<1.5 or 0<=n['start']-t[min(len(t)-1,b)]<1.5)]
   cost=np.mean([abs(n['midi']-m) for n in neighbors]) if neighbors else 7
   score=cont*.22+res+amp*.15+evidence[sl].mean()*.05-cost*.25+(b-a)*.04-abs(m-np.median([n['midi'] for n in d if n['part']==q]))*.21
   if score>2.4:pool.append((score,a,b,j,m))
new=[]
for score,a,b,j,m in sorted(pool,reverse=True):
 if V[a:b,j].any() or (V[a:b,j+1:]>=m).any() or ((V[a:b,:j]<=m)&(V[a:b,:j]>0)).any():continue
 q=parts[j]
 start=max([float(t[a])]+[n['end'] for n in d if n['part']==q and n['end']<=t[a]])
 end=min([float(t[min(len(t)-1,b)])]+[n['start'] for n in d if n['part']==q and n['start']>t[b-1]])
 item=dict(start=round(start,2),end=round(end,2),part=q,midi=m)
 new.append(item)
 V[a:b,j]=m
 print(round(score,2),item)
out=sorted(d+new,key=lambda n:(n['start'],parts.index(n['part'])))
for q in parts:
 v=[n for n in out if n['part']==q]
 for a,b in zip(v,v[1:]):
  assert a['end']<=b['start'] or (a in d and b in d),(a,b)
assert all(any(n['midi']==r['midi'] and n['end']>r['start'] and n['start']<r['end'] for r in c) for n in new)
(p/'dense_e.json').write_text(json.dumps(out))
print(len(out),len(new))
