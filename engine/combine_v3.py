"""Audio-only phrase voting and sustained shared-line hypothesis."""
from pathlib import Path
import numpy as np,json
from scipy.io.wavfile import read
from scipy.ndimage import gaussian_filter1d
w=Path(__file__).parent
def load(k):return json.loads((w/(k+'.json')).read_text())
raw=load('pulse_v1')
A,B,C=[load('identity_'+k) for k in 'abc']
sr,x=read(w/'choir.wav')
x=x.astype('f').mean(1)[::4];sr//=4
grid=np.arange(.05,len(x)/sr,.1);pitch=np.arange(32,88);f=440*2**((pitch-69)/12)
N=len(grid);L=int(sr*.2)
frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,L),L)[::L//2][2:2+N]
power=abs(np.fft.rfft(frames*np.hanning(L),4096))
mag=np.stack([power[:,np.round(hz*4096/sr).astype(int)+np.arange(-2,3)].max(1) for hz in f],1)
mask=np.zeros_like(mag)
def interval(n):return slice(min(N-1,max(0,int(n['start']*10))),min(N,max(int(n['start']*10)+1,round(n['end']*10))))
for n in raw:mask[interval(n),n['midi']-32]=1
val=mask*mag
root=val.argmax(1)
main=pitch[root]
others=(pitch[None,:]-main[:,None])%12!=0
independent=(val*others).max(1)>.18*val.max(1)
active=val.max(1)>0
def smooth(x):return gaussian_filter1d(x.astype(float),23)
weight=smooth(active)+.0001
thin=smooth(independent)/weight
center=smooth(main*active)/weight
# Retain a texture state over the phrase, with hysteresis across abrupt jumps.
states=np.column_stack([np.maximum(0,63-center)*.4+thin*3,np.maximum(0,center-60)*.4+thin*3, .95+np.zeros(N)])
cost=np.zeros(3);chain=[]
for row in states:
 p=cost[:,None]+6*(1-np.eye(3));chain.append(p.argmin(0));cost=row+p.min(0)
k=cost.argmin();seq=[]
for a in chain[::-1]:seq.append(k);k=a[k]
seq=np.array(seq[::-1])
def ov(a,b):return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
def assign(n,p):return {k:n[k] for k in ['midi','start','end']}|dict(part=p)
def support(n,model):
 return {a['part'] for a in model if a['midi']==n['midi'] and ov(a,n)>.45*(n['end']-n['start'])}
def choose(n):
 sl=interval(n)
 return np.bincount(seq[sl],minlength=3).argmax()
def share(model):
 result=[]
 for n in model:
  sl=interval(n);mode=choose(n);m=n['midi']
  if mode<2 and np.mean(main[sl]==m)>=.48 and ((mode==0 and 56<=m<=78) or (mode==1 and 41<=m<=67)):
   for p in ['SA','TB'][mode]:result.append(assign(n,p))
  else:result.append(n)
 return result
def dedup(notes):
 result=[]
 for a in sorted(notes,key=lambda n:(n['start'],n['end'])):
  if not any(b['part']==a['part'] and b['midi']==a['midi'] and ov(b,a)>.01 for b in result):result.append(a)
 return result
def vote():
 out=[]
 for n in C:
  p=n['part'];sets=[support(n,m) for m in [A,B,raw]]
  options=[q for q in 'SATB' if sum(q in s for s in sets)>=2]
  if len(support(n,C))>1 or not options:options=[p]
  for q in options:out.append(assign(n,q))
 return out
for name,items in [('shared_v3',share(raw)),('combine_v3',share(vote()))]:
 out=dedup(items)
 (w/(name+'.json')).write_text(json.dumps(out))
 print(name,len(out))
