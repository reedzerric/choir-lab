import numpy as np,json
from scipy.io import wavfile
from scipy.signal import resample_poly,find_peaks
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
root=Path(__file__).parent
a=json.loads((root/'pulse_v1.json').read_text())
b=json.loads((root/'blind.json').read_text())
sr,x=wavfile.read(root/'choir.wav')
x=resample_poly(x.mean(1).astype('f'),8000,sr)
f=np.lib.stride_tricks.sliding_window_view(np.pad(x,640),1280)[::160]
spec=np.concatenate([np.abs(np.fft.rfft(z*np.hanning(1280).astype('f'),4096)) for z in np.array_split(f,50)])
midi=np.arange(36,89)
freq=440*2**((midi[:,None]-69)/12)*np.arange(1,7)
harm=np.array([[spec[:,max(0,round((h-max(5,h*.023))*.512)):min(2049,round((h+max(5,h*.023))*.512)+1)].max(1) if h<3990 else np.zeros(len(f)) for h in row] for row in freq])
def segment(n):
 return slice(round(50*n['start']),round(50*n['end']))
def stats(n):
 h=harm[n['midi']-36,:,segment(n)]
 return np.round(20*np.log10(np.maximum(1,np.median(h,axis=1)))).astype(int)
ts=np.array([i['start'] for i in a])
ps=np.array([i['midi'] for i in a])
def mode(t):
 nearby=np.abs(ts-t)<6
 if nearby.sum()>=21: return 'full'
 return 'TB' if np.percentile(ps[nearby],35)<60 else 'SA'
# Maintain dense texture through a thinning cadence unless a sustained sparse block follows.
modes=[mode(t) for t in ts]
for j in range(len(a)):
 if 'full' in modes[:j] and 'full' not in modes[j:] and ts[-1]-ts[j]<17: modes[j]='full'
import itertools
for mode_name,indices in itertools.groupby(range(len(a)),key=lambda j:modes[j]):
 run=list(indices)
 if mode_name!='full': continue
 first,last=run[0],run[-1]
 if first>0 and last+1<len(a) and modes[first-1]==modes[last+1] and ts[last]-ts[first]<5:
  for j in run:modes[j]=modes[first-1]
 elif first>0:
  for j in range(first,max(0,first-14),-1):
   if ts[j]-max(n['end'] for n in a[:j])>.65:
    modes[j:first]=['full']*(first-j)
    break
sparse=[]
out=[]
for n,group in zip(a,modes):
 if group=='full':
  out.append(dict(n))
  continue
 p=n['midi']
 v=stats(n)
 if group=='TB' and (p>65 or (p>=62 and v[0]-v[1]>19)):continue
 if group=='SA' and p<58:continue
 score=.55*v[0]+.28*v[1]+.17*v[2]+min(n['end']-n['start'],1)*6
 if sparse and sparse[-1][0]==group and n['start']-sparse[-1][1]['start']<.27:
  if sparse[-1][2]>score: continue
  sparse.pop()
 sparse.append((group,dict(n),score))
for k,(group,n,_) in enumerate(sparse):
 if k+1<len(sparse) and sparse[k+1][0]==group:
  nxt=sparse[k+1][1]['start']
  n['end']=min(n['end'],nxt)
 if n['end']-n['start']<.2:continue
 for part in group:
  out.append(dict(n,part=part))
# Estimate local subdivision from attack interval multiples, with wider confidence near detected attacks.
def subdivision(t):
 d=np.diff(ts[np.abs(ts-t)<10])
 grid=np.arange(.45,.88,.01)
 d=d[(d>.37)&(d<2.5)]
 err=d[:,None]/grid
 support=np.exp(-.5*((err-err.round())/.12)**2)/(1+.25*err.round())
 return grid[support.sum(0).argmax()]
def splits(n):
 t=n['start'];e=n['end']; L=e-t
 if L<.88:return []
 step=subdivision(t)
 h=harm[n['midi']-36,:4,segment(n)]
 db=20*np.log10(1+gaussian_filter1d(h,1.8,axis=1))
 # simultaneous recovery of fundamental and overtones after a trough
 scores=[]
 back=[i['start'] for i in b if i['midi']==n['midi'] and i['note_score']>=56 and t+.26<i['start']<e-.26]
 for j in range(17,len(db[0])-17):
  d=j/50
  prev=np.percentile(db[:,j-16:j-5],70,axis=1)
  trough=np.min(db[:,j-6:j+1],axis=1)
  after=np.percentile(db[:,j+2:j+11],70,axis=1)
  rise=np.minimum(prev,after)-trough
  rhythm=np.exp(-.5*((d/step-round(d/step))/.17)**2)
  conf=any(abs(z-t-d)<.105 for z in back)
  scores.append(.5*rise[0]+.5*np.median(rise[1:])+2.8*rhythm+2.1*conf)
 peaks=find_peaks([0]+scores+[0],distance=20,height=7.8,prominence=1.1)[0]
 return [round(t+(j+16)/50,2) for j in peaks]
result=[]
for part in 'SATB':
 row=sorted([n for n in out if n['part']==part],key=lambda n:n['start'])
 for j,n in enumerate(row):
  if j+1<len(row):n['end']=min(n['end'],row[j+1]['start'])
  if n['end']-n['start']<.16:continue
  cuts=[n['start'],*splits(n),n['end']]
  for t,e in zip(cuts,cuts[1:]):
   result.append(dict(start=t,end=e,midi=n['midi'],part=part))
result.sort(key=lambda n:n['start'])
assert all(any(x['midi']==n['midi'] and x['start']<=n['start']<x['end'] for x in a) for n in result)
print(len(sparse),len(out),len(result))
print(' '.join('%g%s%d'%(n['start'],n['part'],n['midi']) for n in result if n['part'] in 'ST'))
(root/'identity_c.json').write_text(json.dumps(result,indent=1))
