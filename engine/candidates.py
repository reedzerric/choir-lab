from pathlib import Path
import numpy as np,json,pickle
w=Path(__file__).parent
D={'ts':pickle.loads((w/'rerun.pkl').read_bytes())[0][3]}
T=dict(np.load(w/'temporal.npz'))
obs=[p for path in D['ts'] for p in path]
n=len(obs);assert n==len(T['retain'])
q=dict(np.load(w/'owned.npz'))
assert np.allclose(q['hz'],[p[2] for p in obs])
def arr(v):return np.asarray(v,dtype=float).round(4).tolist()
def curve(c):return np.where(np.isfinite(c),np.round(c,4).astype(object),None).tolist()
def label(m):return 'C C# D D# E F F# G G# A A# B'.split()[m%12]+str(m//12-1)
# Piecewise constant pitch, time in 40 ms frames, minimum 3 observations per interval
def partition(x):
 n=len(x);cost=[0]+[np.inf]*n;pred=[-1]*(n+1)
 for b in range(3,n+1):
  for a in range(b-3,-1,-1):
   if not np.isfinite(cost[a]):continue
   y=x[a:b];m=np.median(y)
   value=cost[a]+1.75+np.minimum((y-m)**2,1.6).sum()
   if value<cost[b]:cost[b]=value;pred[b]=a
   if b-a>15 and abs(x[a]-x[b-1])>3:break
 b=n;out=[]
 while b>0:
  a=pred[b];assert a>=0
  out.append((a,b));b=a
 return out[::-1]
keep=T['retain'].astype(bool)
wt=q['weight']*keep

notes=[];offset=0
for pid,path in enumerate(D['ts']):
 x=69+12*np.log2(np.array([p[2] for p in path])/440.)
 for a,b in partition(x):
  idx=slice(offset+a,offset+b)
  y=x[a:b];mid=int(round(np.median(y)))
  start=round(path[a][0]/25-.02,3);end=round(path[b-1][0]/25+.02,3)
  fit=np.mean(np.exp(-.5*((y-mid)/.5)**2))
  evidence=np.mean(q['weight'][idx]);coverage=len(y)*.04/(end-start)
  pitchscore=round(100*(.65*fit+.2*min(1,len(y)/9)+.15*coverage))
  scores=np.average(q['scores'][idx],axis=0,weights=.05+q['weight'][idx])
  part='SATB'[np.argmax(scores)];partscore=round(100*max(scores))
  cand=T['parent'][idx]>0
  def metric(name):
   vals=T[name][idx][cand]
   vals=vals[np.isfinite(vals)]
   return round(100*float(np.median(vals))) if len(vals) else None
  independence=metric('independent')
  ownscore=independence if independence is not None else 100
  kept=keep[idx].mean()>=.5
  strength=round(pitchscore*(.55+.45*evidence)*(.4+.6*ownscore/100))
  reasons=[]
  if not kept:reasons.append('possible overtone')
  if np.any(T['ambiguous'][idx]) or (cand.any() and ownscore<70):reasons.append('shared harmonics')
  if partscore<60:reasons.append('part overlap')
  if pitchscore<70:reasons.append('unstable pitch')
  if len(y)<5:reasons.append('brief')
  if strength<55 and not reasons:reasons.append('weak evidence')
  note=dict(path=pid,start=start,end=end,midi=mid,note=label(mid),part=part,pitch_score=pitchscore,note_score=strength,part_score=partscore,**dict(zip('SATB',arr(100*scores))),independence=independence,**{z:metric(z) for z in ('phase','vibrato','amplitude','envelope')},keep=bool(kept),reason=', '.join(reasons),parent_hz=round(float(np.median(T['parent'][idx][cand])),1) if cand.any() else None)
  notes.append(note)
  for l in range(a,b):
   j=offset+l
   path[l].extend([bool(keep[j]),round(float(T['parent'][j]),1),int(T['harmonic'][j]),bool(T['ambiguous'][j]),note])
 offset+=len(path)
notes.sort(key=lambda x:(x['start'],x['midi']))
for i,r in enumerate(notes):r['id']=i
(w/'blind.json').write_text(json.dumps(notes))
