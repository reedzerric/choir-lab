import json,wave,numpy as np
from pathlib import Path
root=Path(__file__).parent
d=json.loads((root/'pulse_v1.json').read_text())
b=json.loads((root/'blind.json').read_text())
parts='SATB'
w=wave.open(str(root/'choir.wav'))
x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,2)[::4].astype('f')
win=np.hanning(2400).astype('f')
features=[]
for n in d:
 f=440*2**((n['midi']-69)/12)
 t=np.arange(n['start']+.09,n['end']-.04,.085)
 if len(t)==0:t=np.array([(n['start']+n['end'])/2])
 h=np.arange(1,8)
 y=x[((t[:,None]*12000).astype(int)+np.arange(-1200,1200)).clip(0,len(x)-1)]
 z=np.fft.rfft(y*win[None,:,None],4096,axis=1)
 k=np.round((f*h[:,None]*2**(np.arange(-4,5)*.12/12))*4096/12000).astype(int).clip(0,2048)
 a=z[:,k,:]
 energy=(abs(a)**2).mean(axis=2)
 amp=np.sqrt(energy.mean(2)+1)
 pan=np.log((energy[:,:,0]+1)/(energy[:,:,1]+1))
 coh=((a[:,:,:,0]*a[:,:,:,1].conj()).mean(2)/(amp**2))
 tilt=np.log(amp+1)
 features.append(np.median(np.column_stack([pan[:,0],np.median(pan,1),coh[:,0].real,coh[:,0].imag,coh.real.mean(1),tilt[:,0],tilt[:,1:4]-tilt[:,0,None],tilt[:,4:].mean(1)-tilt[:,0]]),axis=0))
F=np.array(features)
F=((F-np.median(F,0))/F.std(0).clip(.001)).clip(-3,3)
for p in parts:
 if any(n['part']==p for n in d):print(p,F[[n['part']==p for n in d]].mean(0).round(2))
M=np.array([n['midi'] for n in d])
orig=np.array([parts.index(n['part']) for n in d])
cent=np.array([70,64,58,50])
profiles=np.array([F[orig==i].mean(0) if np.any(orig==i) else F.mean(0) for i in range(4)])
ac=np.mean((F[:,None,:]-profiles)**2,2)
em=.45*((M[:,None]-cent)/4)**2+1.65*ac
em-=em.min(1,keepdims=True)
states={(-1,)*4:(0,[])}
for i,n in enumerate(d):
 t=n['start']
 dst={}
 for state,(cost,path) in states.items():
  for p,j in enumerate(state):
   if j>=0 and d[j]['end']>t+.001:continue
   c=cost+float(em[i,p])
   if j>=0:
    gap=t-d[j]['end']
    if gap<2:
     dist=abs(int(M[i]-M[j]))
     delta=min(2.,float(np.mean((F[i]-F[j])**2)))
     c+=np.exp(-gap/.8)*(.24*max(0,dist-2)+.41*delta-.76)-.48*np.exp(-gap/.085)
     if n['source']==d[j]['source']:c-=2
   for q,l in enumerate(state):
    if q!=p and l>=0 and d[l]['end']>t+.13 and (p-q)*(M[i]-M[l])>0:c+=2
   key=tuple(i if q==p else l if l>=0 and d[l]['end']>t-2 else -1 for q,l in enumerate(state))
   if key not in dst or c<dst[key][0]:dst[key]=(c,path+[p])
 states=dict(sorted(dst.items(),key=lambda a:a[1][0])[:96])
cost,path=min(states.values())
print('changes',sum(orig!=path))
out=[]
def emit(n,p):
 out.append(dict(start=n['start'],end=n['end'],midi=n['midi'],part=parts[p]))
for n,p in zip(d,path):emit(n,p)
for i,(n,p) in enumerate(zip(d,path)):
 t,u,m=n['start'],n['end'],n['midi']
 support=[r for r in b if r['midi']==m and r['pitch_score']>=70 and min(u,r['end'])-max(t,r['start'])>.16]
 if not support:continue
 for q in (p-1,p+1):
  if not 0<=q<4 or abs(m-cent[q])>7:continue
  same=[r for r in out if r['part']==parts[q]]
  t,u=n['start'],n['end']
  for r in same:
   if r['start']<t<r['end']:t=r['end']
   if r['start']<u<r['end']:u=r['start']
  if u-t<.36 or any(r['start']<u and r['end']>t for r in same):continue
  local=[r for r in support if min(u,r['end'])-max(t,r['start'])>.16]
  if not local:continue
  before=any(0<=t-r['end']<.45 and abs(m-r['midi'])<=5 for r in same)
  after=any(0<=r['start']-u<.45 and abs(m-r['midi'])<=5 for r in same)
  dual=any(a['path']!=r['path'] and min(u,r['end'],a['end'])-max(t,a['start'],r['start'])>.2 for a in support for r in support)
  if (before and after or dual and (before or after)) and max(r[parts[q]] for r in local)>12 and em[i,q]<1.5:
   emit(dict(n,start=t,end=u),q)
   print('double',t,m,parts[p],parts[q],dual)
   break
out.sort(key=lambda r:r['start'])
for p in parts:
 a=[r for r in out if r['part']==p]
 print(p,len(a),sum(x['end']>y['start']+.001 for x,y in zip(a,a[1:])))
(root/'identity_b.json').write_text(json.dumps(out))
