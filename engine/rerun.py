import numpy as np, json
from scipy.io.wavfile import read
from scipy.signal import resample_poly
from scipy.optimize import linear_sum_assignment
from scipy.fft import rfft
from pathlib import Path
w=Path(__file__).parent
fs,y=read(w/'choir.wav')
y=resample_poly(y.astype(float).mean(axis=1)/32768,12000,fs)
T=np.arange(0,len(y)/12000,.04)
y=np.pad(y,960)
win=np.hanning(1920)
F=65*2**(np.arange(0,45,.1)/12)
H=np.arange(1,9)
freq=F[:,None]*H
K=np.rint(freq*8192/12000).astype(int)
S=np.array([np.abs(rfft(win*y[i:i+1920],8192))[:6000*8192//12000+1]/480 for i in range(0,len(T)*480,480)])
S=np.pad(S,((0,0),(0,2000)))
mx=S.max()
frames=[]
for spec in S:
    a=spec[K]
    rem=a**.7
    det=[]
    for j in range(8):
        score=(rem/np.sqrt(H)).sum(axis=1) * (rem[:,0]/(rem.max(axis=1)+1e-9))**.4
        i=score.argmax()
        if a[i,0]<mx*.009 or score[i]<(.29*top if j else 0):break
        if not j: top=score[i]
        v=a[i]
        if not np.linalg.norm(v):break
        det.append((i,v/np.linalg.norm(v),np.linalg.norm(v)))
        multiple=np.maximum(1,np.rint(freq/F[i]))
        rem*=np.clip((abs(freq-multiple*F[i])-8-multiple*1.2)/10,0,1)
        rem[abs(F-F[i])<max(12,.055*F[i])]=0
    frames.append(sorted(det))
print(len(T),np.bincount(list(map(len,frames))),flush=True)
feat=np.zeros((len(T),8,8))
for k,frame in enumerate(frames):
    for j,(_,u,mag) in enumerate(frame): feat[k,j]=u
np.save(w/'features.npy',feat)
# Fixed duration harmonic motion fit, with polynomial trend removed
rates=np.arange(3,9.01,.25)
t=np.arange(-20,1)*.04
A=np.array([np.stack([t*0+1,t,t*t,np.sin(t*r*2*np.pi),np.cos(t*r*2*np.pi)],axis=1) for r in rates])
B=np.linalg.pinv(A[:,:-1])
def track(method):
    tracks=[]; active=[]; links=set()
    for k,det in enumerate(frames):
        active=[a for a in active if k-a[-1][0]<=3]
        cost=np.zeros((len(active),len(det)))+100
        for i,a in enumerate(active):
            gap=k-a[-1][0]
            p=np.array([z[2] for z in a[-20:]])*.1
            v=np.clip(np.median(np.diff(p[-6:])), -.38,.38) if len(p)>=3 else 0
            pred=p[-1]+gap*v
            h=a[-1][3]
            if method&1: h=np.mean([z[3] for z in a[-8:]],axis=0)
            rate=quality=0
            if len(p)==20 and k-a[-20][0]==20:
                coef=B@p
                fits=(A@coef[:,:,None])[:,:,0]
                err=((fits[:,:-1]-p)**2).sum(axis=1)
                l=err.argmin()
                amp=np.linalg.norm(coef[l,3:])
                quality=amp**2/(amp**2+2*err[l]/20+.001)
                if .025<amp<.45 and quality>.28:
                    rate=rates[l]
                    if method&2:pred+=quality*np.clip(fits[l,-1]-pred,-.5,.5)
            a[-1][-1]=rate
            for j,(f,u,mag) in enumerate(det):
                d=abs(f*.1-pred)
                if abs(p[-1]-f*.1)<1.5+gap*.32:
                    cost[i,j]=d+.16*(gap-1)+(.95*np.linalg.norm(h-u) if method&1 else 0)
        used=set()
        for i,j in zip(*linear_sum_assignment(np.c_[cost,np.full((len(active),len(active)),1.85)])):
            if j>=len(det):continue
            a=active[i];links.add((a[-1][0],a[-1][1],k,j))
            used.add(j);a.append([k,j,*det[j],0])
        for j,obj in enumerate(det):
            if j not in used:
                a=[[k,j,*obj,0]];tracks.append(a);active.append(a)
    out=[]
    for a in tracks:
        if len(a)<6:continue
        out.append([[k,j,round(F[f],2),round(u[2:].sum()/u.sum(),3),round(20*np.log10(mag/mx),1),r] for k,j,f,u,mag,r in a])
    return out,links
out=[];links=[]
for m in range(4):
    a,b=track(m);out.append(a);links.append(b)
    print(m,len(a),len(b),max(map(len,a),default=0),flush=True)
import pickle
pickle.dump((out,links,len(T)),open(w/'rerun.pkl','wb'))
