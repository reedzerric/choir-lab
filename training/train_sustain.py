"""Train a small spectral estimator. Each example is an independent unordered
collection of synthetic harmonic peaks, with no time, score or audio input."""
import sys,time
from pathlib import Path
import numpy as np
import torch,torch.nn as nn
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'engine'))
from pitch_model import PITCH,BINS,BOTTOM,SIZE,GRID,HZ,PICKS,REL,run
torch.set_num_threads(4)
torch.manual_seed(992515)
def spectra(r,N):
    # Sample a new independent chord, with no melody or rhythmic context.
    def U(*shape):return r.random(shape)
    def Z(*shape):return r.standard_normal(shape)
    idx,v=np.where(np.arange(8)<r.choice([0,1,2,3,4,5,6,7,8],size=(N,1),p=[.01,.045,.07,.13,.22,.22,.18,.09,.035]))
    k=len(idx)
    m=np.rint(np.clip(r.normal(59,12,k),32,84)).astype(int)
    key=r.integers(0,12,N)
    scale=r.choice([0,2,4,5,7,9,11],size=k)
    chord=r.choice([0,0,0,3,4,7,7,9,10,11],size=k)
    tonality=U(N)[idx]
    pc=(key[idx]+np.where(tonality<.4,chord,scale))%12
    m=np.where(tonality>.32,m,m+(pc-m+6)%12-6)
    m=np.clip(m,32,84)
    y=np.zeros((N,len(PITCH)),dtype='f')
    y[idx,m-32]=1
    # Variation in tuning, harmonic spread, vowel, level, voice type and room.
    nominal=440*2**((m-69)/12)
    freq=nominal*2**((.048*Z(N)[idx]+(.012+.087*U(N)[idx])*Z(k))/12)
    h=np.arange(1,19)[None,:]
    f=freq[:,None]*h
    # Randomized vowel resonances; formant centers are not pitch targets.
    size=np.clip(.92+.004*(m-48)+.07*Z(k),.79,1.25)
    row=r.integers(0,6,k)
    centers=np.array([[650,1150,2650],[340,2300,3100],[350,860,2500],[440,1650,2450],[550,1370,2500],[450,930,2700]])[row]*size[:,None]*np.exp(.1*Z(k,3))
    widths=np.array([120,170,230])[None,:]*(.58+U(k,3))
    amp=h**(-.65-.95*U(k,1))
    for j in range(3):
        boost=(1+U(k,1)*[7,5,4][j])
        amp*=1+boost/(1+((f-centers[:,j,None])/widths[:,j,None])**2)
    amp*=np.exp((.23+.36*U(k,1))*Z(k,h.size))
    amp[:,0]*=np.exp(.55*Z(k))
    # Independent harmonic stacks, oscillator and singer spectra. No
    # time cues, sampled notes, or observation-derived targets.
    slope=U(k,1)*.55+.055
    tone=h**(-U(k,1)*.81)*np.exp(-(h-1)*slope)
    tone*=np.exp((.07+.31*U(k,1))*Z(k,h.size))
    high=r.integers(5,17,(k,1))
    tone*=np.where(h<=high,1.,np.exp(-.9*(h-high)-2.))
    ring=U(k)<.19
    tone[ring,1]*=np.exp(.55+1.42*U(ring.sum()))
    tone[ring,0]*=np.exp(-1.4*U(ring.sum()))
    amp=np.where((U(N,1)[idx]>.09),tone,amp)
    amp/=amp.max(1,keepdims=True)
    amp*=np.exp(np.clip(.38*Z(k,1)-1.24*(U(k,1)<.13),-2.0,1.45))
    amp*=np.where(f<80,np.clip(f/95,.34,1),1)
    # Add faint, unrelated residuals resembling other partials or decays.
    nleft=N*2
    f=np.r_[f.ravel(),np.exp(np.log(70)+U(nleft)*4.1)]
    amp=np.r_[amp.ravel(),np.exp(-4.2+1.*Z(nleft))]
    chan=np.r_[np.repeat(idx,h.size),np.repeat(np.arange(N),2)]
    cent=(69+12*np.log2(f/440)-BOTTOM)*BINS
    # Effective resolution at the fundamental depends on the window in Hz.
    width=np.hypot((3.45+1.4*U(N)[chan])*17.31*BINS/f,(.016+.12*U(N)[chan])*BINS)
    bins=np.rint(cent).astype(int)
    F=np.zeros(N*SIZE)
    for step in range(-11,12):
        dest=bins+step
        vals=amp**2*np.exp(-((dest-cent)/width)**2)
        F+=np.bincount(chan*SIZE+dest.clip(0,SIZE-1),weights=vals,minlength=N*SIZE)
    F=np.sqrt(F.reshape(N,SIZE))*(.87+.26*U(N,SIZE))
    F*=np.exp(.12*Z(N,SIZE))
    from scipy.ndimage import gaussian_filter1d
    F+=gaussian_filter1d(F,2.2,axis=1)*np.exp(-3.8+1.1*Z(N,1))
    F+=gaussian_filter1d(F,6,axis=1)*np.exp(-5.2+1.7*Z(N,1))
    F+=(.3+U(N,SIZE))*np.exp(-9.7+2.*Z(N,1))
    F/=F.max(1,keepdims=True)+1e-7
    return np.maximum(-1,1+np.log(F+1e-5)*.37).astype('f'),y
def network(n,m,k,o):
    return nn.Sequential(nn.Linear(n,m),nn.SiLU(),nn.Linear(m,k),nn.SiLU(),nn.Linear(k,o))
picks=torch.tensor(PICKS).long()
rel=torch.tensor(REL).long()
pos=(torch.tensor(PITCH).float()-58)/24
a=network(PICKS.shape[1]+1,64,32,13)
b=network(13+4*REL.shape[1],48,20,1)
def model(x):
    l=a(torch.cat([x[:,picks],pos[None,:,None].expand(len(x),-1,-1)],2))
    z=torch.cat([l[:,:,:4],torch.zeros((len(l),1,4))],1)[:,rel].flatten(2)
    return b(torch.cat([l,z],2)).squeeze(2),l[:,:,0]
def save():
    weights={}
    for name,net in [('a',a),('b',b)]:
        for i,k in enumerate((0,2,4)):
            weights[name+str(i)+'w']=net[k].weight.detach().numpy().T
            weights[name+str(i)+'b']=net[k].bias.detach().numpy()
    np.savez_compressed(root/'engine'/'sustain.npz',**weights)
if __name__=='__main__':
    r=np.random.default_rng(28915)
    vx,vy=spectra(np.random.default_rng(98273),512)
    start=time.time()
    param=list(a.parameters())+list(b.parameters())
    opt=torch.optim.AdamW(param,lr=.004)
    steps=int(sys.argv[1]) if len(sys.argv)>1 else 6200
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.004,total_steps=steps,pct_start=.12)
    lf=nn.BCEWithLogitsLoss()
    for step in range(steps):
        x,y=map(torch.from_numpy,spectra(r,128))
        opt.zero_grad();p,q=model(x)
        loss=lf(p,y)+.25*lf(q,y)
        loss.backward()
        opt.step();sch.step()
        if step%300==0 or step==steps-1:
            save()
            with torch.no_grad():
                p=torch.sigmoid(model(torch.from_numpy(vx))[0]).numpy()
            print(step,round(time.time()-start,2),float(loss.detach()),[round(200*((p>cut)*vy).sum()/((p>cut).sum()+vy.sum()),2).item() for cut in [.25,.5,.75]],np.max(abs(run(vx,root/"engine"/"sustain.npz")-p)),flush=True)
