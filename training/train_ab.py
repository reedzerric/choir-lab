"""Train a compact temporal network from generate_ab.py tensors only."""
import os,sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import time, argparse
SEED=66211
WIDTH=48
STRIDE=(1,2,4,8,16)
def layer(din,dout,k=1,dil=1):
    return nn.Sequential(nn.Conv1d(din,dout,k,padding=k//2*dil,dilation=dil,bias=False),nn.BatchNorm1d(dout))
class Panel(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.start=layer(n,WIDTH)
        self.steps=nn.ModuleList([layer(WIDTH,WIDTH,5,d) for d in STRIDE])
        self.finish=nn.Conv1d(WIDTH,5,1)
    def forward(self,x):
        x=F.silu(self.start(x))
        for conv in self.steps:
            x=.72*x+F.dropout(F.silu(conv(x)),.095,self.training)
        return self.finish(x)
    def pack(self,path,mean,scale):
        out=dict(mean=mean,std=scale,stride=np.array(STRIDE))
        for i,block in enumerate([self.start,*self.steps]):
            conv,bn=block
            gain=bn.weight.detach()/torch.sqrt(bn.running_var+bn.eps)
            out[f'w{i}']=(conv.weight.detach()*gain[:,None,None]).numpy().transpose(2,1,0)
            out[f'b{i}']=(bn.bias.detach()-gain*bn.running_mean).numpy()
        out['endw']=self.finish.weight.detach().numpy()[:,:,0].T
        out['endb']=self.finish.bias.detach().numpy()
        np.savez(path,**out)
def train(folder,output,epochs=21,threads=2,width=48):
    global WIDTH
    WIDTH=width
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    folder=Path(folder)
    X=np.load(folder/'x.npy',mmap_mode='r')
    Y=np.load(folder/'y.npy',mmap_mode='r')
    split=(len(X)*92//100//12)*12
    sample=X[:split:17].astype('f')
    mean=sample.mean((0,1),dtype='d').astype('f')
    scale=sample.std((0,1),dtype='d').clip(.014).astype('f')
    def batch(index):
        x=torch.as_tensor(X[index].astype('f'))
        y=torch.as_tensor(Y[index].astype('f'))
        x=((x-torch.as_tensor(mean))/torch.as_tensor(scale)).clamp_(-5,5)
        return x.transpose(1,2).contiguous(),y.transpose(1,2)
    val=[batch(np.arange(j,min(len(X),j+256))) for j in range(split,len(X),256)]
    model=Panel(X.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00022)
    t=time.time();best=-1
    for epoch in range(epochs):
        model.train()
        losses=[]
        indices=torch.randperm(split).numpy()
        for i in range(0,len(indices),192):
            x,y=batch(indices[i:i+192])
            opt.zero_grad(set_to_none=True)
            pred=model(x)
            visible=y[:,1]
            loss=F.binary_cross_entropy_with_logits(pred[:,:4],y[:,:4],reduction='none')
            loss[:,2:4]*=1.+3.*y[:,2:4]
            l=(loss.mean((0,2))*torch.tensor([.33,1.,2.8,2.15])).sum()
            l+=.64*((pred[:,4]-y[:,4])**2*visible).sum()/visible.sum().clamp_min(1.)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            losses.append(float(l.detach()))
        sched.step()
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(x) for x,y in val])
            y=torch.cat([v for _,v in val])
            valid=y[:,0,0]>.5
            active=(pred[:,0].sigmoid().mean(1)*.4+pred[:,1].sigmoid().amax(1)*.6)>.59
            onset=(pred[:,2].argmax(1)-y[:,2].argmax(1)).abs()
            offset=(pred[:,3].argmax(1)-y[:,3].argmax(1)).abs()
            both=active&valid
            den=float(active.sum()+valid.sum())
            score=lambda x:round(float(((both&x).sum()*200.)/den),2)
            f1=score(valid);start=score(onset<=2);release=score((onset<=2)&(offset<=8))
            crit=.35*f1+.25*start+.4*release
            if crit>=best:
                model.pack(output,mean,scale);best=crit
            print('epoch',epoch+1,'loss',round(np.mean(losses),4),'pitch',f1,'start',start,'end',release,'elapsed',round(time.time()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=21);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--width',type=int,default=48)
    train(**vars(p.parse_args()))
