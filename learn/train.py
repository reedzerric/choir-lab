"""Train on random diagnostic mixtures. Requires CPU PyTorch only for training."""
import os,sys,argparse,time
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import chamber
class Net(nn.Module):
    def __init__(self,features,c,mean,inv):
        super().__init__()
        self.register_buffer('mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('inv',torch.tensor(inv,dtype=torch.float32))
        self.input=nn.Linear(features,c)
        self.dilation=[1,2,4,1]
        self.temporal=nn.ModuleList([nn.Conv1d(c,c,3,padding=d,dilation=d,padding_mode='replicate') for d in self.dilation])
        self.output=nn.Linear(c,len(chamber.CHANNELS))
    def forward(self,x):
        y=F.silu(self.input((x-self.mean)*self.inv)).transpose(1,2)
        for layer in self.temporal:
            y=.66*y+F.silu(layer(y))
        return self.output(y.transpose(1,2))
    def save(self,p,probe):
        weights={'mean':self.mean.numpy(),'inv':self.inv.numpy(),'dilation':np.array(self.dilation)}
        for name,layer in [('input',self.input),('output',self.output)]+[('c%d'%i,l) for i,l in enumerate(self.temporal)]:
            weights[name+'_w']=np.ascontiguousarray(layer.weight.detach().numpy().T)
            weights[name+'_b']=layer.bias.detach().numpy()
        with torch.no_grad():
            fx=torch.sigmoid(self(probe[:6])).numpy()
            fy=chamber.apply(probe[:6].numpy().transpose(1,0,2),weights).transpose(1,0,2)
            err=np.abs(fx-fy).max()
            if err>1.e-4:raise ValueError(('Export verification failed',err))
        tmp=p.with_suffix('.tmp.npz')
        np.savez(tmp,**weights);tmp.replace(p)
def data(files):
    x=[];y=[]
    for f in files:
        with np.load(f) as d:
            x.append(d['x']);y.append(d['y'])
    return torch.from_numpy(np.concatenate(x)),torch.from_numpy(np.concatenate(y))
def train(a):
    torch.set_num_threads(a.jobs);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    t=time.time()
    fs=sorted(a.data.glob('[0-9][0-9][0-9][0-9].npz'))
    valid=fs[:4];fs=fs[4:]
    if len(fs)<8:raise ValueError('Generate more probes')
    u,v=data(valid)
    sample,_=data(fs[:5])
    s=sample.float()
    model=Net(u.shape[-1],a.channels,s.mean((0,1)).numpy(),s.std((0,1)).clamp(min=2.).reciprocal().numpy())
    del s,sample
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.008,foreach=True)
    # A lightly weighted positive class mitigates sparse pitch and attack labels.
    weight=torch.tensor([1.75,2.6,1.4,1.55,5.,4.])
    scale=torch.tensor([1.25,.95,.9,.65,.67,.52])
    print('Shards',len(fs),'epochs',a.epochs,'torch',torch.__version__,flush=True)
    best=1.e12
    for epoch in range(a.epochs):
        model.train();rng.shuffle(fs)
        lr=.0028*(.14+.86*(.5+.5*np.cos(np.pi*epoch/a.epochs)))
        for group in opt.param_groups:group['lr']=lr
        prev=None
        for j in range(0,len(fs),6):
            x,y=data(fs[j:j+6])
            order=torch.randperm(len(x))
            for ix in order.split(a.batch):
                if len(ix)<12:continue
                g=x[ix].float();truth=y[ix].float()*.01
                opt.zero_grad(set_to_none=True)
                pred=model(g)
                loss=(F.binary_cross_entropy_with_logits(pred,truth,reduction='none',pos_weight=weight)*scale).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.2)
                opt.step()
        model.eval()
        with torch.no_grad():
            z=torch.cat([model(h.float()) for h in u.split(a.batch)])
            val=(F.binary_cross_entropy_with_logits(z,v.float()*.01,reduction='none',pos_weight=weight)*scale).mean().item()
            gt=v>=50;y=z>0
            f1=200*(gt&y).sum((0,1))/(gt.sum((0,1))+y.sum((0,1)))
            print('Epoch',epoch+1,'sec',round(time.time()-t,1),'loss',round(val,5),'F1',np.round(f1.numpy(),1),flush=True)
            if val<best:
                model.save(a.path,u)
                if epoch+1 in (1,4,8,12,16):model.save(a.path.with_name(a.path.stem+'_e'+str(epoch+1)+'.npz'),u)
                best=val
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('data',type=Path);arg.add_argument('path',type=Path)
    arg.add_argument('--epochs',default=14,type=int);arg.add_argument('--channels',default=48,type=int)
    arg.add_argument('--batch',default=192,type=int);arg.add_argument('--jobs',default=3,type=int)
    arg.add_argument('--seed',default=29433,type=int)
    train(arg.parse_args())
