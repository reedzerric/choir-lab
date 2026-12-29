"""Pitch-context temporal model. Uses only simulator outputs."""
import sys,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
LAGS=[(1,1),(1,12),(2,1),(1,7),(1,3)]
class Group(nn.Module):
    def __init__(self,C,stride):
        super().__init__()
        t,p=stride
        self.a=nn.Conv2d(C,C,(3,1),dilation=(t,1),padding=(t,0))
        self.b=nn.Conv2d(C,C,(1,3),dilation=(1,p),padding=(0,p))
        self.context=nn.Linear(C*2,C)
    def forward(self,y):
        a=self.a(y);b=self.b(y)
        base=torch.cat((y.mean(-1),torch.amax(y,-1)),1)
        z=self.context(base.transpose(1,2)).transpose(1,2)[:,:,:,None]
        return .65*y+F.silu(a+b+z)
class Clean(nn.Module):
    def __init__(self,h,C,mean,inv):
        super().__init__()
        self.register_buffer('mean',mean);self.register_buffer('inv',inv)
        self.inp=nn.Linear(h,C)
        self.blocks=nn.ModuleList(Group(C,s) for s in LAGS)
        self.decoder=nn.Linear(C,14)
    def forward(self,x):
        u=(x-self.mean)*self.inv
        y=F.silu(self.inp(u))
        if self.training:y=F.dropout(y,.07)
        y=y.permute(0,3,1,2)
        for block in self.blocks:y=block(y)
        return self.decoder(y.permute(0,2,3,1))
    def save(self,target,sample=None):
        a={'mean':self.mean.numpy(),'inv':self.inv.numpy(),'lags':np.array(LAGS)}
        def write(prefix,L):
            w=L.weight.detach().numpy()
            if w.ndim==4:w=w.reshape(w.shape[0],w.shape[1],3)
            a[prefix+'w']=np.ascontiguousarray(w.T)
            a[prefix+'b']=L.bias.detach().numpy()
        write('in',self.inp);write('out',self.decoder)
        for j,block in enumerate(self.blocks):
            write('a%d'%j,block.a);write('b%d'%j,block.b);write('c%d'%j,block.context)
        if sample is not None:
            sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'learn'))
            from phrasing import classify
            assert np.max(abs(classify(sample.numpy(),a)-self(sample[None].float())[0].numpy()))<.001
        tmp=target.with_suffix('.tmp.npz');np.savez(tmp,**a);tmp.replace(target)
def load(paths):
    x=[];y=[]
    for f in paths:
        with np.load(f) as d:x.append(d['x']);y.append(d['y'])
    return torch.from_numpy(np.concatenate(x)),torch.from_numpy(np.concatenate(y))
def target(y):
    g=y.float()
    voices=(g[:,:,:,:4].sum(-1,keepdims=True))
    group=(voices>0).float();signal=(g[:,:,:,:5].sum(-1,keepdims=True)>0).float()
    stress=(g[:,:,:,5:9].sum(-1,keepdims=True)>0).float()
    return torch.cat((g,group,stress,signal,(voices>1).float()),-1)
def loss(z,y):
    w=torch.tensor([3,3,3,3,5,6,6,6,6,8,1.8,3.5,1.6,6.])
    importance=torch.tensor([1,1,1,1,.90,.66,.66,.66,.66,.58,1.27,.81,1.07,.65])
    e=(F.binary_cross_entropy_with_logits(z,y,reduction='none',pos_weight=w)*importance).mean()
    logits=z[...,:5]
    silent=torch.zeros_like(logits[:,:,:1])
    truth=y[...,:5]
    blank=1.-truth.sum(2,keepdim=True).clamp(0.,1.)
    focus=-(F.log_softmax(torch.cat([logits,silent],2),2)*torch.cat([truth,blank],2)).sum(2).mean()
    return e+.024*focus
def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.jobs);torch.set_num_interop_threads(1)
    gen=np.random.default_rng(a.seed)
    files=sorted(a.folder.glob('[0-9][0-9][0-9][0-9][0-9].npz'))
    assert len(files)>=12,len(files)
    x,y=load(files[:4]);test=target(y)
    training=files[4:]
    t=time.time();base,_=load(files[4:8])
    std,mean=torch.std_mean(base.float(),(0,1,2))
    model=Clean(mean.shape[0],a.width,mean,std.clamp_min(3.).reciprocal())
    model=model.to(memory_format=torch.channels_last)
    optim=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.018,foreach=True)
    print('C',a.width,'files',len(training),'epochs',a.epochs,'torch',torch.__version__,flush=True)
    maxval=1e6
    for epoch in range(a.epochs):
        model.train()
        gen.shuffle(training)
        lr=.0018*(.12+.88*(.5+.5*np.cos(np.pi*epoch/a.epochs)))
        for g in optim.param_groups:g['lr']=lr
        for i in range(0,len(training),5):
            X,Y=load(training[i:i+5]);truth=target(Y)
            order=torch.randperm(len(X))
            for sample in order.split(a.batch):
                if len(sample)<4:continue
                optim.zero_grad(set_to_none=True)
                z=model(X[sample].float())
                error=loss(z,truth[sample])
                if not torch.isfinite(error):raise FloatingPointError('network overflow')
                error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.3)
                optim.step()
        model.eval()
        with torch.no_grad():
            z=torch.cat([model(t.float()) for t in x.split(a.batch)])
            L=float(loss(z,test))
            positive=z>0;real=test>.5
            f1=200*(positive&real).sum((0,1,2))/(positive.sum((0,1,2))+real.sum((0,1,2))).clamp_min(1)
            print('Epoch %2d %6.1fs error %.5f'%(epoch+1,time.time()-t,L),
                  'F1',' '.join('%.1f'%x for x in f1.numpy()),flush=True)
            if L<maxval:
                model.save(a.output,x[0])
                if epoch in (0,3,7,11):model.save(a.output.with_name(a.output.stem+'_e'+str(epoch+1)+'.npz'))
                maxval=L
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--batch',type=int,default=20);parser.add_argument('--width',type=int,default=48)
    parser.add_argument('--seed',type=int,default=16361);parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--epochs',type=int,default=16)
    run(parser.parse_args())
