"""Make training tensors, independent of candidate and evaluation data."""
from pathlib import Path
import sys,os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor as Pool
import time
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parent/'engine')]
from synth_ab import mixture
from voicing_ab import features,HOP
N=12
def sample(seed):
    sr,x,meta,tune=mixture(seed)
    rng=np.random.default_rng(seed+1_000_001)
    real=[n[0] for n in meta]
    candidates=set(real)
    # Include difficult negative examples at competing partials.
    overtone=[m+k for k in [12,19,-12,7,-7,-19,24,-24] for m in real]
    nearby=[m+k for k in [-1,1,-2,2] for m in real]
    rng.shuffle(overtone)
    rng.shuffle(nearby)
    for pool,limit in [(overtone,N-3),(nearby,N-1),(rng.permutation(np.arange(31,85)),N)]:
        for v in pool:
            if len(candidates)>=limit:break
            if v>=31 and v<=84:candidates.add(int(v))
    selected=sorted(candidates)
    t=np.arange(0,len(x)/sr,HOP)
    X=features(sr,x,t,selected,tune)
    Y=np.zeros((len(selected),len(t),5),'f')
    for pitch,a,b,pan in meta:
        i=selected.index(pitch)
        Y[i,:,0]=1
        Y[i,:,1]=np.clip(.5+np.minimum(t-a,b-t)/.040,0,1)
        Y[i,:,2]=np.exp(-.5*((t-a)/.030)**2)
        Y[i,:,3]=np.exp(-.5*((t-b)/.042)**2)
        Y[i,:,4]=pan
    return X.astype('f2'),Y.astype('f2')
def generate(root,count=3000,start=438100,jobs=2):
    root=Path(root);root.mkdir(exist_ok=False,parents=True)
    t=time.time()
    with Pool(jobs) as pool:
        pending=[]
        for i,(x,y) in enumerate(pool.map(sample,range(start,start+count),chunksize=4),1):
            if not pending:
                X=np.lib.format.open_memmap(root/'x.npy','w+',dtype=x.dtype,shape=(count*len(x),*x.shape[1:]))
                Y=np.lib.format.open_memmap(root/'y.npy','w+',dtype=y.dtype,shape=(count*len(y),*y.shape[1:]))
                pending.append(True)
            X[(i-1)*len(x):i*len(x)]=x
            Y[(i-1)*len(y):i*len(y)]=y
            if i%100==0 or i==count:
                print('%d/%d %.1fs'%(i,count,time.time()-t),flush=True)
    X.flush();Y.flush()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--count',type=int,default=3200)
    p.add_argument('--start',type=int,default=438100)
    p.add_argument('--jobs',type=int,default=2)
    generate(**vars(p.parse_args()))
