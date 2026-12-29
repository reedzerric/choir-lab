import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import time,json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from examples import make,UNITS
import phrasing as enc
import chamber
def shard(args):
    folder,base,j,count=args
    f=folder/('%05d.npz'%j)
    if f.exists():return
    weights=dict(np.load(Path(chamber.__file__).with_suffix('.npz')))
    X=[];Y=[]
    for k in range(count):
        seed=base+j*count+k
        a,g,y=make(seed)
        X.append(enc.encode(a,g,weights))
        Y.append(y)
    h=f.with_suffix('.tmp.npz')
    np.savez(h,x=np.stack(X),y=np.stack(Y));h.replace(f)
if __name__=='__main__':
    p=Path(sys.argv[1]);base=int(sys.argv[2]);n=int(sys.argv[3]);jobs=int(sys.argv[4])
    p.mkdir(exist_ok=True,parents=True)
    count=24
    spec=dict(base=base,batch=count,units=UNITS)
    f=p/'probes.json'
    if f.exists():assert json.loads(f.read_text())==spec
    f.write_text(json.dumps(spec))
    start=time.time()
    with ProcessPoolExecutor(jobs) as pool:
        for j,_ in enumerate(pool.map(shard,[(p,base,k,count) for k in range(n//count)])):
            if j%16==0 or (j+1)*count==n:print('Examples',count*(j+1),'seconds',round(time.time()-start,1),flush=True)
