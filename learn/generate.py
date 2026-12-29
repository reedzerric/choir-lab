from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import time,sys,json
from concurrent.futures import ProcessPoolExecutor
from acoustic_probes import chord_probe,features,KEYS,FRAMES,CHANNELS
import numpy as np
def chunk(p):
    root,base,j,width,batch=p
    output=root/('%04d.npz'%j)
    if output.exists():return
    g=[];t=[]
    for i in range(batch):
        seed=base+j*batch+i;rng=np.random.default_rng(seed+501)
        x,y=chord_probe(seed)
        use=np.max(y[:,:,2],axis=0)>0
        hard=np.max(y[:,:,3],axis=0)>0
        close=np.roll(use,-1)|np.roll(use,1)|np.roll(use,12)|np.roll(use,-12)
        s=rng.uniform(size=len(KEYS))+use*2.+hard*.42+close*.29
        ind=np.argsort(-s)[:width]
        rng.shuffle(ind)
        a=features(x,KEYS[ind])
        g.append(a.transpose(1,0,2));t.append(np.rint(y[:,ind].transpose(1,0,2)*100).astype('u1'))
    tmp=output.with_suffix('.tmp.npz')
    np.savez(tmp,x=np.concatenate(g),y=np.concatenate(t));tmp.replace(output)
if __name__=='__main__':
    root=Path(sys.argv[1]);base=int(sys.argv[2]);total=int(sys.argv[3]);jobs=int(sys.argv[4])
    width=24;batch=16
    root.mkdir(parents=True,exist_ok=True)
    meta=dict(base=base,per_chunk=batch,steps=FRAMES,width=width,channels=CHANNELS)
    j=root/'meta.json'
    if j.exists():assert json.loads(j.read_text())==meta
    j.write_text(json.dumps(meta,indent=2))
    tasks=[(root,base,k,width,batch) for k in range(total//batch)]
    t=time.time()
    with ProcessPoolExecutor(jobs) as pool:
        for k,_ in enumerate(pool.map(chunk,tasks)):
            if (k+1)%16==0 or k==0 or k==len(tasks)-1:print('Synthetic waveform probes',batch*(k+1),round(time.time()-t,2),flush=True)
