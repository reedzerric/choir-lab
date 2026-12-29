"""Frame-level polyphonic pitch model. Inference uses only NumPy.
The optional offline trainer uses random synthetic spectra, never score targets."""
from pathlib import Path
import numpy as np
PITCH=np.arange(32,85)
BINS=6
BOTTOM=12
SIZE=115*BINS
GRID=BOTTOM+np.arange(SIZE)/BINS
HZ=440*2**((GRID-69)/12)
def index():
    # Sample context on both sides of each partial and corresponding subharmonics.
    inds=[]
    for h in [1,2,3,4,5,6,7,8,9,10,1/2,1/3,1.5,2.5,3.5]:
        offsets=range(-9,10,2) if h in (1,2,3) else [-6,-3,0,3,6]
        for b in offsets:
            inds.append(np.rint((PITCH-BOTTOM+12*np.log2(h))*BINS+b).astype('i'))
    return np.clip(np.array(inds).T,0,SIZE-1)
PICKS=index()
REL=np.clip(np.arange(len(PITCH))[:,None]+np.array([-24,-19,-12,-7,-5,-4,-3,-2,-1,0,1,2,3,4,5,7,12,19,24]),0,len(PITCH))
def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-18,18)))
def run(features,path=None):
    w=np.load(path or Path(__file__).with_name('pitch_model.npz'))
    def mlp(f,p):
        for i in range(3):
            f=f @ w[p+str(i)+'w']+w[p+str(i)+'b']
            if i!=2: f=f*sigmoid(f)
        return f
    out=[]
    for lo in range(0,len(features),128):
        spec=features[lo:lo+128].astype('f')
        f=spec[:,PICKS]
        f=np.concatenate([f,np.broadcast_to((PITCH.astype('f')-58)/24,f.shape[:2])[...,None]],2)
        a=mlp(f,'a')
        z=np.concatenate([a,np.concatenate([a[:,:,:4],np.zeros((len(a),1,4),'f')],1)[:,REL].reshape(*a.shape[:2],-1)],2)
        out.append(sigmoid(mlp(z,'b')[...,0]))
    return np.concatenate(out)
