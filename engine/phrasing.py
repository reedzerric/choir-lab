"""Multitask classification on waveform-derived subdivisions. CPU / NumPy only."""
import numpy as np
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
import chamber
def squash(x):return np.clip(np.arcsinh(x*.68),-3.8,3.8)
def embed(x,w):
    def act(x):return x*chamber.logistic(x)
    z=np.ascontiguousarray(x,dtype='f')
    layer=act(((z-w['mean'])*w['inv'])@w['input_w']+w['input_b'])
    for i,d in enumerate(w['dilation']):
        k='c'+str(i)
        m=w[k+'_w'];u=np.pad(layer,((d,d),(0,0),(0,0)),mode='edge')
        q=w[k+'_b']+u[:-2*d]@m[0]+u[d:-d]@m[1]+u[2*d:]@m[2]
        layer=act(q)+.66*layer
    logits=layer@w['output_w']+w['output_b']
    # Harmonic evidence for the first six partials plus a possible parent.
    partials=z[:,:,:-5].reshape(*z.shape[:2],16,12)
    s=partials[:,:,[0,1,2,3,4,5,10],:]
    intensity=s[:,:,:,[0,1,2,4,6,7,8]]/54.
    edge=s[:,:,:,[1,6]]/54.
    return np.concatenate((squash(logits)*.58,squash(layer)*.59,intensity.reshape(*z.shape[:2],-1),z[:,:,-5:]/54.),axis=-1)
def waveform_embeddings(x,weights):
    a=[]
    k=(len(x)+chamber.HOP-1)//chamber.HOP
    for start in range(0,k,144):
        i=max(0,start-30);j=min(k,start+174)
        z=chamber.features(x[i*chamber.HOP:j*chamber.HOP])
        a.append(embed(z,weights)[start-i:start-i+min(144,k-start)])
    return np.concatenate(a)
def encode(x,grid,weights):
    return sample_features(waveform_embeddings(x,weights),grid)
def sample_features(b,grid):
    def read(t):
        idx=(t/chamber.DT).clip(0,len(b)-1.0001)
        j=idx.astype('i')
        return b[j]+((idx-j).astype('f'))[:,None,None]*(b[j+1]-b[j])
    dur=np.diff(grid)
    x0=grid[:-1]
    left=read(x0-.020)
    early=read(x0+.32*dur)
    middle=read(x0+.60*dur)
    late=read(x0+.88*dur)
    # Represent pitch and timbre in a unit, plus the local character of onset and release.
    mean=(early+2*middle+late)*.25
    index=np.r_[0:6,62:105:7,63:105:7,111:116]
    levels=[p[:,:,index] for p in (left,early,late)]
    hint=np.broadcast_to(((dur-.16)/.08)[:,None,None],(*mean.shape[:2],1))
    f=np.concatenate([mean,*levels,hint],2)
    return np.clip(np.round(f*50.),-126,126).astype(np.int8)
def audio_features(folder,grid):
    sr,x=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    y=signal.resample_poly(x.astype('f'),chamber.FS,sr,axis=0)
    y/=np.max(abs(y))+.000001
    weights=dict(np.load(Path(chamber.__file__).with_suffix('.npz')))
    return encode(y,np.asarray(grid),weights)

def classify(features,weights=None,path=None):
    if weights is None:weights=dict(np.load(path or Path(__file__).with_suffix('.npz')))
    def act(x):return x*chamber.logistic(x)
    def apply(z,k):return z@weights[k+'w']+weights[k+'b']
    t=np.asarray(features,dtype='f')
    y=act(apply((t-weights['mean'])*weights['inv'],'in'))
    for i,(d,p) in enumerate(weights['lags']):
        ctx=np.concatenate((y.mean(1),y.max(1)),1)
        z=apply(ctx,'c%d'%i)
        a='a%d'%i;b='b%d'%i
        u,v=weights[a+'w'],weights[b+'w']
        h=y@(u[1]+v[1])+z[:,None,:]+weights[a+'b']+weights[b+'b']
        if d<len(y):
            h[d:]+=y[:-d]@u[0];h[:-d]+=y[d:]@u[2]
        h[:,p:]+=y[:,:-p]@v[0];h[:,:-p]+=y[:,p:]@v[2]
        y=.65*y+act(h)
    return apply(y,'out')

def analyze(folder,pulse,encoded=None,weights=None):
    grid=pulse['grid']
    if encoded is None:encoded=audio_features(folder,grid)
    out=classify(encoded,weights=weights)
    return dict(staff=out[:,:,:5].transpose(0,2,1),renew=out[:,:,5:10].transpose(0,2,1),
               choir=out[:,:,10],stress=out[:,:,11],voice=out[:,:,12],shared=out[:,:,13])

def paired(folder,pulse):
    """Classify the waveform with both microphone orders. Reuse the spectra."""
    sr,x=wavfile.read(Path(folder)/'choir.wav',mmap=True)
    y=signal.resample_poly(x.astype('f'),chamber.FS,sr,axis=0)
    y/=np.max(abs(y))+.000001
    k=(len(y)+chamber.HOP-1)//chamber.HOP
    weights=dict(np.load(Path(chamber.__file__).with_suffix('.npz')))
    a=[];b=[]
    for start in range(0,k,144):
        i=max(0,start-30);j=min(k,start+174)
        z=chamber.features(y[i*chamber.HOP:j*chamber.HOP])
        sl=slice(start-i,start-i+min(144,k-start))
        a.append(embed(z,weights)[sl])
        # Signed interchannel balance is the only left/right-dependent input.
        z[:,:,7:192:12]*=-1
        b.append(embed(z,weights)[sl])
    def classify_parts(parts):
        grid=sample_features(np.concatenate(parts),pulse['grid'])
        parts.clear()
        return analyze(None,pulse,encoded=grid)
    first=classify_parts(a)
    second=classify_parts(b)
    return first,{k:(first[k]+second[k])*.5 for k in first}
