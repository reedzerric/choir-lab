"""Audio-only evidence for disputed pitches. No key, timing, or notes supplied."""
from pathlib import Path
import numpy as np,json
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,binary_closing,binary_opening
from pitch_model import run,PITCH,BOTTOM,BINS
from pitch_infer import DT
W=Path(__file__).parent
def read(k):return json.loads((W/(k+'.json')).read_text(encoding='utf-8-sig'))
def write(k,a):(W/(k+'.json')).write_text(json.dumps(a,allow_nan=False))
def segment(n):
    i=max(0,round(n['start']/DT));return slice(i,max(i+1,round(n['end']/DT)))
def overlap(a,b):return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
def clip(v):return np.clip(v,0.,1.)
def spans(mask):return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def smooth(v,s=.08):return gaussian_filter1d(v,s/DT,axis=0,mode='nearest')
def scale_likelihood(energy):
    # Soft mixture over all major / relative minor scales; local changes allowed.
    chroma=energy@np.eye(12)[PITCH%12]
    windows=smooth(chroma,7.)+.18*np.mean(chroma,axis=0)
    mask=np.array([np.roll([1,0,1,0,1,1,0,1,0,1,0,1],i) for i in range(12)])
    weights=windows/(.001+windows.sum(axis=1,keepdims=True))@mask.T
    weights=np.exp((weights-weights.max(1,keepdims=True))*36)
    return ((weights/weights.sum(1,keepdims=True))@mask)[:,PITCH%12]
def observe():
    pack=np.load(W/'post.npz')
    narrow=pack['prob']
    spec=pack['spec'];power=pack['level']
    broad=run(spec,W/'wide.npz')*clip(power[:,None])
    p=(broad*.68+narrow*.32).astype('f')
    # Salience of each semitone versus competing semitones and local noise.
    ind=(PITCH-BOTTOM)*BINS
    side=spec[:,ind[:,None]+np.arange(-6,7)]
    foundation=side[:,:,4:9].max(2)
    contrast=foundation-(side[:,:,:3].mean(2)+side[:,:,10:].mean(2))*.5
    peak=clip((foundation+.65)/1.35)
    contrast=clip((contrast+.05)/.58)
    ridge=peak*.55+contrast*.45
    smooth_p=smooth(p)
    scale=scale_likelihood(smooth_p**2*ridge)
    harmonic=clip(.68*p+.32*ridge)
    # Keep semitone clashes when both peaks have their own spectral support.
    rival=maximum_filter1d(harmonic,3,axis=1)
    competition=clip(rival-harmonic)
    evidence=smooth(.68*p+.32*ridge-.47*competition)+.23*(scale-.55)
    evidence=clip(evidence)*clip(power[:,None])
    np.savez_compressed(W/'evidence.npz',raw=p,peak=peak,contrast=contrast,scale=scale,
                        evidence=evidence,shift=pack['shift'],level=power,broad=broad)
if __name__=='__main__':observe()
