"""Route detached chords separately from legato singing.

Acoustic stationarity is measured before results can replace the continuous
notes. New or missing pitches are considered against two independently
trained models and harmonic support for a sustained chord.
"""
from pathlib import Path
import numpy as np
import sonority_s as son
from vertical import bouts
from pitch_model import run
from resolve import W
from scipy.io import wavfile

def route(path,continuous,z,mode='pool'):
    sr,x=son._read(path)
    intervals=son._gate(sr,x)
    d=[b-a for a,b in intervals]
    if not d or np.percentile(d,80)>6 or np.median(d)<.46 or sum(d)<len(x)/sr*.12:
        return continuous,dict(mode='connected')
    stats=son.sonority_profile(path)
    good=[u['tonal'] and u['stability']>=.84 for u in stats]
    if np.mean(good)<.55:return continuous,dict(mode='connected',reason='moving tones')
    if 'sustain' not in z:
        with np.load(W/'post.npz') as h:z['sustain']=run(h['spec'],W/'sustain.npz')
    groups=[];frame=np.arange(len(z['raw']))*.04
    rejected=[];alt=[]
    for i,((a,b),ok) in enumerate(zip(intervals,good)):
        if not ok:
            groups.append([])
            for n in continuous:
                lo=max(n['start'],a);hi=min(n['end'],b)
                if hi-lo>.14:rejected.append(dict(n,start=round(float(lo),4),end=round(float(hi),4)))
            continue
        s=son._spectrum(sr,x,a,b)
        feature=son._evidence(s)
        calibrated=son._calibrate(s,feature)
        k=(frame>a+.075)&(frame<b-.075)
        strong=list(map(int,son._pick(s)))
        if k.sum()<3: groups.append([]);continue
        hold=z['sustain'][k]
        level=.56*hold.mean(0)+.29*np.quantile(hold,.85,axis=0)+.15*z['raw'][k].mean(0)
        votes=np.r_[0,level]
        joint=.56*calibrated+.44*votes
        credible=(feature[:,0]>.028)&(feature[:,2]>.035)&(feature[:,20]>-.86)
        agreed=(joint>.51)&credible
        chosen=np.flatnonzero(agreed | ((votes>.78)&credible) | ((calibrated>.86)&credible))
        chosen=son._NOTES[np.sort(chosen[np.argsort(-joint[chosen])[:8]])].tolist()
        if mode=='single':chosen=strong
        if mode=='union':
            chosen=sorted(set(chosen+strong))[:8]
        alt.append(dict(pulses=[float(a),float(b)],chord=strong,fused=chosen))
        groups.append(son._tracks(sr,x,s,chosen))
    out=son._events(groups)+rejected
    out=sorted(out,key=lambda n:n['start'])
    return out,dict(mode='separated',gates=stats,votes=alt)
