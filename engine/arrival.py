"""Measure vowel arrival separately from the onset of excitation.

For singing, a noisy consonant, the start of periodic vibration, and a
developed vowel can arrive at different instants. Infer a collective attack
from several rising harmonics without counting the same unison twice.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
import pulse_v as pt
from resolve import W,read,write,clip

def pickup(notes,folder,o,beats,fractions,bank_time=None):
    p=np.unique([n['midi'] for n in notes])
    bank,duration=pt._comb(folder,p) if bank_time is None else bank_time
    ks=np.array([int(np.searchsorted(p,n['midi'])) for n in notes])
    beat=float(np.median(np.diff(beats)))
    r=round(100*np.clip(.38*beat,.085,.34))
    offsets=np.arange(-r,r+1)
    c=o['center']
    idx=np.rint(100*c[:,None]).astype(int)+offsets
    ix=idx.clip(0,len(bank)-1)
    a=bank[ix,ks[:,None]]
    s=np.sqrt(a+1e-14)
    # Establish attack levels from robust estimates on adjacent vowels.
    first=(offsets>=-r)&(offsets<-.32*r)
    final=(offsets>.21*r)&(offsets<=r)
    before=np.quantile(s[:,first],.33,axis=1)
    after=np.quantile(s[:,final],.79,axis=1)
    contrast=clip((after-before)/(after+before+1e-7))
    scale=clip(after/(np.max(after,axis=1,keepdims=True)+.001)*3)
    root=clip((np.log10((after+.0001)/(before+.0001))-.08)*2)
    weights=contrast*scale*root/np.arange(1,a.shape[2]+1)**.48
    weights[:,0]*=1.20
    confidence=clip(weights.sum(1)/1.22)*o['strength']
    weights/=np.maximum(1.e-5,weights.sum(1)[:,None])
    rise=clip((s-before[:,None])/np.maximum(1.e-4,after-before)[:,None])
    curve=np.sum(rise*weights[:,None],axis=2)
    curve=gf(curve,1.15,axis=1)
    delta=np.maximum(0,np.gradient(curve,axis=1))
    steep=clip(np.max(delta,axis=1)*16)
    conf=confidence*steep
    estimate=[]
    for frac in fractions:
        score=np.exp(-.5*((curve-frac)/.13)**2)*delta
        score*=np.exp(-.5*(offsets/(r*.643))**2)[None,:]
        displacement=offsets[score.argmax(1)]/100
        conf0=conf*(score.max(1)>.001)
        estimate.append((c+displacement,conf0,displacement))
    return estimate

def location(notes,times,strength,rise,conf,delta,beats):
    # Express local timing in seconds. Learn the phase between attack
    # cues and vowel body from every clearly voiced transition nearby.
    unique=np.unique([(n['midi'],times[i]) for i,n in enumerate(notes)],axis=0,return_index=True)[1]
    t0=times[unique];v0=conf[unique]
    S=gf(np.bincount(np.rint(t0*10).astype(int),weights=v0,minlength=round(max(t0)*10)+2),37.)
    D=gf(np.bincount(np.rint(t0*10).astype(int),weights=v0*delta[unique],minlength=len(S)),37.)
    avg=np.average(delta[unique],weights=v0+1.e-5)
    drift=(D+.004*avg)/(S+.004)
    phase=np.interp(times,np.arange(len(S))*.10,drift)
    anchor=times+phase
    keys=np.unique(times)
    result=anchor.copy()
    for t in keys:
        group=np.flatnonzero(np.abs(times-t)<1.e-5)
        weights=conf[group]
        offsets=rise[group]-anchor[group]
        move=np.sum(weights*np.clip(offsets,-.10,.10))/(1.25+weights.sum())
        result[group]+=move
    return anchor,result,float(np.median(phase))
def candidates(notes,folder=W,fractions=(.50,.68,.85),modes=('vowel','shared','metric')):
    beats=np.load(folder/'pulse.npy')
    tb=pt._comb(folder,np.unique([n['midi'] for n in notes]))
    o=pt._observations(notes,folder,beats,tb);ticks=pt._track(o['field'],beats)
    if len(ticks)<2:ticks=beats
    attacks=pickup(notes,folder,o,beats,fractions,tb)
    for mode in modes:
        times,strength=pt._align(notes,o,ticks,mode)
        for alpha,(rise,conf,d) in zip(fractions,attacks):
            anchor,target,phase=location(notes,times,strength,rise,conf,d,beats)
            for kind,here in [('group',anchor),('local',target)]:
                out=pt._project(notes,here,strength,o,ticks)
                report=pt._report(notes,out,o,ticks,mode)
                report.update(fraction=alpha,clock=kind,median_phase_ms=round(phase*1000,1))
                yield out,report
def adjust(notes,folder,alpha=.68,mode='shared',kind='local'):
    return next((out,r) for out,r in candidates(notes,folder,[alpha],[mode]) if r['clock']==kind)
if __name__=='__main__':
    n=read('legato')
    for out,r in candidates(n,fractions=(.55,.74,.88)):
        key='on_'+r['mode'][0]+str(round(100*r['fraction']))+r['clock'][0]
        write(key,out)
        if key.startswith('on_s'):print(key,r['median_phase_ms'],r['shift_ms'])
