"""Estimate the harmonic rhythm of accompanying voices and their audible articulations.
No notated time signature or phrase boundaries are specified.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
from scipy.signal import find_peaks
from resolve import W,read,write,clip,spans,DT
from pitch_model import PITCH
from harmony import load,occupancy
from fusion import join,weld
def pulse_log(x,beats,left,right):
    ix=np.rint((beats[:-1,None]+np.linspace(left,right,8)*np.diff(beats)[:,None])/DT).astype(int).clip(0,len(x)-1)
    return np.mean(x[ix],axis=1)
def gather(z,notes):
    t=z['beats'];starts=t[:-1];dur=np.diff(t)
    ns=occupancy(notes,t)
    act=ns.max(1)
    e=pulse_log(z['score'],t,.12,.86)
    amp=pulse_log(z['F'],t,.12,.86)
    prob=pulse_log(z['raw'],t,.18,.94)
    active=(e>.50)&(mx(e,3,axis=1)<e+.035)
    degree=gf(active.sum(1).astype(float),2)
    lower=gf(active[:,PITCH<62].sum(1).astype(float),2)
    full=(degree>2.22)&(lower>1.38)
    for a,b in spans(~full):
        if 0<a and b<len(full) and b-a<=4:full[a:b]=True
    for a,b in spans(full):
        if b-a<5:full[a:b]=False
    # Harmonic changes in different registers can give conflicting pulses.
    bass=(PITCH<=53)&(PITCH>=36);mid=(PITCH>=52)&(PITCH<=62)
    q=.54*e+.21*prob+.25*np.maximum(ns[:,0],ns[:,1])
    def diff(v):return np.abs(v-np.roll(v,1,axis=0))
    flux=diff(q)
    bh=np.minimum(2,flux[:,bass].sum(1)/1.13)
    th=np.minimum(2,flux[:,mid].sum(1)/1.13)
    rises=np.maximum(0,q-np.roll(q,1,axis=0))
    strong=np.max(rises[:,bass|mid],axis=1)
    bmove=np.maximum(0,ns[:,0]-np.roll(ns[:,0],1,axis=0)).max(1)
    tmove=np.maximum(0,ns[:,1]-np.roll(ns[:,1],1,axis=0)).max(1)
    moves=0.4*bmove+.25*tmove+.47*bh+.24*th+.28*strong
    def cue(x,width=4):
        ix=np.rint(starts*50).astype(int)[:,None]+np.arange(-width,width+1)
        return (x[ix.clip(0,len(x)-1)]*np.exp(-.5*(np.arange(-width,width+1)/(width*.78))**2)).max(1)
    broadband=cue(z['onset'])
    gl=z['wideband']
    consonant=cue(np.roll(gl[:,8],4))
    vowel=cue(gl[:,4])
    samples=np.rint(starts[:,None]/DT).astype(int)+np.arange(-5,6)
    N=len(z['power'])
    samples=samples.clip(0,N-1)
    db=np.log10(np.maximum(z['power'],1e-5))*20
    pre=pulse_log(db,t,-.62,-.24)
    post=pulse_log(db,t,.21,.66)
    deltas=post-pre
    comp=np.minimum(pre,post)[:,None]-db[samples]
    active_h=clip((np.maximum(pre,post)-np.quantile(db,.75,axis=(1,2))[samples[:,5],None,None]+8)/10)
    weights=active_h+.07
    weights[:,:,0]*=2.7
    def average(y):
        return np.sum(y*weights,axis=2)/(np.sum(weights,axis=2)+.01)
    depth=np.max((comp*weights[:,None]).sum(3)/(weights.sum(2)[:,None]+.01),axis=1)
    color=np.sqrt(average((deltas-average(deltas)[:,:,None])**2))
    trough=comp[:,:,:,0].max(1)
    h_attack=z['attack'][samples].max(1)
    pan=abs(pulse_log(z['pan'],t,-.68,-.15)-pulse_log(z['pan'],t,.17,.7))
    attack=clip((depth-.95)/5)*.32+clip((trough-1.95)/8)*.25+clip((color-2.2)/4.8)*.2+.17*h_attack+.06*clip(pan/.44)
    ac_cue=clip((vowel-4.1)/7)*.15+clip((consonant-4)/13)*.21+.24*clip(broadband/1.1)
    return locals()
def phase_model(w,k=2,stiff=1.55):
    # Viterbi over different phases with occasional phase changes to handle
    # asymmetric phrases and an inferred pulse missed by the acoustic grid.
    levels=np.arange(k)
    score=np.zeros(k)
    history=[]
    prev=np.roll(levels,1)
    delta=np.abs(levels[None,:]-(levels[:,None]+1)%k)
    cost=np.minimum(delta,k-delta)*stiff
    for x in w:
        transition=score[:,None]-cost
        ix=np.argmax(transition,axis=0)
        score=transition[ix,levels]+x*(levels==0)
        history.append(ix)
    j=int(score.argmax());out=[]
    for p in history[::-1]:
        out.append(j);j=int(p[j])
    return np.array(out[::-1])
def structure(G):
    s=G['moves'];t=G['starts']
    mask=G['full']
    norm=np.maximum(.45,gf(s,5))
    v=s/norm-1
    v[~mask]=0
    periodicity=[]
    for k in range(2,9):
        p=phase_model(v,k)
        w=np.where(p==0,1,0)
        off=1/np.sqrt(k)
        val=(v*w).sum()/max(1,mask.sum())/off
        periodicity.append(float(val))
    print('accompaniment periodicity',np.round(periodicity,3))
    k=np.argmax(periodicity)+2
    base=phase_model(v,k)
    sub=phase_model(v,2)
    strength=np.maximum(0,periodicity[k-2])
    return k,base,sub,strength
if __name__=='__main__':
    G=gather(load(),read('tenor_m'))
    k,base,sub,quality=structure(G)
    for i in np.flatnonzero(G['full']):
        chord=G['ns'][i,:2].max(0)>.54
        active=G['ns'][i-1,:2].max(0)>.54
        fst=' '.join(('%d'%m+('+' if not active[m-32] else str(min(9,int(G['attack'][i,m-32]*10))))) for m in PITCH[chord])
        print('%3d %6.2f %s%s %3d %3d %s'%(i,G['starts'][i],'|' if not base[i] else ' ','.' if not sub[i] else ' ',round(G['moves'][i]*10),round(G['ac_cue'][i]*10),fst))
