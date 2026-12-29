"""Infer a flexible pulse from vowel changes, consonants, pitch and onset clusters.

The pulse represents the predominant short rhythmic unit, NOT a known meter.
No notation, click track, section starts, or recording timings are inputs.
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
from scipy.signal import find_peaks,correlate
from attacks_k import spectrum,global_features
P=Path(__file__).parent
FS=50
def norm(x,qs=(35,92)):
    lo,hi=np.percentile(x,qs)
    return np.clip((x-lo)/(hi-lo+1e-7),0,1.6)
def observed(z,seeds):
    f,s,n=spectrum()
    g=global_features(f,s,n)
    N=len(s)
    v=np.repeat(z['evidence'],2,axis=0)[:N]
    # Compare the stable cores of successive vowels. Each feature uses its
    # own dynamic range so a quiet passage still has influence.
    v=gf(v,2,axis=0)
    d=np.maximum(0,np.roll(v,-7,axis=0)-np.roll(v,7,axis=0))
    pitch=np.sqrt((d**2).sum(1))
    high=gf(np.maximum(g[:,8],0),1.35)
    speech=np.roll(high,4)
    num=np.zeros((N,53),float)
    for n in seeds:
        i=round(n['start']*FS)
        if 0<=i<N and 32<=n['midi']<=84:num[i,n['midi']-32]=1
    prior=gf(num.sum(1),2.5)
    # The slowly varying components have no rhythmic information.
    novelty=[]
    for x in (g[:,4],np.roll(g[:,5],3),np.roll(g[:,6],4),speech,pitch,prior):
        h=np.maximum(x-gf(x,11)*.69,0)
        h=norm(h,(15,96))
        h/=np.maximum(.62,.62+gf(h,80))
        novelty.append(h)
    novelty=np.array(novelty)
    env=np.clip((g[:,0]-np.percentile(g[:,0],85)+43)/26,0,1)
    value=env*np.average(novelty,axis=0,weights=(1.6,.7,.6,.65,1.7,1.45))
    value[:6]=value[-6:]=0
    return value,novelty,g
def base_period(v,seeds):
    # ACF + prominent IOIs from isolated and high-harmonic-change notes.
    v=v-gf(v,17)
    ac=correlate(v,v,mode='full',method='fft')[len(v)-1:]
    ac=ac/max(1e-6,ac[0])
    lags=np.arange(13,48)
    pp=gf(ac,1.35)
    # Prefer intervals seen directly over subharmonic multiples.
    temp=[(n['start'],n['end']-n['start']) for n in seeds]
    lengths=np.array([l for t,l in sorted(set(temp))])[:,None]*FS
    dif=np.exp(-.5*((lengths-lags)/(.145*lags))**2).sum(0)/(1.5+len(lengths))
    harmonic=sum(np.interp(lags*i,np.arange(len(pp)),pp)/i for i in range(1,5))
    merit=.62*harmonic+.8*dif-.09*(np.log(lags/26)**2)
    lag=lags[merit.argmax()]
    print('cadence candidates in seconds',[(round(a/FS,2),round(b,3)) for a,b in zip(lags.tolist(),merit.tolist()) if b>=merit.max()-.012])
    return lag
def dp(v,period,k=1.):
    # Tempo is a hidden state, with a penalty for rapid change. A centering
    # term prevents the dynamic program inventing beats in a long hold.
    d=np.arange(max(9,round(period*.62)),min(75,round(period*1.64))+1)
    T=len(v);states=len(d);idx=np.arange(states)
    val=gf(v,1.4)
    normal=np.maximum(.32,gf(val,80)*1.7)
    val=(val-gf(val,15))/normal
    val=val-.19
    prior=.24*(np.log(d/period)/.29)**2
    shift=np.log(d[:,None]/d)
    penalty=k*np.minimum(.21*(shift/.066)**2,2.1+np.abs(shift)*1.85)
    table=np.full((T,states),-1e9)
    ptr=np.zeros((T,states),np.int16)
    for t in range(T):
        if t<period:
            table[t]=val[t]-prior
        else:
            q=table[t-d]-penalty
            move=q.argmax(1)
            table[t]=q[idx,move]+val[t]-prior
            ptr[t]=move
    j=np.argmax(table[-period:])
    i=T-period+j//states;r=j%states
    beat=[]
    while i>=0:
        beat.append(i)
        if i<period:break
        i,r=i-d[r],ptr[i,r]
    return np.array(beat[::-1])
def infer(z,notes):
    v,features,g=observed(z,notes)
    p=base_period(v,notes)
    ticks=dp(v,p)
    # Remove edge ticks in sustained silence while retaining a small margin.
    lo=min(n['start'] for n in notes)-1 if notes else 0
    hi=max(n['end'] for n in notes)+1 if notes else len(v)/FS
    result=ticks/FS
    out=result[(result>=lo)&(result<=hi)]
    if len(out)<2:out=result
    return out,v,features,g
if __name__=='__main__':
    z=np.load(P/'evidence.npz')
    notes=json.loads((P/'voice_g.json').read_text())
    ticks,v,features,g=infer(z,notes)
    print('pulse',len(ticks),'duration',np.round(np.percentile(np.diff(ticks),[0,10,50,90,100]),3))
    np.save(P/'pulse.npy',ticks)
    np.savez_compressed(P/'pulse_data.npz',beats=ticks,onset=v,novelty=features,wideband=g)
    (P/'pulse.json').write_text(json.dumps(ticks.tolist()))
