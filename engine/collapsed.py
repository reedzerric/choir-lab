"""Accompanied mono. A spatially centered peak is not evidence in this branch.
Use harmonic variation, waveform metricity and spectral identity instead.
"""
import numpy as np
from scipy.special import expit
from scipy.ndimage import maximum_filter1d as mx
from section import pool,smooth,P,clip,shift,run_path
import voices_ae
import syllable as sy
import decoder

def acoustics(pulse,model,current,tone,net,*,prior=.40,mixture=.60,noise=.24,clock=.58,gate=.45,hold=.15,
              window=.022,opacity=.28):
    g=pulse['grid']
    # Measured human-like oscillation and unstable relative harmonic amplitudes
    # vote for voice over steady keyed or plucked tones in a mono mixture.
    octaves=clip(np.sqrt(model['multiple'])*1.96)
    choir=model['choir']*.73+model['voice']*.19+octaves*.08
    voice=pool(choir,g,window)
    scale=pool(current['scale'],g,window)
    instrument=pool(model['instrument'],g,window)
    raw=pool(.40*tone['score']+.43*current['raw']+.17*current['evidence'],g,window)
    n=(1.-mixture)*raw+mixture*voice
    n+=.085*(scale-.55)
    n-=noise*clip((instrument-.32)/.50)*clip((.69-voice)/.48)
    n-=.25*(mx(n,3,axis=1)-n)
    n-=.09*clip((43-P)/5)+.21*clip((P-76)/5.)
    shared=pool(octaves,g,window)
    models=expit(net['choir']-.30)
    netlead=expit(net['staff'][:,4]-.65)
    n-=.17*netlead*(1-models)
    close=pool(model['lead'],g,window)
    lead=.28*close+.57*netlead+.15*voice
    score=voice.max(1)*.38+models.max(1)*.62
    strong=clip((score-.07)/.51)
    holdmodel=clip((np.sort(.63*models+.37*voice,axis=1)[:,-3:].mean(1)-.12)/.36)
    confidence=strong*.78+.22*holdmodel
    attenuation=clip(1.-opacity*netlead.max(1)*(1-holdmodel))
    a=attenuation*clip((1.-prior)*confidence+prior*pulse['choir'])
    a=(1.-hold)*a+hold*smooth(a,.96)
    center=voices_ae._registers(choir,clip((choir.max(1)-.12)/.48))
    act=clip((1.-gate)*a+gate*confidence)
    direct=clip((lead.max(1)-.12)/.59)
    out=dict(pitch=n,lead=lead,voice=voice,closer=netlead,activity=act,direct=direct,
        share=shared,tuning=scale,texture=np.zeros((len(a),2)),octave=shared,
        registers=center,grid=g,onset=pool(model['attack'],g,-.038))
    arrival=pool(.82*model['attack']+.18*tone['attack'],g,-.074)
    attack=clip(.69*clip((arrival-.03)/.47)+.31*clip((n-shift(n,-1)+.015)/.36))
    out['confirmation']=attack
    # Keep an independent rhythm cue when vocal and drum attack together,
    # and weaken impulses whose pitches continue unchanged.
    move=clip((sy.velocity(n)-.05)/.58)
    pressure=clip((attack*clip((n-.10)/.70)).max(1))
    stress=expit(net['stress']-1.)
    renew=clip(.42*stress.max(1)+.16*clip(stress.sum(1)/1.52)+.27*pressure+.15*move)
    cut=clip((1-clock)*pulse['choir_attack']+clock*renew)
    cut=clip(cut+.053*clip((act-shift(act,-1))/.36))
    out['choir_split']=cut
    group=dict(pulse)
    group['choir_attack']=clip(cut+.17*move)
    return out,group

def leadline(d,net,*,threshold=.47,sensitivity=.43,melody=.67,drop=.18):
    score=expit(net['staff'][:,4]-1.22)
    a=expit(net['renew'][:,4]-1.53)
    pitch=expit(net['voice']-.46)
    c=expit(net['choir']-.66)
    solo=clip((pitch*(1.-c)).max(1))
    context=clip((smooth(solo,2.5)-.15)/.44)
    likelihood=melody*score+(1-melody)*clip(pitch-.74*c)
    likelihood+=.04*(d['tuning']-.50)
    z=likelihood-threshold+drop*(context[:,None]-.4)
    z-=.28*clip((46-P)/5)+.15*clip((P-74)/4)
    emit=np.column_stack((np.zeros(len(z)),z))
    pp=np.r_[0,P]
    jump=np.abs(pp[:,None]-pp[None,:])
    cost=.145*(jump>0)+.027*np.minimum(jump,10)+.146*(jump>6)
    cost[:,0]=.24;cost[0,:]=.21;cost[0,0]=0
    cue=clip(.66*a.max(1)+.34*d['choir_split'])
    seq=pp[run_path(emit,lambda i:-cost*(1.-.78*cue[i]))]
    ii=np.arange(len(seq));tone=(seq-32).clip(0)
    retrigger=clip(.40*a[ii,tone]/(.05+score[ii,tone])+.32*d['confirmation'][ii,tone]+.28*cue)
    cuts=(seq!=shift(seq,-1))|(retrigger>=sensitivity)
    cuts[0]=True
    out=[]
    grid=d['grid'];bound=np.r_[np.flatnonzero(cuts),len(seq)]
    for i,j in zip(bound,bound[1:]):
        if seq[i] and grid[j]-grid[i]>.04:
            out.append(dict(part='V',midi=int(seq[i]),start=round(float(grid[i]),5),end=round(float(grid[j]),5)))
    return out

def infer(pulse,model,current,tone,net,features=None,solo=None,**kw):
    d,g=acoustics(pulse,model,current,tone,net,**(features or {}))
    lead=solo if isinstance(solo,list) else ([] if solo is False else leadline(d,net,**(solo or {})))
    kw.setdefault('blend',dict(weight=.72,part=.18,tempo=.53,source=.53,trust=.09))
    kw.setdefault('rhythm',dict(start=.55,individual=.18,link=.14,attack=.53))
    return decoder.decode(d,g,net,pulse,lead,**kw)
