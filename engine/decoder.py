"""Constrained sequence decoding on waveform pulse subdivisions.
No written, alignment or human hints. The pitch likelihood and onset likelihood
are separate to avoid restarting a sustained inner voice for every chord change.
"""
import numpy as np
from scipy.special import expit
from scipy.ndimage import maximum_filter1d as mx
import section as se
import syllable as sy
from section import P,shift,clip,smooth

def join(raw,g,net,*,weight=.54,part=.14,prior=.33,offset=.44,stretch=.90,
         staff_bias=0.,shared=.33,storm=.14,tempo=.35,source=.35,trust=.15):
    d=raw.copy();g=g.copy()
    n=net['choir']
    v=net['staff'][:,:4]
    odds=expit((n-offset)*stretch)
    candidate=expit((v-.42)*stretch)
    multiple=expit(net['shared']-1.3)
    p=raw['pitch']
    reserve=.78*odds+.22*candidate.max(1)
    # The two likelihoods measure different things. Consensus in both helps
    # rescue a quiet pitch without treating an accompaniment as a new singer.
    c=(1-weight)*p+weight*reserve
    c+=trust*(clip((np.minimum(reserve,p)-.16)/.49)-.39)
    c+=.036*(d['tuning']-.60)
    c-=.14*clip((42-P)/5)+.22*clip((P-76)/6.)
    d['pitch']=c
    st=part*(candidate-.39+staff_bias)
    if 'staff' in raw:st=st+prior*raw['staff']
    d['staff']=st
    d['share']=clip((1-shared)*raw['share']+shared*clip(multiple*2.))
    level=clip((np.sort(odds,1)[:,-3:].mean(1)-.08)/.37)
    active=clip((odds.max(1)-.10)/.53)
    d['activity']=clip((1-source)*d['activity']+source*(.78*active+.22*level))
    d['texture']=d['texture']*(1.-storm)
    on=expit(net['stress']-1.07)
    onset=np.minimum(1.,np.sum(on,1)/1.55)
    g['choir_attack']=clip((1-tempo)*g['choir_attack']+tempo*(.56*on.max(1)+.44*onset))
    return d,g
def leader(table,grid):
    ts=(grid[1:]+grid[:-1])*.5
    result=np.zeros(len(ts),'i')
    for q in table:
        if 32<=q['midi']<=84:result[(ts>=q['start'])&(ts<q['end'])]=q['midi']
    return result
def infer_lines(d,g,pulse,lead,*,threshold=.395,motion=1.52,inertia=.77,rigidity=.064,
          complete=.28,unison=.07,broad=.18,share_bias=.06,harmony=1.28,ranges=1.,**options):
    return se.chords(d,g,lead,threshold=threshold,motion=motion,complete=complete,inertia=inertia,
                 unison=unison,rigidity=rigidity,broad=broad,share_bias=share_bias,harmony=harmony,
                 ranges=ranges,**options)
def impulses(net,track,raw,*,individual=.30,pitch_only=.50,smoothness=.42,attack=.38,link=.15,
        start=.56,compensate=.0):
    live=track>0
    role=np.arange(4)[None]
    u=np.arange(len(track))[:,None]
    previous=shift(track,-1)
    changes=(track!=previous)&live
    m=np.maximum(0,track-32)
    # Probability of new attack, conditional on this pitch being sounded.
    union=expit(net['choir'][u,m]-.58)
    call=expit(net['stress'][u,m]-1.25)
    line=expit(net['staff'][u,role,m]-1.099)
    syll=expit(net['renew'][u,role,m]-1.792)
    one=clip(syll/(line+.05))
    anypart=clip(call/(union+.05))
    specific=(1.-pitch_only)*one+pitch_only*anypart
    level=np.sum(specific*live,axis=1,keepdims=True)/np.maximum(1.,live.sum(1,keepdims=True))
    y=(1.-smoothness)*specific+smoothness*level
    base=(1-individual)*raw['choir_split'][:,None]+individual*raw['confirmation'][u,m]
    changed=clip(changes.sum(1,keepdims=True)*.40)
    final=(1.-attack)*base+attack*y+link*changed*raw['activity'][:,None]
    if compensate:
        final-=compensate*(mx(final,3,axis=0)-final)
    return (track!=previous)|(final>=start),final
def join_notes(track,begin,grid,tip=0.):
    out=[]
    for i,v in enumerate('SATB'):
        w=track[:,i];cut=np.r_[0,1+np.flatnonzero(begin[1:,i]),len(track)]
        for a,b in zip(cut,cut[1:]):
            s=max(0.,float(grid[a])+tip)
            f=min(float(grid[b])+tip,float(grid[-1]))
            if w[a] and f>s+.044:
                out.append(dict(part=v,midi=int(w[a]),start=round(s,5),end=round(f,5)))
    return out
def decode(raw,group,net,pulse,solo,*,blend=None,chord=None,rhythm=None,tip=0.,mask=1.,strategy='joint',phrases=None,level=None):
    d,g=join(raw,group,net,**(blend or {}))
    if phrases is not None:
        import phrases as ph
        d,g=ph.apply(d,raw,g,net,level,pulse,**phrases)
    lead=leader(solo,d['grid'])
    d['direct']=mask*d['direct']
    if strategy=='joint':
        choir=infer_lines(d,g,pulse,lead,**(chord or {}))
    elif strategy=='free':
        top=net['staff'][:,:4].max(2)
        notes=net['staff'][:,:4].argmax(2)+32
        choir=np.where(top>(chord or {}).get('threshold',.6),notes,0)
    else:raise ValueError(strategy)
    cut,r=impulses(net,choir,raw,**(rhythm or {}))
    main=join_notes(choir,cut,d['grid'],tip)
    allnotes=sorted(main+solo,key=lambda n:n['start'])
    return allnotes,dict(summary=dict(choir=len(main),solo=len(solo)),lead=lead.tolist(),choir=choir.tolist(),
        grid=np.round(d['grid'],5).tolist(),choir_split=np.round(r,3).tolist())
