"""Conditioned evidence windows. Pool within likely syllables, without
assuming that a detected speech sound always restarts an entire chord."""
from scipy.special import expit
from scipy.ndimage import maximum_filter1d as mx
import numpy as np
from section import P,clip,shift,smooth
def contrast(m):
    m=clip((m-.16)/.58)
    m=clip(m-.65*(mx(m,3,axis=1)-m))
    before=shift(m,-1)
    attack=clip((m-before-.15)/.61)
    vanish=clip((before-m-.15)/.61)
    rise=clip((attack*attack).sum(1)/1.80)
    fall=clip((vanish*vanish).sum(1)/1.80)
    level=np.sum(m,1)
    return .57*rise+.43*fall,clip((level-.70)/1.81)
def bounds(raw,net,level,d,g,*,stress=.26,motion=.19,merge=.24,levelonly=False):
    u=expit(net['choir']-.59)
    v=expit(net['stress']-1.26)
    other=clip((level['pitch']-.025)/.74)
    pitch=clip(.55*d['pitch']+.26*u+.19*other)
    trans,active=contrast(other if levelonly else pitch)
    w=clip((u-.12)/.38)**1.1
    rate=(w*clip(v/(u+.02))).sum(1)/(.15+w.sum(1))
    on=clip(.62*rate+.22*v.max(1)+.16*clip(v.sum(1)/1.67))
    burst=clip(.59*raw['choir_split']+.41*g['choir_attack'])
    val=burst*(1.-stress-motion)+stress*on+motion*trans
    # Sharpen ambiguous two-cell regions. Leave repeated attacks separable.
    third=clip((.5*(shift(val,-1)+shift(val,1))-val+.07)/.45)
    gap=clip((active-shift(active,-1)-.2)/.63)
    edge=clip(val-merge*third*val+.22*gap)
    return edge,on,trans,pitch
def velocity(x):
    a=np.maximum(x,0.)
    return np.linalg.norm(a-shift(a,-1),axis=1)
def borrow(y,edge,cut,slack,n,tail,imbalance):
    mask=expit((cut-edge)/slack)
    z=y.copy();l=r=np.ones(len(edge))
    count=np.ones_like(l)
    def expand(w):return w.reshape(w.shape+(1,)*(y.ndim-1))
    for i in range(1,n+1):
        l=l*shift(mask,1-i)*tail*(1.-imbalance)
        r=r*shift(mask,i)*tail*(1.+imbalance)
        z+=expand(l)*shift(y,-i)+expand(r)*shift(y,i)
        count=count+l+r
    return z/expand(count)
def estimate(raw,level,net,solo,d,g,lead,decoder,opt,*,
             cue=None,gate=.50,span=3,slack=.088,tail=.76,imbalance=.025,
             blend=.55,flow=.20,activity=.0,drive=.23,coherence=.0,renew=.0,
             force=.64,follow=.25,caution=.0,scale=.0,attention=.0,guide=.0,echo=None,pairs=None):
    e,on,trans,pitch=bounds(raw,net,level,d,g,**(cue or {}))
    # Collapse evidence through adjacent smooth vowel cells, before global decoding.
    def unite(a):return borrow(a,e,gate,slack,span,tail,imbalance)
    for k in ('pitch','staff','texture','share'):
        z=d[k];mix=blend if k=='pitch' else blend*.80
        d[k]=z+mix*(unite(z)-z)
    if attention:
        start=clip((e-.56)/.30)
        end=clip((shift(e,1)-.50)/.38)
        # Early consonants can mask the vowel of a rapid onset.
        d['pitch']+=attention*(start*(1.-end))[:,None]*np.maximum(0.,shift(d['pitch'],1)-d['pitch'])
    if scale:
        d['pitch']+=scale*(d['tuning']-.4)*clip((d['pitch']-.11)/.49)
    if activity:d['activity']=d['activity']+activity*(unite(d['activity'])-d['activity'])
    g['choir_attack']=clip((1-flow)*g['choir_attack']+flow*clip((e-.12)/.66))
    if pairs is not None:
        import grouping
        opt=dict(opt,chord=dict(opt['chord'],prior=grouping.Cohort(d,g,raw,net,level,**pairs)))
    choir=decoder.infer_lines(d,g,g,lead,**opt['chord'])
    cut,r=decoder.impulses(net,choir,raw,**opt['rhythm'])
    if echo:
        import transfer_aw
        _,status=transfer_aw.infer(raw,d,g,net,g,solo,choir,opt['rhythm'],opt['chord'],**echo)
        choir=status['choir']
        cut,r=decoder.impulses(net,choir,raw,**opt['rhythm'])
    previous=shift(choir,-1)
    active=choir>0;changed=(choir!=previous)&active
    ratio=changed.sum(1)/(active.sum(1)+.01)
    support=clip((r*active).sum(1)/(active.sum(1)+.01))
    if coherence:
        # Learn how tightly each neighboring pair sings together.
        rel=np.zeros_like(r)
        for j in range(4):
            for k in range(4):
                if j==k:continue
                both=active[:,j]&active[:,k]
                same=both&(choir[:,j]==choir[:,k])
                a=smooth(same*1.,4.)+.03
                w=smooth(both*1.,4.)+.22
                decision=(changed[:,k]*1.+(cut[:,k]&~changed[:,k])*.72-.39)
                rel[:,j]+=decision*a/w
        r+=coherence*np.clip(rel,-.61,.72)
    if drive or renew or guide or caution:
        incentive=clip(.42*support+.58*e)
        q=expit((e-force)/.075)
        desire=(on-.5)*renew
        advice=drive*((incentive+follow*ratio)-support)+desire+guide*(q-.42)
        weak=(mx(e,3)-e)*clip((.78-e)/.48)
        r+=(advice-caution*weak)[:,None]
    cut=(choir!=previous)|(r>=opt['rhythm'].get('start',.56))
    return choir,cut,r
