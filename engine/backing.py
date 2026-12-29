"""Follow repeated harmonic motion in the lower registers.

A decoding state contains up to two bass pitches and two tenor pitches.
Spacing, coherent starts and independent fundamental evidence contribute
to the fit. The upper lines are not synthesized from these chords.
"""
from pattern import gather,structure,pulse_log
from harmony import occupancy,voice_motion,load
from resolve import read,write,clip,spans,DT
from pitch_model import PITCH
from fusion import join,weld
import numpy as np,itertools,math
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx

def model(notes,z):
    g=gather(z,notes)
    k,phase,_,strength=structure(g)
    pre=occupancy(read('octave_j'),g['t'])
    origin=occupancy(read('voice_g'),g['t'])
    ns=g['ns']
    def core(key):return pulse_log(z[key],g['t'],.18,.88)
    e=g['e'];fund=core('fundamental');snr=core('snr')
    raw=g['prob'];scale=core('scale');F=g['amp']
    # Strong low peaks may have few visible partials and be too quiet to
    # appear in the initial salience map. Use absolute and relative power.
    independent=clip(.50+.36*np.log2((F+.001)/.024))*clip((snr-1.25)/3)
    high=ns[:,2:].max(1)
    prior=ns[:,:2].max(1)
    vote=.53*prior+.33*pre[:,:2].max(1)+.14*origin[:,:2].max(1)
    level=.33*e+.29*raw+.145*fund+.235*vote
    bonus=.125*clip((51-PITCH)/6)*clip(raw/.36)*clip((F-.004)/.011)*clip((snr-1)/3)
    bonus+=.04*independent
    weak=clip((.17-raw)/.17)
    rank=level+bonus-.29*(1-scale)**2-.13*weak-.23*high*(1-prior*.62)
    rank-=.56*clip(mx(rank,3,axis=1)-rank-.18)
    rank-=.25*clip((.019-F)/.019)*clip((PITCH-46)/5)
    rank+=.04*vote
    rank+=.23*clip(np.minimum(np.roll(rank,1,0),np.roll(rank,-1,0))-rank)
    tempos=g['full'].copy()
    for a,b in spans(tempos):
        if b-a<max(k*3,8) or np.mean(prior[a:b].sum(1))<1.65:tempos[a:b]=False
    # If there is no repeated harmonic pattern we do not impose one.
    if not .205<strength or k>6:tempos[:]=False
    return {**g,'k':k,'phase':phase,'strength':strength,'tempo':tempos,'pre':pre,'origin':origin,
            'rank':rank,'vote':vote,'high':high,'scale':scale}

def boundaries(g,left,right):
    # A strong independent off-beat onset can divide a longer chord.
    k=g['k'];p=g['phase'];w=g['moves'];X=g['ns']
    out=[]
    for j in range(left,right):
        if p[j]==0 or p[j]==k//2 or j==left:out.append(j)
        elif w[j]>1.44 and w[j]>.9*max(w[j-1],w[min(len(w)-1,j+1)]):out.append(j)
    out.append(right)
    return out
def states(g,a,b,cut=.39):
    # Enumerate vertically ordered chord options independently of the prior
    # assignment. Sustained second bass fundamentals are favored if local
    # density permits two independent sources.
    rank=g['rank'][a:b].mean(0)
    ns=g['ns'][a:b,:2].mean(0)
    old=g['pre'][a:b,:2].mean(0)
    count=g['lower'][a:b].mean()
    likely=rank>cut-.17
    ids=np.flatnonzero(likely&(PITCH<=65)&(PITCH>=35))
    if len(ids)>9:ids=np.sort(ids[rank[ids].argsort()[-9:]])
    value=(rank-cut)*3.5
    opts=[]
    for n in range(min(4,len(ids))+1):
        for combo in itertools.combinations(ids,n):
            pitches=tuple(int(PITCH[i]) for i in combo)
            val=sum(value[i] for i in combo)
            val-=sum(.54 if q-p==1 else .13 if q-p==2 else 0 for p,q in zip(pitches,pitches[1:]))
            for B in range(max(0,n-2),min(n,2)+1):
                bass=pitches[:B];ten=pitches[B:]
                if bass and bass[-1]>59 or ten and ten[0]<46:continue
                sc=val-.52*(not B)-.41*(B==n)
                if B==2:sc-=.125*max(0,4-(bass[1]-bass[0]))+.055*max(0,bass[1]-bass[0]-12)
                if len(ten)==2:sc-=.085*max(0,ten[1]-ten[0]-7)
                for idx,(m,j) in enumerate(zip(pitches,combo)):
                    f=0 if idx<B else 1
                    x=(46.5 if f==0 else 56.8)
                    sc+=.20*ns[f,j]+.075*old[f,j]-.006*(m-x)**2
                    if f==0:sc-=.2*max(0,m-54)
                    if f==1:sc-=.15*max(0,51-m)
                opts.append((float(sc),bass,ten))
    return sorted(opts,reverse=True)[:32]
def find_shape(g,left,right,cut=.39,weight=1.):
    cuts=boundaries(g,left,right)
    beam=[(0.,(),(),None)]
    for a,b in zip(cuts,cuts[1:]):
        nxt=[]
        phase=g['phase'][a]
        strength=min(1.,g['moves'][a]/1.65)
        rare=1. if phase==0 else (1.55 if phase==g['k']//2 else 1.9)
        smooth=weight*(.79-.35*strength)*rare
        for prior,B,T in states(g,a,b,cut):
            vals=[q-smooth*(voice_motion(x,B)+voice_motion(y,T)) for q,x,y,h in beam]
            best=np.argmax(vals)
            nxt.append((vals[best]+prior*math.sqrt(b-a),B,T,((a,b,B,T),beam[best][-1])))
        beam=sorted(nxt,reverse=True,key=lambda n:n[0])[:23]
    path=beam[0][-1];ch=[]
    while path:
        node,path=path
        ch.append(node)
    ch.reverse()
    return ch
def onsets(g,chord,subdivide='meter'):
    t=g['t'];k=g['k']
    records=[];live={};index={}
    for i,(a,b,B,T) in enumerate(chord):
        present=[(p,m) for p,notes in zip('BT',(B,T)) for m in notes]
        w=g['moves'][a]
        movement=len([m for m in present if m not in live])
        cycle=g['phase'][a]==0
        half=g['phase'][a]==k//2
        next_live={}
        for p,m in present:
            prior=live.get((p,m))
            divide=False
            if prior:
                duration=a-index[(p,m)]
                att=g['attack'][a,m-32]
                cue=g['ac_cue'][a]
                if subdivide=='meter':divide=cycle and (movement>=1 or w>.72 or att>.24)
                elif subdivide=='regular':divide=cycle
                elif subdivide=='half':divide=cycle or half
                elif subdivide=='sound':divide=(movement>=1 or att>.32) and (cycle or w>1.18)
                elif subdivide=='free':divide=False
                if subdivide not in ('regular','half','free'):
                    divide|=att>.37 and w>.88 and cue>.11 and duration>=2
                # Reject tiny trailing fragments from offbeat releases.
                if duration==1 and b-a==1 and not movement:divide=False
            if divide or not prior:
                n=dict(part=p,midi=m,start=float(t[a]),end=float(t[b]))
                records.append(n)
                index[(p,m)]=a
            else:
                n=prior;n['end']=float(t[b])
            next_live[(p,m)]=n
        live=next_live
    return records
def splice(notes,add,lo,hi,parts=('B','T')):
    out=[]
    for n in notes:
        if n['part'] not in parts or n['end']<=lo or n['start']>=hi:out.append(n)
        else:
            if n['start']<lo-.16:out.append(dict(n,end=lo))
            if n['end']>hi+.16:out.append(dict(n,start=hi))
    return sorted(out+[n for n in add if n['part'] in parts],key=lambda n:n['start'])
def apply(notes,g,mode='meter',cut=.39,weight=1.,parts=('B','T')):
    out=notes
    for left,right in spans(g['tempo']):
        shape=find_shape(g,left,right,cut,weight)
        add=onsets(g,shape,mode)
        out=splice(out,add,float(g['t'][left]),float(g['t'][right]),parts)
    return out
if __name__=='__main__':
    notes=read('t5')
    g=model(notes,load())
    for mode in ['meter','regular','half','sound','free']:
        out=apply(notes,g,mode)
        write('backing_'+mode,out)
        print(mode,{p:len([x for x in out if x['part']==p]) for p in ['S','S2','A','T','B']})
