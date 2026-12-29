"""Compare candidate harmonies under recurring audio-detected melodies.

Try (i) a coupled lower line including unisons, (ii) free pitches between
two established lower voices and the exposed upper line. All note boundaries
and phrase anchors come from the recording.
"""
import numpy as np
import math
from resolve import W,read,write,spans,segment,overlap,clip
from harmony import occupancy
from backing import splice
from pitch_model import PITCH
from fusion import weld
def hypotheses(trace,notes):
    # Isolated, coupled and delayed melodic phrases have different priors.
    anchors=trace['repetitions']
    for h in anchors:
        if h['delay_seconds']>0:continue
        support=[n for n in trace['notes'] if n['origin']=='motif']
        if not support:continue
        a=h['start']
        b=max(n['end'] for n in support)
        stops=[x['start'] for x in anchors if x['start']>a+.25]
        if stops:b=min(b,min(stops))
        leading=[x for x in notes if x['part']=='S' and a-.25<=x['start']<=b-.08]
        if len(leading)<6:continue
        yield leading
def field(z,lead,notes,mode='joint'):
    # Prefer the core of the vowel when considering alternate harmonies.
    x=occupancy(notes,np.array([n['start'] for n in lead]+[lead[-1]['end']]))
    source=occupancy(read('voice_g'),np.array([n['start'] for n in lead]+[lead[-1]['end']]))
    val=[];detail=[]
    for i,n in enumerate(lead):
        t=n['start'];b=n['end'];m=n['midi']
        sl=slice(round((t+min(.11,(b-t)*.25))/.04),round((b-.02)/.04))
        h,amp,raw,score,pan,scale=[z[k][sl].mean(0) for k in ['evidence','F','raw','score','pan','scale']]
        sound=.34*h+.38*score+.28*raw
        noteset=[n['midi']]
        low=x[i,1]+x[i,0]
        prior=x[i,2]+x[i,3]
        diff=m-PITCH
        steps=np.array([.17,-.6,-.09,.41,.40,.08,-.43,.15,.27,.22,.03,-.28,.04])
        d=np.where((diff>=0)&(diff<len(steps)),steps[diff.clip(0,len(steps)-1)],-.42)
        tone=.27*clip(amp/.23)+.19*pan+.25*scale
        weight=2.06*sound+tone+.56*prior+.19*source[i,2]+d-.53*clip(low)
        weight-=.018*(PITCH-64.)**2+.29*clip((.1-amp)/.085)
        # Reconsider unison only in the overlap of the two registers.
        uni=1.75+.30*np.clip(pan[m-32],-.9,.8)-.041*max(0.,m-67)**2-.023*max(0,59-m)**2
        weight[m-32]=uni
        weight[(PITCH<54)|(PITCH>74)|(PITCH>m)]=-100.
        weight[(sound<.16)&(diff>0)]-=.55
        if mode=='parallel':
            weight+=.4*d
            weight[m-32]+=.17
        if mode=='distinct':
            weight[m-32]-=.38
            weight+=.41*prior-.2*clip(low)
        if mode=='unison':
            weight[m-32]+=.88
        val.append(np.r_[1.05,weight])
        detail.append(sound)
    return np.array(val),np.array(detail)
def dp(lead,V,mode):
    pitches=np.r_[0,PITCH]
    last=np.zeros(len(pitches))
    diff=pitches[None,:]-pitches[:,None]
    act=np.abs(diff)
    cost=.115*np.minimum(10,act)+.08*np.maximum(0,act-6)
    cost[:,0]=cost[0,:]=.31
    cost[0,0]=.0
    trace=[]
    for i,n in enumerate(lead):
        motion=0 if i==0 else n['midi']-lead[i-1]['midi']
        agreement=.23*(np.sign(diff)==np.sign(motion))+.16*(np.abs(diff-motion)<=1)
        if mode=='parallel':agreement*=1.64
        if mode=='distinct':agreement*=.47
        if motion==0:agreement*=.7
        if i==0:agreement*=0
        agreement[:,0]=agreement[0,:]=0.
        gains=last[:,None]-cost+agreement
        trace.append(np.argmax(gains,axis=0))
        last=gains.max(0)+V[i]*np.clip((n['end']-n['start'])**.31,.78,1.35)
    path=[];j=np.argmax(last)
    for q in trace[::-1]:
        path.append(int(pitches[j]));j=q[j]
    return path[::-1]
def estimate(notes,z,mode='joint',preserve='replace'):
    result=notes
    trace=read('upper_i_trace')
    log=[]
    for lead in hypotheses(trace,notes):
        V,obs=field(z,lead,notes,mode)
        path=dp(lead,V,mode)
        add=[]
        for j,(n,m) in enumerate(zip(lead,path)):
            if m==0:continue
            if obs[j,m-32]<.16 and m!=n['midi']:continue
            v=dict(n,midi=m,part='A')
            add.append(v)
            log.append(dict(v,lead=n['midi'],support=round(float(obs[j,m-32]),3)))
        orig=[n for n in result if n['part']=='A']
        lo=lead[0]['start'];hi=lead[-1]['end']
        if preserve=='distinct':
            for x in orig:
                if x['start']<lo or x['end']>hi:continue
                if any((p['midi']==x['midi'] or p['midi']<x['midi']) and overlap(x,p)>.09 for p in add):continue
                if any(p['midi']==x['midi'] and p['part']=='T' and overlap(x,p)>.1 for p in notes):continue
                q=z['score'][segment(x),x['midi']-32]
                if q.mean()>.53 and len(q)>=8:add.append(x)
        result=splice(result,add,lo,hi,('A','S2'))
    return result,log
if __name__=='__main__':
    from harmony import load
    data=load();notes=read('backing_sound')
    for mode in ('joint','parallel','distinct','unison'):
        for preserve in ['replace','distinct']:
            r,changes=estimate(notes,data,mode,preserve)
            write('counter_'+mode+'_'+preserve,r)
            if preserve=='replace':print(mode,len(r),' '.join(str(n['midi']) if n['midi']!=n['lead'] else 'U' for n in changes))
