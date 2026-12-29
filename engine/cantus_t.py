"""Infer lower-voice activity and rearticulations from a mixed recording.

All clocks use the supplied inferred pulse curve.  Notes outside a confirmed
polyphonic accompaniment, and all upper parts, pass through verbatim.
"""
from pathlib import Path
import json,itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx

PARTS=('B','T')
def clip(x):return np.clip(x,0.,1.)
def spans(x):
    d=np.diff(np.r_[False,x,False].astype(int))
    return list(zip(np.flatnonzero(d>0),np.flatnonzero(d<0)))
def roll(x,n=1):return np.roll(x,n,axis=0)
def occupancy(notes,t,m):
    n=len(t)-1;dt=np.diff(t)
    x=np.zeros((n,3,len(m)));on=np.zeros_like(x)
    for r in notes:
        if not m[0]<=r['midi']<=m[-1]:continue
        j=int(r['midi']-m[0]);v=PARTS.index(r['part']) if r['part'] in PARTS else 2
        a,b=r['start'],r['end']
        q=clip((np.minimum(b,t[1:])-np.maximum(a,t[:-1]))/dt)
        x[:,v,j]=np.maximum(x[:,v,j],q)
        on[:,v,j]=np.maximum(on[:,v,j],clip(1.45-3*np.abs(t[:-1]-a)/dt))
    return x,on
def pulse(z,t,a=.16,b=.88,dt=.04,kind='mean'):
    jobs=(t[:-1,None]+np.diff(t)[:,None]*np.linspace(a,b,14))/dt
    y=z[np.rint(jobs).astype(int).clip(0,len(z)-1)]
    return getattr(y,kind)(1)
def quantize(v,mask,k):
    # Find local phase with a cost for moving the pulse by one or more steps.
    ids=np.arange(k);q=ids[:,None]+1-ids[None,:]
    cost=1.75*np.minimum(q%k,(-q)%k)
    levels=np.zeros(k);history=[]
    for u,a in zip(v,mask):
        scores=levels[:,None]-cost
        prev=scores.argmax(0)
        levels=scores[prev,ids]+u*a*(ids==0)
        history.append(prev)
    j=levels.argmax();phase=[]
    for prev in history[::-1]:
        phase.append(j);j=prev[j]
    phase=np.asarray(phase[::-1])
    value=((phase==0)*v*mask).sum()*k**.5/max(1,mask.sum())
    return value,phase
def load(folder):
    folder=Path(folder)
    ts=np.load(folder/'pulse.npy')
    f=lambda name:json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
    ns=f('backing_sound');vs=f('echoes')
    with np.load(folder/'clarity.npz') as c:
        C={k:c[k] for k in ('score','fundamental','F','snr','power','attack')}
    with np.load(folder/'evidence.npz') as e:
        E={k:e[k] for k in ('raw','scale')}
    with np.load(folder/'articulation.npz') as a:
        A={k:a[k] for k in ('hiss','noise')}
    return ts,ns,vs,C,E,A

def gather(t,notes,other,C,E,A):
    # The input salience maps put MIDI 32 in column zero.
    m=np.arange(C['score'].shape[1])+32
    x,on=occupancy(notes,t,m);v,second=occupancy(other,t,m)
    prior=x[:,:2].max(1);vote=v[:,:2].max(1)
    upper=x[:,2];occupied=(prior>.54).sum(1)
    e=pulse(C['score'],t,.24,.91)
    raw=pulse(E['raw'],t,.26,.92)
    floor=pulse(C['fundamental'],t)
    scale=pulse(E['scale'],t)
    snr=pulse(C['snr'],t)
    amp=pulse(C['F'],t)
    # Require distinct lower pitches and a simultaneous melody.
    support=((x[:,:2].sum(2)>.42).all(1)&(occupied>=2)&(upper.max(1)>.3))
    dense=(gf(support.astype(float),1.7)>.44)&(gf(occupied.astype(float),1.8)>1.83)
    for a,b in spans(~dense):
        if a and b<len(dense) and b-a<=4:dense[a:b]=True
    for a,b in spans(dense):
        if b-a<10 or np.median(occupied[a:b])<2.5:dense[a:b]=False
        else:
            while a<b and occupied[a]<2:dense[a]=False;a+=1
            while a<b and occupied[b-1]<2:dense[b-1]=False;b-=1
    if not dense.any():return None
    # Estimate the sections' normal ranges from reliable agreement in this take.
    agreed=((x[:,:2]>.6)&(v[:,:2]>.6)&(e[:,None]>.46)&dense[:,None,None])
    profiles=agreed.sum(0)
    if np.any(profiles.sum(1)<1):return None
    center=(profiles*m[None,:]).sum(1)/profiles.sum(1)
    width=np.clip(np.sqrt(((m-center[:,None])**2*profiles).sum(1)/profiles.sum(1)),3.,6.)
    if np.diff(center)[0]<2:return None
    soft=.58*prior+.42*vote
    strength=.38*e+.29*raw+.17*floor+.16*soft
    # A low fundamental can be much quieter than its upper harmonics.
    deep=clip((np.mean(center)-m)/7)
    strength+=.076*deep*clip((snr-1.55)/2.5)*clip(raw/.38)
    strength-=.17*clip((.19-raw)/.19)
    strength-=.22*(1-scale)**2
    strength-=.16*clip((.014-amp)/.014)*(1-deep)
    strength-=.19*upper*(1-.65*vote)
    strength-=.46*clip(mx(strength,3,axis=1)-strength-.09)
    # Reduce tail echoes when they have already fallen sharply at the boundary.
    db=20*np.log10(np.maximum(.015,C['power'][:,:,0]))
    fall=clip((pulse(db,t,-.8,-.26)-pulse(db,t,.43,.93)-6)/12)
    strength-=.215*fall
    # Learn chord periodicity from audio and the independent event proposal.
    sal=(.62*e+.25*raw+.13*vote)*(1-upper*.78)
    sal*=clip((center[1]+width[1]*2-m)/5)[None,:]
    differ=np.abs(sal-roll(sal))
    move=np.sum(clip((differ-.13)/.68),axis=1)
    turn=np.minimum(move,6.)
    norm=turn/np.maximum(.9,gf(turn,5))-1
    phases=[quantize(norm,dense,k) for k in range(2,9)]
    scores=[z[0] for z in phases];k=int(np.argmax(scores))+2
    quality,phase=phases[k-2]
    if quality<.18:return None
    # Leave a collapsed upper unison for a separate ending model.
    single=(upper>.35).sum(1)==1
    for a,b in spans(single&dense):
        if b-a>=k*3 and np.max(np.sum(upper[a:b]>.35,axis=0))>=.9*(b-a):
            dense[a:b]=False
    for a,b in spans(dense):
        if b-a<k*3:dense[a:b]=False
    if not dense.any():return None
    # Estimate a soft recurrence prior from independently sounding, similar
    # low-register progressions.  The local pitch must also be audible.
    q=(.43*e+.42*raw+.15*floor)*(1-.66*upper)
    q*=clip((center[1]+2*width[1]-m)/4)[None,:]
    q/=np.sqrt((q*q).sum(1,keepdims=True)+.0001)
    sim=q@q.T
    context=sum(np.roll(sim,(j,j),(0,1)) for j in range(-k,k+1))/(2*k+1)
    context*=dense[:,None]&dense[None,:]
    context[np.abs(np.subtract.outer(np.arange(len(q)),np.arange(len(q))))<=2*k]=0
    neighbors=np.argmax(context,axis=1)
    quality_match=context.max(1)
    echo=clip((quality_match-.73)/.16)[:,None]*clip((strength[neighbors]-.52)/.30)
    strength+=.125*echo*clip((strength-.22)/.21)
    # A lone strong harmonic cannot establish a second singer.
    for n in (12,19):
        lower=clip((e[:,:-n]-.45)/.3)*clip((raw[:,:-n]-.25)/.4)
        strength[:,n:]-=.21*lower*clip((.52-raw[:,n:])/.4)
    # If a candidate octave rises well above the ordinary overtone
    # amplitude of the same bass pitch, it may be independently sung.
    for j in range(len(m)-12):
        stable=(e[:,j]>.65)&(raw[:,j+12]<.28)&(prior[:,j+12]<.35)&dense
        if stable.sum()<5:continue
        r=20*np.log10((amp[:,j+12]+.0001)/(amp[:,j]+.0001))
        excess=clip((r-np.median(r[stable])-4.)/8.)
        strength[:,j+12]+=.20*excess*prior[:,j+12]*clip(e[:,j]/.60)*(1-upper[:,j+12])
    strength+=.056*deep*clip((snr-2.)/2.4)*clip((raw-.28)/.25)
    # Two confident close tones recurring together can be independent.
    repeated=clip((quality_match-.71)/.16)[:,None]*clip((raw[neighbors]-.39)/.39)
    return locals()

def chord_states(g,i,cut):
    q=g['strength'][i];m=g['m'];center=g['center'];width=g['width']
    old=g['x'][i,:2];alt=g['v'][i,:2]
    sup=np.maximum(old,alt)
    plausible=((q>cut-.16)|(sup.max(0)>.57))
    plausible&=(m>center[0]-2.95*width[0])&(m<center[1]+2.95*width[1])
    ids=np.flatnonzero(plausible)
    if len(ids)>8:ids=np.sort(ids[np.argsort(q[ids]+.16*sup.max(0)[ids])[-8:]])
    part=.15*old+.17*alt-.14*((m-center[:,None])/width[:,None])**2
    # Penalize assigning an upper melody tone to the second tenor simultaneously.
    part-=.6*g['upper'][i]*(1-.78*alt)
    value=3.25*(q-cut)
    out=[]
    for n in range(1,min(4,len(ids))+1):
        for chord in itertools.combinations(ids,n):
            gap=0.
            for j,r in zip(chord,chord[1:]):
                if r-j==1:
                    near=min(g['raw'][i,j],g['raw'][i,r])
                    both=min(g['repeated'][i,j],g['repeated'][i,r])
                    gap+=1.58-1.27*both*max(0.,min(1.,(near-.45)/.3))
                elif r-j==2:gap+=.68
            base=sum(value[j] for j in chord)-gap
            for div in range(max(0,n-2),min(2,n)+1):
                B=chord[:div];T=chord[div:]
                low=base-.85*(not B)-.65*(not T)
                low+=sum(part[0,j] for j in B)+sum(part[1,j] for j in T)
                if len(B)==2:low-=.08*max(0,B[1]-B[0]-11)
                if len(T)==2:low-=.09*max(0,T[1]-T[0]-7)
                out.append((float(low),B,T))
    out.append((-2.,(),()))
    return sorted(out,reverse=True)[:35]
def steps(one,two):
    if one==two:return 0.
    if not one or not two:return .52+.13*(len(one)+len(two))
    if len(one)>len(two):one,two=two,one
    if len(one)<len(two):
        d=min(abs(one[0]-j) for j in two)
        return .36+.045*min(9,d)
    return sum((.21+.032*min(12,abs(i-j))) for i,j in zip(one,two) if i!=j)
def find(g,a,b,cut=.44,smooth=1.40):
    beam=[(0.,(),(),None)]
    for i in range(a,b):
        nxt=[]
        major=g['phase'][i]==0;middle=(g['phase'][i]*2==g['k'])
        # Changes halfway through the cycle need more harmonic support.
        lock=(.0 if major else (.15 if middle else .34))
        amount=clip((g['move'][i]-.75)/3)
        weight=smooth*(1.14+lock-.48*amount)
        allow=smooth*(.28+lock-.23*amount)
        for val,B,T in chord_states(g,i,cut):
            opt=None
            for score,bb,tt,prev in beam:
                if B==bb and T==tt:w=score
                else:
                    w=score-allow-weight*(steps(bb,B)+steps(tt,T))
                    # A single thin transition just before a fuller change
                    # is often tuning drift or the previous chord's decay.
                    if not major and i+1<b and g['phase'][i+1]==0:
                        if len(B+T)==len(bb+tt) and len(set(B+T)-set(bb+tt))==1:
                            w-=.36
                if opt is None or w>opt[0]:opt=(w,prev)
            nxt.append((opt[0]+val,B,T,(B,T,opt[1])))
        beam=sorted(nxt,key=lambda s:s[0],reverse=True)[:23]
    pair=beam[0][-1];out=[]
    while pair:
        B,T,pair=pair;out.append((B,T))
    return out[::-1]
def decode(g,**kw):
    result=np.zeros_like(g['x'][:,:2],dtype=bool)
    for a,b in spans(g['dense']):
        for i,(B,T) in enumerate(find(g,a,b,**kw),a):
            result[i,0,list(B)]=True;result[i,1,list(T)]=True
    return result

def activity(g,z):
    t,m=g['t'],g['m'];C=g['C'];A=g['A']
    H=C['power'].shape[2]
    hz=440*2**((m[:,None]-69)/12)*np.arange(1,H+1)
    P=np.maximum(C['power'],.01)
    db=20*np.log10(P)
    hit=(.5*z.max(1)+.5*g['e'])
    hit=np.maximum(hit,g['upper']*.8)
    x=.5*hit+.25*(roll(hit)+roll(hit,-1))
    claim=np.zeros((len(z),len(m),H))
    for j in np.flatnonzero(z.max((0,1))):
        delta=12*np.log2(hz[:,None,:]/hz[j,None,:,None])
        overlap=np.exp(-.5*(delta/.43)**2)/np.arange(1,H+1)**.64
        overlap[j]=0
        claim[:,j]=np.max(overlap.max(2)[None]*x[:,:,None],axis=1)
    L=pulse(db,t,-.61,-.18)
    R=pulse(db,t,.18,.61)
    live=z.max(1)&roll(z.max(1))
    rv=np.minimum(L,R);base=np.median(rv,(1,2))[:,None,None]
    w=clip((rv-base+2)/12)*.91+.09
    w*=np.maximum(.1,1-claim*1.65)
    w*=np.minimum(1,1550/hz)
    w[:,:,0]=1.55
    w*=live[:,:,None]
    dv=R-L
    def mean(v,wt=w):
        return np.sum(v*wt,(1,2))/np.maximum(.0001,wt.sum((1,2)))
    slope=mean(dv)
    color=np.sqrt(mean((dv-slope[:,None,None])**2))
    fund=mean(dv,w*(hz==hz[:,:1]))
    low=mean(dv,w*(hz<330))
    high=mean(dv,w*(hz>=380))
    mid=mean(dv,w*((hz>=330)&(hz<750)))
    top=mean(dv,w*(hz>750))
    troughs=[];tmin=[]
    for offset in np.arange(-.16,.23,.04):
        T=pulse(db,t,offset-.02,offset+.02)
        troughs.append(mean(.5*(L+R)-T))
        tmin.append(mean(rv-T))
    trough=np.max(troughs,axis=0);dip=np.max(tmin,axis=0)
    hiss=pulse(A['hiss'].mean(1),t,-.28,.14,.01,'max')
    # Estimate whether the hiss belongs to one of the offset entries in
    # the upper voices. Their sibilants move across the stereo field.
    bands=A['noise'][:,:,2:]
    spatial=np.empty(len(z));length=np.empty(len(z))
    for i,u in enumerate(t[:-1]):
        ix=(np.arange(-20,12)+int(round(u*100))).clip(0,len(bands)-1)
        a=A['hiss'][ix].mean(1)
        j=ix[a>max(2,.73*a.max())]
        length[i]=len(j)/100.
        spatial[i]=np.mean(bands[j,0]-bands[j,1]) if len(j) else 0
    # Section participation and its near-boundary vowel change.
    crest=pulse(20*np.log10(np.maximum(C['power'][:,:,0],.01)),t,-.17,.17,.04,'min')
    part_dip=np.minimum(L[:,:,0],R[:,:,0])-crest
    return dict(low=low,high=high,mid=mid,top=top,color=color,dip=dip,
                trough=trough,fund=fund,hiss=hiss,spatial=spatial,
                length=length,part_dip=part_dip,live=live)

def repeated_attacks(g,z,d):
    k=g['k'];t=g['t'];hiss=d['hiss']
    high=np.maximum(14,np.quantile(hiss[g['dense']],.80)*.8)
    starts=[]
    if k<3:return {},[]
    # Reject evenly delayed, directionally ordered sibilants. These belong
    # to separate singers entering in succession above a sustained chord.
    canon=set()
    for i in np.flatnonzero(g['dense']&(hiss>=high)):
        triad=np.array([i,i+round(k/2),i+k])
        if i+k>=len(z) or np.min(hiss[triad])<high:continue
        pans=d['spatial'][triad]
        if np.ptp(pans)>5 and np.all(np.diff(pans)*np.sign(pans[-1]-pans[0])>.5):
            canon.update(triad.tolist())
    d['staggered']=canon
    for i in np.flatnonzero(g['dense']&(g['phase']==0)&(hiss>=high)):
        if i in canon:continue
        if i+k>=len(z) or not g['dense'][i+k] or g['phase'][i+k]!=0:continue
        if g['move'][i]<1.05 or g['move'][i+k]<.60:continue
        if np.max(hiss[i+1:i+k])>=.80*hiss[i]:continue
        if np.min(d['live'][i+1:i+k].sum(1))<2:continue
        # An isolated, strongly panned hiss can belong to the canon above.
        if abs(d['spatial'][i])>4.2 and d['length'][i]<.18:continue
        starts.append(int(i))
    # A voiced nasal or vowel transition increases low relative to upper
    # harmonics. Discover the position from other matched phrases.
    score=.55*d['fund']+.45*d['low']-.56*d['high']-.44*d['top']
    score=np.clip(score,-5.,7.)+.34*np.clip(d['trough'],0,3)
    hits={};checks=[]
    if len(starts)<3:return hits,checks
    vals=np.stack([score[i+1:i+k] for i in starts])
    for j,i in enumerate(starts):
        others=np.delete(vals,j,axis=0)
        model=others.mean(0)
        pos=int(np.argmax(model));b=i+pos+1
        gap=float(model[pos]-np.sort(model)[-2])
        own=float(score[b])
        check=dict(head=float(t[i]),onset=float(t[b]),offset=pos+1,
                   learned_curve=rounded(model),own_curve=rounded(vals[j]),margin=round(gap,3))
        # If the target is masked, an unusually consistent consonant and
        # agreement in other phrases can compensate for weak local evidence.
        supported=(own>.55 or (own>-.6 and d['length'][i]>.19 and gap>1.5))
        check['confirmed']=bool(model[pos]>.95 and gap>.6 and supported)
        checks.append(check)
        if check['confirmed']:hits[b]=check
    return hits,checks

def rounded(seq):return [round(float(x),3) for x in seq]

def refine(g,z):
    """Use complete recurring sonorities to rescue faint fundamental peaks.
    Drop weak anticipations in fading chords and avoid brief register swaps.
    """
    m=g['m'];q=g['strength'];v=g['raw'];e=g['e'];k=g['k']
    ret=z.copy()
    post=pulse(g['db'],g['t'],.35,.88)
    for a,b in spans(g['dense']):
        for i in range(a,b):
            if g['phase'][i] or i+k>b:continue
            j=g['neighbors'][i]
            if j+k>len(z) or not np.all(g['dense'][j:j+k]):continue
            if g['quality_match'][i]<.79:continue
            # A missing low bass may leave the original second bass passing
            # between registers. Only fill if audible in consecutive pulses.
            end=i+k
            now=z[i:end].max(1).mean(0)>.65
            if np.sum(now)!=3:continue
            cand=np.flatnonzero((g['m']<m[now].min())&(g['raw'][i:end].max(0)>.57))
            for p in cand:
                if (g['raw'][i:end,p]>.42).sum()<2:continue
                ids=np.r_[p,np.flatnonzero(now)]
                nearest=(z[j:j+k].max(1)[:,ids].sum(1)>=4).sum()
                if nearest<2 or q[i:end,p].mean()<.50:continue
                same=np.all(z[i:end].max(1)==now[None,:],axis=1)
                if not np.all(same):continue
                ret[i:end]=False
                ret[i:end,0,ids[:2]]=True
                ret[i:end,1,ids[2:]]=True
                break
        for i in range(a+1,b-1):
            if not g['phase'][i] or g['phase'][i+1]:continue
            # An apparent semitone or octave onset in a fading chord may
            # precede the clear target attack by one pulse.
            new=z[i]&~z[i-1]
            moved=z[i+1]&~z[i]
            if new.sum()!=1 or moved.sum()<2:continue
            s,j=np.argwhere(new)[0]
            if not z[i+1,s,j] or v[i,j]>.64:continue
            sustained=z[i].max(0)&z[i-1].max(0)
            if sustained.sum()<2:continue
            fading=np.median(post[i,sustained]-post[i-1,sustained])<-4.
            if fading and post[i+1,j]-post[i,j]>4:
                ret[i,s,j]=False
        # Avoid splitting an event where the old pass continues out of
        # the modeled region. Existing crossing notes keep their far ends.
        for i in (a,b-1):
            if a==i and a>0:outside=i-1
            elif b==i+1 and b<len(z):outside=i+1
            else:continue
            keep=(g['x'][i,:2]>.5)&(g['x'][outside,:2]>.5)
            if np.any(keep&~ret[i]):ret[i]=g['x'][i,:2]>.5
    return ret

def choose_attacks(g,z,d,learned):
    split=z&~roll(z)
    independent=pulse(g['C']['attack'],g['t'],-.15,.15,.04,'max')
    reason={}
    for a,b in spans(g['dense']):
        for i in range(a+1,b):
            continuing=z[i]&z[i-1]
            if not continuing.any():continue
            added=int(np.sum(z[i]&~z[i-1]))
            dropped=int(np.sum(z[i-1]&~z[i]))
            moved=added+dropped
            first=(g['phase'][i]==0);mid=(g['phase'][i]*2==g['k'])
            hiss=d['hiss'][i];color=d['color'][i];dip=d['trough'][i]
            old=int(np.sum(continuing&(g['on'][i,:2]>.45)))
            other=int(np.sum(continuing&(g['second'][i,:2]>.45)))
            separate=i in d.get('staggered',())
            yes=None
            if i in learned:yes='recurring vowel change'
            elif i-1 in learned:yes='resolution after vowel change'
            elif first and added and dropped and (not separate or g['move'][i]>1.55):yes='chord change'
            elif moved>=3 and (first or mid) and (old or color>5.3):yes='coordinated motion'
            elif added and dropped and old and (other or (g['move'][i]>1 and not separate)):
                yes='motion and attack'
            elif first and moved and old and dip>-.8 and color>5:yes='vowel and harmony'
            elif mid and moved and color>5.1 and (dip>.3 or old):yes='subdivision and harmony'
            elif mid and not separate and not moved and hiss<14 and color>5.5:
                # Contrasting movement of fundamental and low formants,
                # with stable pitched sources. Flat held vowels pass through.
                if abs(d['fund'][i]-d['mid'][i])>7.:
                    yes='contrasting formant change'
            elif (i+1<b and g['phase'][i+1]==0 and other and not split[i-1].any() and
                  abs(d['mid'][i]-d['fund'][i])>6 and dip>.38 and hiss<13):
                yes='supported pickup'
            if not yes:
                # One section can breathe beneath sustained voices. Require
                # a pronounced drop, a pitch-specific rise and a second vote.
                alone=continuing&(d['part_dip'][i][None,:]>5.)&(independent[i][None,:]>.55)
                alone&=(g['on'][i,:2]>.55)|(g['second'][i,:2]>.55)
                if i+1<b:alone&=z[i+1]
                if not np.any(alone):continue
                yes='independent breath and return'
                repeated=alone
            else:repeated=continuing.copy()
            if yes not in ('recurring vowel change','resolution after vowel change'):
                # A change overhead is insufficient to break up a long held
                # pedal, especially under staggered responses.
                left=max(a,i-g['k']);right=min(b,i+g['k'])
                long=np.all(z[left:right],axis=0) if right-left>=2*g['k']-1 else np.zeros_like(repeated)
                stable_pair=np.all(z[left:right]==z[i],axis=(0,2))[:,None]
                if not first or moved<3:
                    repeat_vote=(g['second'][i,:2]>.55)|((g['on'][i,:2]>.55)&first&(color>6.5))
                    repeated&=~(long&stable_pair&(d['part_dip'][i][None,:]<2.8)&~repeat_vote)
                if separate and not (first and moved>=2 and g['move'][i]>1.55):repeated[:]=False
                if i+1<b and not first and (z[i+1]&~z[i]).sum()>=2 and hiss<13 and not other:
                    repeated[:]=False
                if i>a and not first and not other and yes!='supported pickup':
                    repeated&=~split[i-1]
            if repeated.any():
                split[i]|=repeated
                reason[int(i)]=dict(reason=yes,voices=[PARTS[r]+str(g['m'][j]) for r,j in np.argwhere(repeated)])
    return split,reason

def replace(notes,g,z,split):
    out=list(notes);m=g['m'];t=g['t']
    for a,b in spans(g['dense']):
        left,right=float(t[a]),float(t[b]);live={};inside=[]
        for i in range(a,b):
            step={}
            for s,j in np.argwhere(z[i]):
                p=PARTS[s];pitch=int(m[j])
                key=(p,pitch)
                if split[i,s,j] or key not in live:
                    row=dict(part=p,midi=pitch,start=float(t[i]),end=float(t[i+1]))
                    inside.append(row)
                else:row=live[key];row['end']=float(t[i+1])
                step[key]=row
            live=step
        keep=[]
        for n in out:
            if n['part'] not in PARTS or n['end']<=left or n['start']>=right:keep.append(n);continue
            for edge,outer,op in ((left,'start','end'),(right,'end','start')):
                if not n['start']<edge<n['end']:continue
                seam=next((r for r in inside if r[outer]==edge and (r['part'],r['midi'])==(n['part'],n['midi'])),None)
                if seam is None:keep.append({**n,op:edge})
                else:seam[outer]=n[outer]
        out=keep+inside
    return sorted(out,key=lambda n:n['start'])

def compute(inputs,**params):
    t,notes=inputs[:2];g=gather(*inputs)
    if g is None:return notes,{'reason':'No reliable changing accompaniment.'}
    z=refine(g,decode(g,**params))
    d=activity(g,z)
    hits,checks=repeated_attacks(g,z,d)
    split,reason=choose_attacks(g,z,d,hits)
    out=replace(notes,g,z,split)
    traces=[]
    for i in np.flatnonzero(g['dense']):
        item={'time':float(t[i]),'phase':int(g['phase'][i]),
              'nearest_context_time':float(t[g['neighbors'][i]]),
              'context_similarity':round(float(g['quality_match'][i]),3),
              'hiss':round(float(d['hiss'][i]),2),
              'noise_stereo_db':round(float(d['spatial'][i]),2),
              'staggered':i in d.get('staggered',()),
              'harmonic_change':round(float(g['move'][i]),3),
              'contrast_db':rounded([d['fund'][i],d['mid'][i],d['top'][i]]),
              'pitch_state':{p:[int(x) for x in g['m'][z[i,s]]] for s,p in enumerate(PARTS)}}
        if i in reason:item['repeated']=reason[i]
        traces.append(item)
    trace=dict(description='Uncalibrated audio-only hypotheses. Times in seconds. Contrast measures changes in fundamental, mid and upper harmonics in dB. Each learned curve excludes its held-out phrase.',
               dense=[[float(t[a]),float(t[b])] for a,b in spans(g['dense'])],
               period=int(g['k']),period_scores={str(j+2):round(float(y),4) for j,y in enumerate(g['scores'])},
               repeated_phrase_tests=checks,pulses=traces)
    return out,trace

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    directory=args.output or args.input
    out,trace=compute(load(args.input))
    for name,data in (('cantus_t',out),('cantus_t_trace',trace)):
        (directory/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    print('Cantus T',trace.get('dense'),{p:sum(r['part']==p for r in out) for p in PARTS})
if __name__=='__main__':main()
