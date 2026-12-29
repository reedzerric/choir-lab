"""SATB inference using local grids estimated entirely from the waveform."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
from scipy.special import expit
from itertools import combinations,combinations_with_replacement
from functools import lru_cache
import voices_ae as voices
P=np.arange(32,85)
TICK=.04
def clip(x):return np.clip(x,0,1)
def unit(x):return x/np.maximum(.0001,np.max(x,axis=1,keepdims=True))
def shift(x,n):return x[(np.arange(len(x))+n).clip(0,len(x)-1)]
def smooth(x,n):return gf(x,n,axis=0,mode='nearest')
def sample(t,z):
    k=(t/TICK).clip(0,len(z)-1.00001)
    i=k.astype(int)
    frac=(k-i).reshape(k.shape+(1,)*(z.ndim-1))
    return z[i]*(1-frac)+z[i+1]*frac
def pool(z,t,add=.013,w=.52):
    loc=t[:-1]+np.diff(t)*w+add
    n=np.diff(t)*.23
    a,b,c=sample(loc-n,z),sample(loc,z),sample(loc+n,z)
    return .25*(a+2*b+c)
def distance(x,a):return abs(x-np.round(x/a)*a)
def _context(bank,source,pulse,dictionary,model,*,offset=.019,neural=.55):
    d,q,m=bank,dictionary,model
    g=pulse['grid']
    solo,activity=voices._source_gates(d,source)
    z=voices._pitch(d,source)
    reg=voices._registers(z,activity)
    text=voices._texture(z,d,source,q,reg)[0]
    direct=voices._lead_support(voices._pitch(d,source,True),d,source)
    leadp=m['lead']
    neuralc=m['choir']
    # Probability of the pitch, not the number of singers sharing it.
    vocal=neuralc*.68+.22*m['voice']+.10*clip(m['multiple']*3.1)
    confidence=clip((q['pitch']-.04)*1.07)
    alt=.57*confidence+.36*z+.07*clip(q['root']*1.2)
    # Penalize harmonic duplicates when there is only a stable parent.
    close=(d['lead_mix'][:,None]*source['lead'])*clip(d['lead']*1.25)
    base=neural*vocal+(1-neural)*alt
    base+=.10*(d['scale']-.58)-.14*close-.048*q['fixed']
    base+=.043*(source['vocal']-.5)
    base-=.064*clip((43-P)/6)+.28*clip((P-76)/5.)
    base-=(mx(base,3,axis=1)-base)*.33
    indep=pool(base,g,offset)
    span=np.maximum(pool(q['shared'],g,offset),pool(m['multiple'],g,offset)*2.2)
    scale=pool(d['scale'],g,offset)
    upper=pool(vocal,g,offset)
    vib=pool(q['octave'],g,offset)
    lead=pool(.50*direct+.23*leadp+.16*d['periodicity']+.11*d['lead'],g,offset)
    lead_src=pool(leadp,g,offset)
    spread=pool(np.maximum(.15+0.*m['choir'],q['shared']),g,offset)
    tone=pool(text,g,offset)
    a=pool(activity,g,offset)
    v=pool(solo,g,offset)
    ensemble=clip(.70*pulse['choir']+.20*a+.1*upper.max(1))
    solo=clip(.57*pulse['lead']+.26*v+.17*lead_src.max(1))
    strength=pool(m['attack'],g,-.038)
    return dict(pitch=indep,lead=lead,voice=upper,closer=lead_src,activity=ensemble,direct=solo,
           share=clip(span),tuning=scale,texture=tone,octave=vib,registers=np.array(reg),
           onset=strength,grid=g,spread=spread)

def run_path(E,J):
    """Max-sum path. Transition matrices are built as needed."""
    opt=E[0];N=len(E);back=[]
    for i in range(1,N):
        trans=J(i)+opt[None]
        best=trans.argmax(1);back.append(best)
        opt=E[i]+trans[np.arange(len(best)),best]
    k=np.zeros(N,dtype='i')
    k[-1]=opt.argmax()
    for i in range(N-2,-1,-1):k[i]=back[i][k[i+1]]
    return k
def solo_line(state,pulse):
    act=state['direct'];Z=state['lead'];L=state['closer']
    # Maxima between harmonically similar singers frequently contain an
    # adjacent glide. Downweight isolated notes outside local scale support.
    scale=state['tuning']
    Q=np.clip(Z,-.1,1.)
    Q+=.055*(scale-.65)-.05*clip((48-P)/4)-.12*clip((P-76)/5)
    Q=Q+.20*(Q-mx(Q,3,axis=1))
    R=Q+.24*act[:,None]-.435-.58*(1-act[:,None])
    R-=.18*clip((.30-act[:,None])/.2)
    emit=np.column_stack([np.zeros(len(Q)),R])
    pp=np.r_[0,P]
    delta=abs(pp[None]-pp[:,None])
    J=.225*(delta>0)+.035*np.minimum(delta,14)+.115*(delta>=8)
    J[:,0]=.24;J[0,:]=.21;J[0,0]=0.
    attack=pulse['lead_attack']
    def step(i):
        o=(1.-.72*attack[i])*J
        return -o
    return pp[run_path(emit,step)]
@lru_cache(None)
def patterns(k):
    # Candidate counterpoint: in-order parts, optional rests and unisons.
    states=[]
    for active in range(5):
        for roles in combinations(range(4),active):
            for p in combinations_with_replacement(range(1,k+1),active):
                if active>=3 and max(p.count(x) for x in p)>2 and len(set(p))>1:continue
                v=[0]*4
                for j,z in zip(roles,p):v[j]=z
                states.append(v)
    x=np.asarray(states)
    live=x>0
    shared=np.zeros_like(live)
    for a in range(1,4):shared[:,a]=live[:,a]&(x[:,a:a+1]==x[:,:a]).any(1)
    count=live.sum(1)
    gapmask=(((~live[:,1])&live[:,0]&(live[:,2]|live[:,3]))|((~live[:,2])&live[:,3]&(live[:,0]|live[:,1])))
    return x,live,shared,count,gapmask
def chords(d,pulse,lead,threshold=.39,complete=.18,unison=.06,harmony=1.,keep=58,motion=1.,k=7,inertia=0.,rigidity=0.,broad=0.,share_bias=0.,ranges=1.,prior=None):
    # Rank states by distinct acoustic support plus voice-leading and tessitura.
    x,live,shared,count,holes=patterns(k)
    z=d['pitch'].copy()
    T=len(z)
    valid=lead>0
    z[np.where(valid)[0],lead[valid]-32]-=.23*d['direct'][valid]
    spread=d['share']
    upper=d['texture']
    activation=d['activity']
    centers=d['registers']
    # At each cell the competing chord must have local evidence. Look one
    # cell either way for quiet continuations, slides and octave conflicts.
    rank=z+.22*(mx(z,3,axis=0)-z)
    local=rank>=mx(rank,3,axis=1)-.022
    rank-=.235*~local
    rank[:,P<38]-=.25;rank[:,P>78]-=.25
    picks=(-rank).argsort(1)[:,:k];picks.sort(1);picks=picks[:,::-1]
    unq=live&~shared
    present=np.column_stack((np.zeros(T),np.take_along_axis(z,picks,axis=1)))
    shr=np.column_stack((np.zeros(T),np.take_along_axis(spread,picks,axis=1)))
    p=np.column_stack((np.zeros(T,dtype=int),P[picks]))
    states=np.zeros((T,keep,4),dtype=np.int16)
    emit=np.zeros((T,keep),dtype='f')
    strong=np.minimum(1.,np.sort(z,axis=1)[:,-1])
    mean=np.sort(z,axis=1)[:,-4:].mean(1)
    fullness=smooth(clip((mean-.33)/.25),2.3)
    gaps=smooth(upper,1.8)
    listen=np.array([.12,.12,.10,.08])
    harmony_adj=np.array([0.,-.135,-.035,.033,.037,.005,-.055,.029,.017,.023,-.013,-.064])
    for i in range(T):
        ns=p[i,x]
        obs=present[i,x]
        scores=(unq*(obs-threshold)).sum(1)
        # A shared pitch neither establishes nor rules out a doubled staff.
        common=shr[i,x]
        scores+=(shared*(unison-.140+.14*common+.24*(obs-.48))).sum(1)
        if share_bias:
            scores+=share_bias*(shared*(common-.52)).sum(1)
            crossing=(ns[:,1]==ns[:,2])&live[:,1]
            scores+=.33*share_bias*crossing*(obs[:,1]-.22)
        scores-=.19*(live&(obs<.11)).sum(1)
        # Prefer a complete ensemble when neighboring chords support it.
        scores+=(count==4)*(complete*(.5+.55*fullness[i]))
        scores+=(count==3)*.035-.06*holes
        scores-=.12*((count==1)&(fullness[i]>.50))
        scores+=((count>0)*(.21*(activation[i]-.5)+.18*(strong[i]-.55)))
        scores-=.58*(1-activation[i])**2*count
        if broad:
            scores+=broad*(np.maximum(0.,.49-mean[i]))*(count==0)
            scores-=broad*(count>0)*np.maximum(0.,.59-strong[i])
        if 'staff' in d:
            indexes=np.maximum(0,ns-32)
            scores+=np.sum(d['staff'][i,np.arange(4)[None],indexes]*live,axis=1)
        scores-=live[:,:2].sum(1)*(.30*gaps[i,0])
        scores-=live[:,2:].sum(1)*(.29*gaps[i,1])
        # Weak tessitura only. Allow a common shift in all registers.
        delta=(ns-centers)*live
        move=np.clip(.56*np.sum(delta,1)/np.maximum(1,count),-3.7,3.7)
        scores-=.045*ranges*np.sum(live*((delta-move[:,None])/np.array([4.9,4.7,5.1,5.7]))**2,1)
        scores-=.052*ranges*(np.maximum(0,abs(delta)-8.8)**1.35).sum(1)
        for v,w in ((0,1),(1,2),(2,3),(0,2),(1,3),(0,3)):
            sep=ns[:,v]-ns[:,w]
            both=live[:,v]&live[:,w]
            scores+=harmony*both*unq[:,w]*harmony_adj[sep%12]
            if w-v==1:
                scores-=both*(.024*np.maximum(0,sep-(9 if v<2 else 14))+.09*(sep==1))
            if (v,w)==(0,3):
                scores-=both*.025*np.maximum(0,sep-26)
        if prior is not None:
            scores+=prior.score(i,ns,live,shared,obs,count)
        # Include a rest alternative even in frames with much ambient energy.
        valid=np.argpartition(-scores,keep-2)[:keep-1]
        valid=np.r_[valid,0]
        states[i]=ns[valid]
        emit[i]=scores[valid]
    attack=np.asarray(pulse['choir_attack'])
    def step(i):
        current=states[i][:,None].astype('i')
        previous=states[i-1][None].astype('i')
        movement=abs(current-previous)
        changed=movement>0;playing=(current>0)&(previous>0)
        # Starting or ending a complete block is easier than dropping one
        # musician for a single cell in the middle of a sustained phrase.
        shift=playing*changed
        adjacent=(~playing)&changed
        costs=np.sum(shift*(.136+.016*np.minimum(movement,10)+.068*(movement>=8)),2)
        costs*=1.-.76*attack[i]
        active=(current>0).any(2)&(previous>0).any(2)
        costs+=adjacent.sum(2)*(.085+.103*active)*(1.-.43*attack[i])
        costs+=changed.any(2)*(.079*(1.-attack[i]))
        if inertia:
            costs+=inertia*(.045*adjacent.sum(2)+.19*changed.any(2))*(1.-attack[i])**1.45
            costs+=inertia*.10*((movement==1)&playing).sum(2)*(1.-attack[i])
        if rigidity:
            jumps=changed.sum(2)
            costs+=rigidity*(jumps>0)*(1.-.66*attack[i])
            costs+=.54*rigidity*adjacent.any(2)*active
        if prior is not None:costs+=prior.transition(i,current,previous,changed,playing,movement)
        return (-motion*costs).astype('f')
    path=run_path(emit,step)
    return states[np.arange(T),path]
def notes(track,d,pulse,*,sensitivity=.48,offset=0.,choral=True):
    edges=d['grid']+offset
    role='choir' if choral else 'lead'
    attack=pulse[role+'_attack']
    obs=d['onset']
    out=[]
    shape=(track>0)
    previous=shift(track,-1)
    jumps=((track!=previous)&shape).sum(1)
    n=track.shape[1]
    names=['S','A','T','B'] if choral else ['V']
    for v in range(n):
        p=track[:,v]
        z=obs[np.arange(len(p)),np.maximum(0,p-32)]
        forced=(p!=shift(p,-1))
        weight=attack+.10*(z-.34)
        if choral:
            weight+=.11*(jumps>=2)+.09*(jumps>=3)
        renew=weight>sensitivity
        cut=forced|renew
        cut[0]=True
        ticks=np.r_[np.flatnonzero(cut),len(track)]
        for i,j in zip(ticks,ticks[1:]):
            if p[i]<=0:continue
            a=max(0.,float(edges[i]));b=float(edges[j])
            if b>a+.04:out.append(dict(part=names[v],midi=int(p[i]),start=round(a,5),end=round(b,5)))
    return out
def infer(bank,source,pulse,dictionary,model,shift=.019,sensitivity=.48,neural=.55,edge=0.,**opt):
    d=_context(bank,source,pulse,dictionary,model,offset=shift,neural=neural)
    lead=solo_line(d,pulse)
    chorus=chords(d,pulse,lead,**opt)
    leadnotes=notes(lead[:,None],d,pulse,sensitivity=sensitivity,offset=edge,choral=False)
    main=notes(chorus,d,pulse,sensitivity=sensitivity,offset=edge)
    total=sorted(main+leadnotes,key=lambda n:n['start'])
    dur=d['grid'][-1]
    for n in total:n['end']=min(round(float(dur),5),n['end'])
    return total,dict(summary=dict(choir=len(main),solo=len(leadnotes),distinct=np.round(np.mean((chorus>0).sum(1)),3).item()),grid=np.round(d['grid'],4).tolist(),choir=chorus.tolist(),solo=lead.tolist())
