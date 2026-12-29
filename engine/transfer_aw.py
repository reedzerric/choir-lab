"""Soft transfer between recurrent vocal phrases on a waveform-derived grid.

Compare rhythms and voiced registers separately. A strong rhythm match can
connect two revoicings without copying the earlier harmony into the later one.
No score, manual landmarks, absolute pulse addresses or song IDs are inputs.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.special import expit


def _clip(x):
    return np.clip(x,0.,1.)


def _unit(x):
    return (x/np.maximum(.15,np.linalg.norm(x,axis=-1,keepdims=True))).astype('f')


def _mean(x,h):
    return uniform_filter1d(x,size=2*h+1,axis=0,mode='constant')


def _flank(x,h,omit=1):
    return ((2*h+1)*_mean(x,h)-(2*omit+1)*_mean(x,omit))/(2*(h-omit))


def _transpose(x,semitones):
    if not semitones:return x
    z=np.zeros_like(x)
    if semitones>0:z[...,semitones:]=x[...,:-semitones]
    else:z[...,:semitones]=x[...,-semitones:]
    return z


def _prepare(d,g,net):
    r=_clip((d['pitch']-.042)/.94).astype('f')
    q=expit(net['choir']-.64).astype('f')
    direct=.54*r+.46*q
    active=(d['activity']*_clip((direct.max(1)-.12)/.51)).astype('f')
    lines=_unit(direct)*active[:,None]
    # A moving partial identifies a repeat more reliably than a held drone.
    delta=lines-_mean(lines,5)
    chroma=np.pad(lines,((0,0),(0,(-lines.shape[1])%12))).reshape(len(r),-1,12).max(1)
    chroma=_unit(chroma)*active[:,None]
    contour=chroma-_mean(chroma,6)
    b=(.62*g['choir_attack']+.38*d['choir_split']).astype('f')
    onset=np.sqrt(active)*_clip(b+.05)
    step=onset-_mean(onset,4)
    return dict(lines=lines,chroma=chroma,direct=direct,
                delta=delta,contour=contour,active=active,
                onset=onset,step=step)


def _coords(x,t0,t1,lag):
    ix=np.arange(t0,t1)
    j=lag[None]+ix[:,None]
    y=j-x
    return ix,j,np.arange(len(ix))[:,None],y


def _ridge(z,b0,b1,lag):
    # A constant diagonal in the sub-beat grid tolerates tempo changes.
    # A new lag may be picked as soon as enough flanking evidence supports it.
    n=len(z['active'])
    j0=b0+lag[0];j1=min(n,b1+lag[-1])
    ix,j,r,y=_coords(j0,b0,b1,lag)
    keep=j<n
    y=y.clip(0,j1-j0-1)
    a=slice(b0,b1);b=slice(j0,j1)
    def dot(x,y0):
        return (x[a]@y0[b].T)[r,y]*keep
    def product(x):
        return x[ix,None]*x[j.clip(0,n-1)]*keep
    active=product(z['active']);steps=product(z['step'])
    base=.55*steps-.205*active
    line=z['lines'];delta=z['delta']
    c=np.concatenate((z['chroma'],z['contour']),1)
    offsets=np.arange(-6,7)
    winning=np.full(j.shape,-10.,'f');key=np.zeros(j.shape,'i1')
    pitch=np.zeros_like(winning);move=np.zeros_like(winning)
    for k in offsets:
        raw=dot(line,_transpose(line,-k))
        turn=dot(delta,_transpose(delta,-k))
        harmonic=dot(c,np.roll(c.reshape(n,2,12),-k,axis=2).reshape(n,-1))
        shape=.485*raw+.51*turn+.23*harmonic
        # Omit the actual cell and both neighbors from the search objective.
        v=.63*_flank(shape,11)+.37*_flank(shape,22)
        take=v>winning
        winning[take]=v[take];key[take]=k
        pitch[take]=raw[take];move[take]=turn[take]
    flank=lambda w:.63*_flank(w,11)+.37*_flank(w,22)
    shape=winning+flank(base)
    # Competing offsets a few subdivisions away control for generic patterns.
    x=shape
    peak=(x>=maximum_filter1d(x,5,axis=1,mode='constant',cval=-1.))
    control=.25*sum(np.roll(x,i,axis=1) for i in (-4,-2,2,4))
    hit=peak&keep&(x>.126)&(x-control>.035)
    offset=np.nonzero(hit)
    grab=lambda x:x[offset]
    s=ix[offset[0]];t=j[offset]
    return np.stack([s,t,grab(key),grab(shape),grab(winning),grab(control),grab(flank(active)),
                     grab(flank(steps)),grab(flank(pitch)),grab(flank(move))],axis=1)


def proposals(z,block=1000,offset=13):
    n=len(z['active']);sets=[]
    for lo in range(0,max(0,n-offset-7),block):
        for k in range(offset,n-lo-6,block):
            a=max(0,lo-24);b=min(lo+block+24,n-k)
            lag=np.arange(max(offset,k-4),min(k+block+4,n-a))
            if len(lag)<7 or b-a<7:continue
            q=_ridge(z,a,b,lag)
            j=q[:,1]-q[:,0]
            take=(q[:,0]>=lo)&(q[:,0]<lo+block)&(j>=k)&(j<k+block)
            sets.append(q[take])
    if not sets:return np.empty((0,10))
    return np.concatenate(sets)

def _aligned(z,q,c):
    """Rate every directed occurrence by voice, attack and relative density."""
    if not len(q):return None
    q=q[q[:,3]>.17]
    if not len(q):return None
    # Cap the memory used by exceptionally long or repetitive recordings.
    # Keep an equal number per source before considering extra candidates.
    if len(q)>12000:
        order=np.lexsort((-q[:,3],q[:,0]))
        source=q[order,0]
        starts=np.r_[0,1+np.flatnonzero(np.diff(source))]
        rank=np.arange(len(source))-np.repeat(starts,np.diff(np.r_[starts,len(source)]))
        chosen=order[np.lexsort((-q[order,3],rank))[:12000]]
        q=q[np.sort(chosen)]
    # Reverse-directed edges are legal but never propagate edited evidence.
    q=np.concatenate([q,q[:,[1,0,2,3,4,5,6,7,8,9]]*np.r_[1,1,-1,np.ones(7)]])
    i,j,key,x,_,ctrl,act,edge,pitch,turn=q.T
    i,j,key=i.astype(int),j.astype(int),key.astype(int)
    a=z['active']
    # Fixed key and offset for each context. Ignore a short region around
    # the target so that a single bright note cannot define its own match.
    f=np.r_[np.arange(-10,-1),np.arange(2,11)]
    n=len(a)
    ii=i[:,None]+f;jj=j[:,None]+f
    valid=(ii>=0)&(jj>=0)&(ii<n)&(jj<n)
    ii=ii.clip(0,n-1);jj=jj.clip(0,n-1)
    weight=valid*np.sqrt(a[ii]*a[jj])
    l=c[ii];r=c[jj]
    present=(l>0)&(r>0)
    both=weight[:,:,None]*present
    same=(l+key[:,None,None]==r)&present
    union=(l[:,:,:,None]+key[:,None,None,None]==r[:,:,None,:])&(l[:,:,:,None]>0)&(r[:,:,None,:]>0)
    agreement=(same*both).sum(1)/(1.+both.sum(1))
    covered=(union.any(3)*weight[:,:,None]).sum((1,2))/(2.+(weight[:,:,None]*(l>0)).sum((1,2)))
    # If a repeated phrase is reharmonized, do not take the earlier choice
    # of alto, tenor or bass merely because the soprano survived unchanged.
    voice=_clip((agreement-.25)/.48)*_clip(both.sum(1)/6.5)
    copresent=_clip((covered-.28)/.45)
    comp=np.minimum(1.,np.abs((c[i]>0).sum(1)-(c[j]>0).sum(1))*.33)
    paired=np.minimum(a[i],a[j])
    concordance=_clip((x-.176)/.143)*(.38+.62*_clip((x-ctrl-.041)/.115))
    focused=_clip((x/(act+.10)-.25)/.23)*_clip((x-.158)/.108)
    motion=_clip((turn-.017)/.065)
    strength=(.62*concordance+.38*focused)*(.46+.54*motion)
    # Rhythm agreement uses centered onset correlation to avoid confusing
    # two long chords or two sparse instrumental passages for a phrase.
    u=z['step'][ii]*valid;v=z['step'][jj]*valid
    corr=(u*v).sum(1)/np.sqrt((np.square(u).sum(1)+.13)*(np.square(v).sum(1)+.13))
    timing=(_clip((corr-.21)/.44)*_clip((edge+.003)/.042)*
          _clip((x-.17)/.12)*(.45+.55*_clip((x-ctrl-.038)/.125)))
    # Require local evidence on both sides. A silent vocal track remains
    # silent even if a strong accompaniment pattern comes around again.
    aud=_clip((paired-.12)/.42)
    return dict(i=i,j=j,key=key,voice=voice,comp=comp,copresent=copresent,
                pitch=strength*aud,timing=timing*aud,corr=corr,
                agreement=agreement,covered=covered)


def _collect(i,n,weight,values):
    """Average votes per query, bounded by its strongest donor."""
    totals=np.zeros((n,*weight.shape[1:]))
    peak=np.zeros_like(totals)
    np.add.at(totals,i,weight**2)
    np.maximum.at(peak,i,weight)
    extra=(None,)*(values.ndim-weight.ndim)
    total=np.zeros((n,*values.shape[1:]))
    np.add.at(total,i,values*(weight**2)[(...,)+extra])
    return total/np.maximum(.003,totals)[(...,)+extra],peak


def _rates(c,d,g,cut,r,edge):
    i,j=edge['i'],edge['j']
    active=(c>0)
    # Local consensus on an attack avoids transferring a passing tone from
    # another statement of the phrase to a truly sustained note.
    f=np.sum(active*cut,axis=1)/np.maximum(1,active.sum(1))
    gate=_clip((r-.28)/.56)
    shape=(.50*f+.30*g['choir_attack']+.20*d['choir_split'])
    chorus=np.where(active,cut*.70+.30*gate,0.)
    individual=edge['voice']*.29+.12
    donor=individual*chorus[j]+(1-individual)*shape[j,None]
    timing=edge['timing']*(1.-.43*edge['comp'])
    timing=timing[:,None]*active[j]*active[i]*(.69+.31*edge['voice'])
    delta,trust=_collect(i,len(active),timing,donor)
    amount=trust*(2.*delta-1.)
    return amount,trust,delta


def _pitched(c,d,net,z,edge):
    i,j,key=edge['i'],edge['j'],edge['key']
    q=z['direct']
    width=q.shape[1]
    n=len(c)
    dst=c[j]-key[:,None]-32
    valid=(c[j]>0)&(dst>=0)&(dst<width)
    dst=dst.clip(0,width-1)
    src=np.maximum(0,c[j]-32)
    cur=np.maximum(0,c[i]-32)
    level=q[i[:,None],dst]
    strength=q[j[:,None],src]
    old=q[i[:,None],cur]
    nearby=maximum_filter1d(q,3,axis=0)[i[:,None],dst]
    # A neighbor may establish a weak continuation, but it cannot create
    # an entirely unsupported pitch in the current sound.
    anchor=_clip((level-.041)/.241)*(.70+.30*_clip((nearby-.20)/.38))
    donor=_clip((strength-.28)/.45)
    voice=edge['voice']
    covering=edge['copresent']
    weight=edge['pitch'][:,None]*valid*(1-.465*edge['comp'][:,None])
    identity=(.10+.90*voice)*(.47+.53*covering[:,None])
    w=weight*anchor*donor
    focus=np.zeros((len(i),4,width),'f')
    row=np.arange(len(i))[:,None];roles=np.arange(4)[None]
    focus[row,roles,dst]=1.
    rate,peak=_collect(i,n,w*identity,focus)
    staff=rate*peak[:,:,None]
    # If the projected donor pitch is already bright, it needs less help.
    # Its identity may still disambiguate a doubling at that same pitch.
    sound=w*(.37*voice+.63*covering[:,None])
    fixed=np.maximum.reduce(focus*sound[:,:,None],axis=1)
    m=fixed.max(1)
    tone,conf=_collect(i,n,m,fixed/np.maximum(.01,m[:,None]))
    tone=tone*conf[:,None]*_clip((.87-q)/.43)
    # Cautious attenuation only when the alternative pitch itself is
    # independently active and the present local choice is unusually weak.
    rival=w*identity*(c[j]!=c[i]+key[:,None])*(c[i]>0)*_clip((.60-old)/.44)
    reject=np.zeros_like(focus)
    reject[row,roles,cur]=1.
    omit,risk=_collect(i,n,rival,reject)
    nudge=omit*risk[:,:,None]
    double=(dst[:,:,None]==dst[:,None,:])&valid[:,:,None]&valid[:,None,:]
    common=(double.sum(-1)>=2)
    sf=expit(net['shared'][i[:,None],dst]-.80)
    observed=_clip(.62*d['share'][i[:,None],dst]+.38*sf)
    sharing=(2*common.astype(float)-1.)*np.where(common,_clip(observed/.29),_clip((.61-observed)/.39))
    base=w*identity
    opinion=np.sum(focus*base[:,:,None]*sharing[:,:,None],1)/np.maximum(1.,focus.sum(1))
    support=np.max(abs(opinion),axis=1)
    change,strong=_collect(i,n,support,opinion/np.maximum(.01,support[:,None]))
    return dict(staff=staff,unison=strong[:,None]*change,pitch=tone,omit=nudge)


def measure(c,d,g,net,cut,r,edges=None):
    z=_prepare(d,g,net)
    if edges is None:edges=proposals(z)
    link=_aligned(z,edges,c)
    if link is None:return None
    out=_pitched(c,d,net,z,link)
    out['rhythm'],out['trust'],out['votes']=_rates(c,d,g,cut,r,link)
    return out



def _guard(old,new,h,d,net,*,labels_only=False,minimum=.31):
    """Reject collateral path changes as complete temporal episodes.

    A phrase can lend a *reason* to listen for a line. It cannot supply
    the missing acoustics of a line. Refuse an episode if the receiving
    signal cannot defend the proposed chord by its own spectrum.
    """
    out=old.copy()
    changed=(old!=new)
    links=np.where(changed.any(1))[0]
    t=int(len(new))
    if not len(links):return out
    q=_clip((d['pitch']+.07)/1.05)
    val=.49*q+.27*expit(net['choir']-.6)+.24*d['voice']
    onset=h['rhythm']
    x,y=h['staff'],h['omit']
    for span in np.split(links,1+np.where(np.diff(links)>1)[0]):
        u,v=np.where(changed[span]);u=span[u]
        a=old[u,v];b=new[u,v]
        i=np.maximum(0,a-32);j=np.maximum(0,b-32)
        add=(b>0)&~(b[:,None]==old[u]).any(1)
        lost=(a>0)&~(a[:,None]==new[u]).any(1)
        introduced=(b>0)&(a==0);dropped=(a>0)&(b==0)
        role_only=not np.any(add|lost|introduced|dropped)
        if labels_only and not role_only:continue
        support=x[u,v,j]*(b>0)
        removals=y[u,v,i]*(a>0)
        projected=h['pitch'][u,j]*add
        local=np.maximum(support,np.maximum(.70*projected,removals))
        # Mark an episode only if the changed cells themselves have donors.
        if local.max()<minimum+.09 or local.mean()<minimum:continue
        weak=(local<.09)
        if weak.mean()>.36 or weak.sum()>=6:continue
        if role_only and support.mean()<minimum+.11:continue
        oldp=val[u,i];newp=val[u,j]
        if np.any(add):
            # A bridge can pass through one weak sample in a sung note.
            if newp[add].mean()<.28 or (newp[add]<.12).mean()>.35:continue
        if np.any(lost):
            if oldp[lost].mean()>.65 or (oldp[lost]>.82).mean()>.25:continue
        if np.any(add|lost):
            score=np.mean((newp-.33)*add-(oldp-.37)*lost)
            if score<-.14:continue
        if np.any(introduced):
            if support[introduced].mean()<minimum or newp[introduced].mean()<.39:continue
            # Avoid opening a staff without a supported local entrance.
            e=u[introduced][0]
            if e>0 and e<t-1 and not (old[e-1].any() or old[e+1].any()):continue
        if np.any(dropped) and ((oldp[dropped]>.58).any() or dropped.sum()>1):continue
        # Avoid introducing unsupported one-cell fragments in a sustained
        # line. Neighbor-only changes with weak onsets are typical artifacts.
        start=np.maximum(0,u-1);stop=np.minimum(t-1,u+1)
        single=(new[start,v]!=b)&(new[stop,v]!=b)&(b>0)
        if np.any(single):
            entry=np.maximum(onset[u,v],d['choir_split'][u])
            if np.any(single&(entry<.36)&(support<.75)):continue
        out[span]=new[span]
    return out


def infer(raw,d,g,net,pulse,solo,c,rhythm,chord,*,hints=None,voice=0.,pitch=0.,shared=0.,
          reject=0.,timing=0.,carry=0.,link=0.,tip=0.,guard=.31,labels_only=False,compress=False):
    """Refine *one frozen* SATB grid; the lead track remains untouched.

    d and g are the output of decoder.join followed by phrases.apply.
    c is the baseline integer choir grid. Hints can be shared by variants.
    The rhythm and chord settings must match those of the baseline decoder.
    """
    import decoder
    cut,r=decoder.impulses(net,c,raw,**rhythm)
    if hints is None:hints=measure(c,d,g,net,cut,r)
    original=cut.copy()
    q=c
    if hints is not None:
        h=hints
        if any((voice,pitch,shared,reject,link)):
            d=d.copy();g=g.copy()
            d['staff']=d['staff']+voice*h['staff']-reject*h['omit']
            d['pitch']=d['pitch']+pitch*h['pitch']
            d['share']=_clip(d['share']+shared*h['unison'])
            g['choir_attack']=_clip(g['choir_attack']+link*h['rhythm'].mean(1))
            lead=decoder.leader(solo,d['grid'])
            q=decoder.infer_lines(d,g,pulse,lead,**chord)
            if guard:q=_guard(c,q,h,d,net,labels_only=labels_only,minimum=guard)
            cut,r=decoder.impulses(net,q,raw,**rhythm)
        if timing or carry:
            start=rhythm.get('start',.56)
            same=(q==np.roll(q,1,axis=0))&(q>0)
            same[0]=False
            local=(r>=min(.47,start-.12))
            tone=np.maximum(0,q-32)
            confirmation=d['confirmation'][np.arange(len(q))[:,None],tone]
            onset=.43*d['choir_split'][:,None]+.40*g['choir_attack'][:,None]+.17*confirmation
            # A split can be borrowed only when it is supported by several
            # local channels. Protect independently heard consonants.
            local=local&(onset>.53)&(h['trust']>.40)
            sustainable=(onset<.74)&(h['trust']>.48)
            # Alter a held pitch only if a local cue and a strong independent
            # donor agree. Large lags can never generate an onset by themselves.
            gain=(h['rhythm']>.14)*np.maximum(0.,h['rhythm'])*timing*local
            loss=np.maximum(0.,-h['rhythm'])*carry*(r<start+.16)*sustainable
            cut=np.where(same,(r+gain-loss)>=start,cut)
    proposed=cut
    if compress and q is not c:
        # Keep only locally cheaper explanations. A new onset in one part
        # cannot be paid for by erasing another part. Evaluate whole-span
        # neighbors because each exit can itself create a new onset.
        links=np.flatnonzero((q!=c).any(1))
        if len(links):
            rest=q.copy()
            for span in np.split(links,1+np.where(np.diff(links)>2)[0]):
                z=slice(span[0],min(span[-1]+2,len(c)))
                added=((q[z]>0)&cut[z]).sum(0)-((c[z]>0)&original[z]).sum(0)
                if added.max()>0 or added.min()>=0:
                    rest[span]=c[span]
            q=rest
            cut,r=decoder.impulses(net,q,raw,**rhythm)
            # Preserve independently supported timing edits only when the
            # new and prior trajectories both say the pitch is sustained.
            if hints is not None and carry:
                same=(q==c)&(q==np.roll(q,1,axis=0))&(q==np.roll(c,1,axis=0))&(q>0)
                same[0]=False
                release=same&original&(~proposed)
                cut[release]=False
    choir=decoder.join_notes(q,cut,d['grid'],tip)
    return sorted(choir+solo,key=lambda z:z['start']),dict(choir=q,cut=cut)


def refine(raw,group,net,pulse,solo,level,trace,settings,**profile):
    """Convenience wrapper for use immediately after decoder.decode.

    Pass the baseline decoder settings and an explicitly selected profile.
    The sequence of sections, the pulse and all votes come from this mix.
    The baseline must use joint stereo decoding on this same pulse grid.
    """
    import decoder
    import phrases
    if not profile:raise ValueError('Select a transfer profile explicitly')
    d,g=decoder.join(raw,group,net,**(settings.get('blend') or {}))
    if settings.get('phrases') is not None:
        d,g=phrases.apply(d,raw,g,net,level,pulse,**settings['phrases'])
    if settings.get('mask',1.)!=1.:
        d['direct']=d['direct']*settings['mask']
    c=np.asarray(trace['choir'],dtype=int)
    if c.shape!=(len(d['grid'])-1,4):
        raise ValueError('The baseline must supply one SATB state per interval')
    if not np.allclose(d['grid'],trace['grid'],rtol=0.,atol=1.e-5):
        raise ValueError('The baseline and evidence use different pulse grids')
    return infer(raw,d,g,net,pulse,solo,c,settings.get('rhythm') or {},
        settings.get('chord') or {},tip=settings.get('tip',0.),**profile)
