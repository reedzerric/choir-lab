"""Joint inference from filtered harmonics and a learned source classifier.

The lead follows a duration-constrained monophonic path. Each remaining
F0 has an independent active/inactive path before joint SATB assignment.
The optional pulse observations affect source activity and transitions.
All estimates use only the current recording and synthetic-spectrum models.
"""
import numpy as np
from scipy.special import expit
import voices_ae as ae

PITCH=ae.PITCH
DT=ae.DT
_avg=ae._avg
_clip=ae._clip
_mx=ae._mx


def _model(chamber,frames):
    """Handle the possible one-frame difference between FFT conventions."""
    result={}
    for k in ('choir','voice','instrument','lead','attack','multiple'):
        x=np.asarray(chamber[k],dtype='f')
        if (x.ndim!=2 or x.shape[1]!=len(PITCH) or abs(len(x)-frames)>1
                or not len(x) or not np.isfinite(x).all()):
            raise ValueError('invalid classifier bank '+k)
        if len(x)<frames:x=np.concatenate((x,x[-1:]),axis=0)
        result[k]=x[:frames]
    return result


def prepare(folder,*,bank=None,source=None,events=None,dictionary=None,
            use_dictionary=True,chamber=None,pulse=None):
    """Return reusable inputs, including the new classifier, for infer()."""
    pools=ae.prepare(folder,bank=bank,source=source,events=events,dictionary=dictionary,
                     use_dictionary=use_dictionary)
    src=pools['source']
    if src['profile']>=.45 and src['stereo']>=.035 and chamber is None:
        import chamber as classifier
        chamber=classifier.analyze(folder)
    return dict(**pools,chamber=chamber,pulse=pulse)


def _lead(d,source,model):
    """Pool close-mic evidence over neighbors only for source identity.

    The measured periodicity resolves pitch within that neighborhood.
    The scale prior can be overridden by a sustained chromatic F0.
    """
    direct=ae._pitch(d,source,True)
    b=ae._lead_support(direct,d,source)
    strong=_avg(model['lead'],.045)
    center=_clip(.20+.60*d['lead']+.20*source['lead'])
    broad=_mx(strong,3,axis=1)
    cm=.60*strong+.25*broad+.15*model['voice']
    reliability=_avg(_clip((d['periodicity']-.16)/.58),.035)
    held=_avg(np.minimum(d['raw'],d['lead'])*source['lead'],.095)
    c=.72*b+.22*cm+.06*reliability
    c+=.078*(center-.41)*_clip((b-.18)/.32)
    c+=.09*_clip((held-.26)/.55)*(.56+.44*cm)
    c-=.10*model['instrument']*(1.-cm)
    c-=.11*_clip((broad-strong)-.24)*_clip((.48-reliability)/.26)
    return c,direct


def _lead_activity(z,base,model):
    dry=_avg(model['lead'].max(1),.11)
    lead=base+.68*(1.-base)*_clip((base-.16)/.34)*_clip((dry-.17)/.56)
    lead*=1.-.56*_clip((.41-dry)/.38)*_clip((.47-_avg(z.max(1),.075))/.25)
    return lead


def _monophonic(z,activity,attacks,base):
    """Semi-Markov decoding with an explicit rest and three-frame minimum."""
    states=np.r_[0,PITCH]
    step=abs(states[:,None]-states[None,:])
    cost=(step>0)*(1.03+.11*np.minimum(step,10)+.20*np.maximum(0,step-5))
    cost[0,1:]=1.12
    cost[1:,0]=1.45
    use=(activity>.74)&(base.max(1)>.72)
    confident=PITCH[base[use].argmax(1)]
    median=np.median(confident) if len(confident) else np.median(PITCH)
    scale=max(4.,1.48*np.median(abs(confident-median))) if len(confident) else 9.
    prior=(1.-.72*_clip((z-.48)/.38))*.135*((PITCH-median)/scale)**2
    emission=(z-.401-prior)*3.2+1.15*(activity[:,None]-.68)
    emission-=1.67*_clip((.55-activity[:,None])/.34)
    v=np.column_stack((np.zeros(len(z)),emission))
    cs=np.vstack((np.zeros((1,len(states))),v.cumsum(0)))
    previous=np.zeros((len(z)+1,len(states)))
    trace=np.full((len(z)+1,len(states)),-1,dtype=np.int16)
    attack=_mx(attacks,4,origin=1)
    duration=3
    for i in range(1,len(z)+1):
        stay=previous[i-1]+v[i-1]
        if i<duration:
            previous[i]=stay
            continue
        a=i-duration
        transition=previous[a,:,None]-1.18*cost*(1.-.38*attack[a])
        idx=transition.argmax(0)
        full=transition.max(0)+cs[i]-cs[a]
        mask=full>stay
        trace[i]=np.where(mask,idx,-1)
        previous[i]=np.where(mask,full,stay)
    path=np.zeros(len(z),int)
    j=int(previous[-1].argmax())
    i=len(z)
    while i>0:
        k=trace[i,j]
        if k<0:
            path[i-1]=states[j]
            i-=1
        else:
            path[i-duration:i]=states[j]
            i-=duration
            j=k
    return path


def _approaches(path,z,scale,attacks,model):
    """Distinguish a short chromatic approach from a separately sung note."""
    out=path.copy()
    for _ in range(2):
        edge=np.flatnonzero(np.diff(np.r_[0,out,0]))
        for a,b in zip(edge,edge[1:]):
            if b-a>7:continue
            left=out[a-1] if a else 0
            mid=out[a]
            right=out[b] if b<len(out) else 0
            if not mid:
                if right==left and left and b-a<=4:
                    if z[a:b,left-PITCH[0]].mean()>.19 and attacks[a:b].max()<.65:
                        out[a:b]=left
                continue
            j=mid-PITCH[0]
            sl=slice(a,b)
            accidental=scale[sl,j].mean()<.30
            if b-a>=5 and not accidental:continue
            near=attacks[max(0,a-2):a+1].max()
            onset=model['attack'][max(0,a-1):a+2,j].max()
            supported=model['lead'][sl,j].mean()
            choices=[x for x in (left,right) if x and 0<abs(x-mid)<=1]
            if not choices:continue
            gap=z[sl,j].mean()
            def merit(k):
                index=k-PITCH[0]
                return z[sl,index].mean()+.17*(scale[sl,index].mean()-.4)+.28*(k==left==right)
            best=max(choices,key=merit)
            score=merit(best)-gap+.18*accidental+.055*(5-(b-a))-.07*near-.07*onset
            if (accidental and b-a<5) or score>-.035:
                if b-a>=5 and gap>.51 and supported>.63:continue
                out[sl]=best
    return out


def _ensemble(z,d,source,q,model,solo):
    """Prefer agreement across two spectrograms and the temporal classifier.

    A strong instrument can coexist with singing at the same frequency.
    Its penalty decreases as the sustained vocal evidence increases.
    """
    ch=_avg(.76*model['choir']+.18*model['voice']+.06*_clip(model['multiple']/.35),.042)
    inst=_avg(model['instrument'],.05)
    direct=model['lead']*solo[:,None]
    held=_clip((_avg(ch,.17)-.46)/.37)
    raw=d['raw']
    own=_avg(np.maximum(z,.0),.05)
    broad=_mx(ch,3,axis=1)
    nearby=_clip((broad-ch-.18)/.49)
    vocal=source['vocal']
    fixed=q['fixed'] if q is not None else source['stationary']
    mask=inst*(1.-.83*ch)*(1.-.48*held)
    v=.62*z+.27*ch+.055*broad+.055*vocal
    v+=.08*held*_clip((raw-.14)/.36)
    v-=.18*mask+.087*nearby-.035*held
    v-=.07*_clip((fixed-.42)/.41)*(1.-ch)
    v-=.075*direct*(1.-held)
    rescue=.84*ch+.11*vocal+.08*(d['scale']-.76)-.10*mask-.18*direct
    rescue-=.18*_clip((.23-own)/.24)+.19*_clip((.24-raw)/.22)
    rescue-=.15*nearby
    blend=_clip((ch-.45)/.43)*_clip((own+raw-.24)/.47)
    v+=blend*np.maximum(0.,rescue-v)
    v-=.24*(_mx(v,3,axis=1)-v)
    return v,ch,mask


def _activity(z,base,solo,ch,mask):
    texture=_avg((ch*_clip(z+.24)*(1.-mask)).max(1),.08)
    strong=_clip((texture-.40)/.39)
    weak=_clip((.35-texture)/.28)
    frame=base+.54*strong*_clip((base-.12)/.40)*(1.-base)*(1.-.64*solo)
    frame*=1.-.67*weak*_clip((.76-base)/.41)
    return frame


def _posterior(z,activity,attack):
    """Two-state log-odds forward-backward recursion for each independent F0."""
    on=2.29-1.41*attack
    off=2.11-.76*attack
    emission=3.55*(z-.415)+np.minimum(0,(activity[:,None]-.69)*2.46)
    f=np.empty_like(z)
    b=np.empty_like(z)
    prev=-on[0]
    for i in range(len(z)):
        prev=emission[i]+np.logaddexp(-on[i],prev)-np.logaddexp(0.,prev-off[i])
        f[i]=prev
    post=-off[-1]
    for i in range(len(z)-1,-1,-1):
        b[i]=post
        signal=emission[i]+post
        post=np.logaddexp(-off[i],signal)-np.logaddexp(0.,signal-on[i])
    return expit(f+b)


def observe(*,bank,source,events,chamber,dictionary=None,use_dictionary=True,
            pulse=None,blend=.88,persistence=.16):
    """Return pitch matrices, activity, and the separate lead path at 40 ms.

    Call as observe(**prepare(folder)). Values in lead_pitch and choir_pitch
    are source scores. Salience includes the temporal posterior adjustment.
    A source profile that follows the bypass path returns None.
    """
    if source['profile']<.45 or source['stereo']<.035:return None
    d=bank
    n=len(d['raw'])
    q=dictionary if use_dictionary else None
    model=_model(chamber,n)
    local=ae._pitch(d,source)
    mix=local if q is None else ae._corroborate(local,d,source,q)
    solo,choir=ae._source_gates(d,source)
    solo,choir,close,group=ae._guided(events,solo,choir,mix,source,pulse)
    lz,base=_lead(d,source,model)
    solo=_lead_activity(lz,solo,model)
    lead=_monophonic(lz,solo,close,base)
    lead=_approaches(lead,lz,d['scale'],close,model)
    v,ch,mask=_ensemble(mix,d,source,q,model,solo)
    z=mix+blend*(v-mix)
    choir=_activity(z,choir,solo,ch,mask)
    z[np.arange(n),np.clip(lead-PITCH[0],0,len(PITCH)-1)]-=(lead>0)*solo*.23
    reg=ae._registers(z,choir)
    texture=ae._texture(local,d,source,q,reg)
    attacks=np.maximum(_avg(model['attack'],.035),group[:,None]*.84)
    z2=z+.70*ae._masked(z,d,source,choir,solo)+.64*ae._rapid(z,local,d,source,q,choir,group)
    posterior=_posterior(z2,choir,attacks)
    return dict(lead_pitch=lz,choir_pitch=z,lead=solo,choir=choir,close=close,group=group,
                lead_track=lead,mask=mask,posterior=posterior,salience=z2+persistence*(posterior-.50),
                registers=reg,texture=texture,attack=attacks)


def infer(notes,folder,*,bank=None,source=None,events=None,dictionary=None,
          use_dictionary=True,chamber=None,pulse=None,observed=None,
          blend=.88,persistence=.16,threshold=.39,unison=.16,beam=58):
    """Decode a direct lead and ordered ensemble, retaining sustained divisi.

    Caching prepare(folder) avoids re-extracting the audio features. Call
    observe(**banks) once to cache the temporal model during beam searches.
    """
    pools=prepare(folder,bank=bank,source=source,events=events,dictionary=dictionary,
                  use_dictionary=use_dictionary,chamber=chamber,pulse=pulse)
    source=pools['source']
    if source['profile']<.45 or source['stereo']<.035:
        return [dict(n) for n in notes],dict(method='bypass',profile=float(source['profile']))
    d=pools['bank']
    if observed is None:
        observed=observe(**pools,blend=blend,persistence=persistence)
    z=observed['choir_pitch']
    group=observed['group']
    choir=observed['choir']
    lead=observed['lead_track']
    reg=observed['registers']
    track=ae._joint(observed['salience'],choir,group,registers=reg,texture=observed['texture'],
                    threshold=threshold,unison=unison,beam=beam)
    track=ae._repair(track,z,d['scale'],group)
    rows=ae._notes(lead[:,None],['V'])+ae._notes(track,ae.PARTS)
    out,extra=ae._divisi(rows,track,lead,z,choir,d,source)
    trace=dict(method='latent',profile=float(source['profile']),
               pulse=pulse is not None,dictionary=bool(use_dictionary and pools['dictionary'] is not None),
               registers=[round(float(x),2) for x in reg],divisi=extra,
               lead=ae._regions(observed['lead']),choir=ae._regions(choir),
               counts={part:sum(r['part']==part for r in out) for part in (*ae.PARTS,'S2','V')},
               active_seconds={part:round(sum(r['end']-r['start'] for r in out if
                   r['part']==part),3) for part in (*ae.PARTS,'S2','V')})
    return sorted(out,key=lambda v:(v['start'],v['part'],v['midi'])),trace
