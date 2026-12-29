"""Align mixed sources, separate repeated consonants from note transitions and
perform simultaneous SATB sequence inference. The grid, recording profile,
chord and source models come from audio alone.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
from scipy.special import expit
import section as se
from section import clip,P,pool,smooth,sample,shift
def distribution(x):
    raw=np.maximum(0,x)**1.45
    return raw/(np.sqrt((raw**2).sum(1,keepdims=True))+.04)
def velocity(p):
    a=distribution(p)
    return .50*((a-shift(a,-1))**2).sum(1)
def oscillator(d,model,pulse,q,aj,src,role):
    g=pulse['grid']
    name='lead' if role else 'choir'
    voice=d['lead'] if role else d['pitch']
    active=d['direct'] if role else d['activity']
    attack=pulse[name+'_attack']
    jumps=clip((velocity(voice)-.08)/.60)
    loud=pool(model['attack'],g,-.063)
    fresh=np.maximum(0.,voice-.16)*np.sqrt(loud)
    best=fresh.max(1)
    peaks=mx(voice,3,axis=1)-voice
    ramp=clip((voice-shift(voice,-1)-.10)/.43)*clip((voice-.34)/.40)*(peaks<.05)
    surge=clip((best-.09)/.42)*.65+.35*clip(ramp.sum(1))
    rapid=pulse.get('rapid',0.)
    gate=active*shift(active,-1)
    inst=pulse['drum']
    steady=(1-jumps)*clip((.43-surge)/.29)
    pulse_pre=clip(pulse[name+'_raw']*1.3)
    # A section change or independent harmonic rise can support a weak attack.
    top=clip(.61*attack+.22*jumps+.20*surge+.17*pulse_pre-.052)
    cut=clip(.72*attack+.18*pulse_pre+.16*surge+.085*jumps)
    cut*=1.-.34*steady*inst*gate
    cut*=1.-.45*clip((.45-active)/.33)
    change=clip((active-shift(active,-1))/.53)
    return np.maximum(top,change),np.maximum(cut,change)
def strength(d,g,model,q,src,aj):
    # Source-specific evidence: fast changes in the harmonic envelope, phase
    # restarts at this fundamental, and a trough just before the next vowel.
    pos=g[:-1]
    a=np.log(.0000001+src['energy'])
    mic=src['vocal']*.38+model['voice']*.42+.20*q['pitch']
    down=np.minimum(sample(pos-.031,a),sample(pos+.013,a))
    flank=np.minimum(sample(pos-.101,a),sample(pos+.083,a))
    dip=clip((flank-down+.5)/2.3)
    inc=sample(pos+.068,mic)-sample(pos-.023,mic)
    renewal=clip((inc+.014)/.32)
    track=np.maximum(sample(pos+.011,model['attack']),sample(pos-.029,model['attack']))
    kind=clip((track-.065)/.49)
    return .46*kind+.23*dip+.31*renewal
def evidence(bank,source,pulse,dictionary,model,aj,repeat,lag=.012,neural=.38,latent=.28,profile=.25,
             recurrence=.13,confirm=.12,activity=.64,reinforce=.15,mix=0.):
    g=pulse['grid']
    d=se._context(bank,source,pulse,dictionary,model,offset=lag,neural=neural)
    n=d['pitch']
    frame=pool(aj['salience'],g,lag)
    alt=pool(aj['choir_pitch'],g,lag)
    refined=frame*.43+.57*alt
    n=(1-latent)*n+latent*refined
    # Confidence in persistence and independent singers supports the octave
    # but cannot be sufficient to introduce an otherwise absent candidate.
    if reinforce:
        apart=pool(model['multiple'],g,lag)
        multi=clip(np.sqrt(apart)*2.25)
        n+=reinforce*clip(n/.35)*(multi-.47)
    if confirm:
        both=pool(np.minimum(bank['choir'],dictionary['pitch']),g,lag)
        n+=confirm*(both-.36)*clip(n/.4)
    lead=d['lead']*.62+.38*pool(aj['lead_pitch'],g,lag)
    if repeat is not None:
        for name,p in [('E',lead),('F',n)]:
            observed=pool(repeat[name],g,lag)
            r=clip((observed-.38)/.34)*clip((p-.085)/.30)
            p+=recurrence*r
    wide=pool(aj['choir'],g,lag)
    single=pool(aj['lead'],g,lag)
    gate=d['activity']*activity+wide*(1.-activity)
    direct=d['direct']*activity+single*(1.-activity)
    # Use the strength of several sustained peaks to estimate choral density.
    height=np.sort(n,axis=1)[:,-3:].mean(1)
    vis=clip((height-.125)/.34)
    gate*=.77+.23*vis
    if profile:
        close=pool(aj['mask'],g,lag)
        n-=profile*.38*close
        n-=profile*clip((pool(model['instrument'],g,lag)-.55)/.41)*clip((.61-d['voice'])/.4)
        gate*=1.-profile*clip((.52-vis)/.24)
        gate*=1.-.40*profile*direct*clip((.65-vis)/.45)
    if mix:
        vocal=pool(dictionary['pitch'],g,lag)
        n=(1.-mix)*n+mix*vocal
    d['pitch']=n;d['lead']=lead;d['activity']=gate;d['direct']=direct
    d['confirmation']=strength(d,g,model,dictionary,source,aj)
    group=dict(pulse)
    for name,typ in [('choir',False),('lead',True)]:
        attack,split=oscillator(d,model,pulse,dictionary,aj,source,typ)
        group[name+'_attack']=attack
        d[name+'_split']=split
    return d,group

def vocal_lines(d,g,pulse,*,motion=1.35,inertia=.76,rigidity=.057,threshold=.37,complete=.31,
               unison=.12,broad=.18,share_bias=.03,harmony=1.35,ranges=1.,**options):
    lead=se.solo_line(d,g)
    choir=se.chords(d,g,lead,threshold=threshold,motion=motion,complete=complete,inertia=inertia,
                   unison=unison,rigidity=rigidity,broad=broad,share_bias=share_bias,harmony=harmony,
                   ranges=ranges,**options)
    return lead,choir
def _notes(track,d,pulse,*,solo=False,cut=.565,individual=.25,couple=.24,tip=0.):
    edges=d['grid']+tip
    p0=shift(track,-1)
    change=(track!=p0)
    anychange=change.any(1)
    active=((track>0)&(p0>0))
    jumps=(active&change).sum(1)
    role='lead' if solo else 'choir'
    attack=d[role+'_split']
    broad=clip((d['activity']-.30)/.50)
    part=['V'] if solo else ['S','A','T','B']
    out=[]
    for v,name in enumerate(part):
        p=track[:,v]
        tone=np.maximum(p-32,0)
        i=np.arange(len(p))
        articulation=d['confirmation'][i,tone]
        # Shared consonants can reset all vocal parts. A quiet sustained
        # inner pitch needs corroboration from its own harmonic shape.
        score=(1-individual)*attack+individual*articulation
        if not solo:
            score+=couple*np.minimum(1,jumps*.37)*broad
        forced=change[:,v]
        renew=(score>=cut)
        cut_at=np.r_[0,1+np.flatnonzero((forced|renew)[1:]),len(p)]
        for a,b in zip(cut_at,cut_at[1:]):
            if p[a]<=0:continue
            left=max(0.,float(edges[a]));right=min(float(edges[b]),float(d['grid'][-1]))
            if right>left+.044:
                out.append(dict(part=name,midi=int(p[a]),start=round(left,5),end=round(right,5)))
    return out
def assemble(lead,choir,d,pulse,cut=.55,individual=.25,couple=.24,tip=0.,lead_cut=.53):
    high=_notes(lead[:,None],d,pulse,solo=True,cut=lead_cut,individual=individual,couple=0.,tip=tip)
    choral=_notes(choir,d,pulse,cut=cut,individual=individual,couple=couple,tip=tip)
    total=sorted(high+choral,key=lambda a:a['start'])
    return total,dict(summary=dict(choir=len(choral),solo=len(high)),lead=lead.tolist(),choir=choir.tolist(),
        grid=np.round(d['grid'],5).tolist(),choir_split=np.round(d['choir_split'],3).tolist())
def infer(bank,source,pulse,dictionary,model,aj,repeat=None,features=None,rhythm=None,**opt):
    d,g=evidence(bank,source,pulse,dictionary,model,aj,repeat,**(features or {}))
    lead,choir=vocal_lines(d,g,pulse,**opt)
    return assemble(lead,choir,d,pulse,**(rhythm or {}))
