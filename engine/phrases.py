"""Phrase-level participation model, using only the detected pitch field."""
import numpy as np
from scipy.special import expit
from scipy.ndimage import maximum_filter1d as mx
from section import P,clip,smooth,shift
def confidence(raw,net,level,pulse,*,support=.55,offset=.36):
    # Compare lower and upper staff participation with a soft moving
    # register separator. Relative support is useful in overlapping ranges.
    z=raw['pitch']
    center=.5*(raw['registers'][1]+raw['registers'][2])
    p=expit(net['choir']-.61)
    voice=expit(net['staff'][:,:4]-.87)
    sharp=clip((z-.11)/.58)
    order=expit((P-center-.1)/1.62)
    upper=np.stack((order,1-order),0)
    salience=(1.-support)*sharp+support*p
    if level is not None:
        harmonic=level['pitch']
        salience+=.23*(harmonic-.39)*clip((salience-.09)/.38)
    salience=clip(salience-.3*(mx(salience,3,axis=-1)-salience))
    independent=(salience[:,None]*upper[None])
    strongest=np.sort(independent,axis=2)
    simple=.72*strongest[:,:,-1]+.28*strongest[:,:,-2]
    score=voice.max(-1)
    model=np.stack((score[:,:2].mean(1),score[:,2:].mean(1)),axis=1)
    # Use a weak interpolation through consonants, without treating a
    # loud bass under a silent choir as evidence that the chorus continues.
    credit=.43*simple+.57*model
    short=smooth(credit,1.35)
    long=smooth(credit,4.15)
    active=.37*short+.44*credit+.19*long
    opp=active[:,::-1]
    dominance=expit((opp-active-.20)/.102)
    weak=expit((offset-active)/.099)
    missing=weak*(.40+.60*dominance)
    silent=clip((offset+.08-long.max(-1))/.34)*clip((.59-short.max(-1))/.39)
    step=np.minimum(1.,np.maximum(0.,.52*score+.48*smooth(score,1.14)))
    rest=expit((offset-.11-step)/.125)
    later=smooth(rest,1.43)
    return dict(silent=silent,missing=missing,rest=.60*rest+.40*later,act=active,one=salience)
def apply(d,raw,g,net,level,pulse,*,strength=.25,individual=.14,activity=.28,offset=.36,
          acoustic=.0,direction=.0,support=.55,suppression=.0):
    cues=confidence(raw,net,level,pulse,support=support,offset=offset)
    d['activity']=d['activity']*(1-activity*cues['silent'])
    d['texture']=d['texture']+strength*np.minimum(1.,cues['missing']*1.60)
    d['staff']=d['staff']-individual*cues['rest'][:,:,None]
    if acoustic and level is not None:
        value=level['pitch'].copy()
        primary=clip((d['pitch']-.01)/.37)
        value-=.10*level['other']*(1-level['root'])
        diff=(value-.36)
        d['pitch']=d['pitch']+acoustic*diff*primary
        # Use local offset between harmonic and profile-resolved peaks.
        baseline=mx(value,5,axis=1)
        d['pitch']+=direction*(value-baseline)*primary
    if suppression:
        soft=cues['one']
        caution=clip((.54-soft)/.47)*clip((.67-d['pitch'])/.50)
        d['pitch']=d['pitch']-caution*suppression
    return d,g
