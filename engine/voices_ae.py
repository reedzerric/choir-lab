"""Independent polyphonic observations for stereo accompanied choir.

Inputs are a WAV and nominal tuning estimated from that same recording.
No score, supplied lyrics, preset tempos or musical sequences. Inference
uses the ordinary synthetic-spectrum pitch MLP on filtered spectra.
"""
from pathlib import Path
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d as _gauss, maximum_filter1d as _mx, minimum_filter1d as _mn
from scipy.special import expit
from pitch_model import PITCH, run, BINS, BOTTOM
from pitch_infer import features, DT

PARTS=('S','A','T','B')
def _avg(v,s):
    return _gauss(v,s/DT,axis=0,mode='nearest')
def _clip(v):
    return np.clip(v,0.,1.)
def _db(v):
    return 10*np.log10(np.maximum(v,1.e-12))
def _runs(v):
    return np.flatnonzero(np.diff(np.r_[0,v,0])).reshape(-1,2)
def _max(v,w):
    return _mx(v,int(w),axis=0,mode='nearest')

def _filter(x,df):
    """Estimate short-term phase drift, center-to-side ratio and tonal excess.

    Comparing both phase and tuning avoids vetoing a singer merely because
    their instantaneous pitch is in tune. Percussive bass has little excess
    over its local noise floor and very little coherent overtone motion.
    """
    l,r=x.transpose(2,0,1)
    mid=.5*(l+r)
    mono=abs(mid)**2
    side=abs(.5*(l-r))**2
    m=_avg(mono,.04)+1.e-9
    s=_avg(side,.04)+1.e-9
    ratio=_db(m/s)
    broad=_db(_gauss(m,3,axis=1)/_gauss(s,3,axis=1))
    hz=np.arange(m.shape[1],dtype='f')*df
    prev=np.roll(mid,1,axis=0)
    nxt=np.roll(mid,-1,axis=0)
    corr=_avg(nxt*prev.conj(),.064)
    corr/=_avg(.5*(abs(prev)**2+abs(nxt)**2),.064)+1.e-9
    lag=2*DT
    fhz=hz+np.angle(corr*np.exp(-2j*np.pi*lag*hz))/(2*np.pi*lag)
    semitones=12*np.log2(np.maximum(fhz,20.)/440.)
    error=abs(semitones-np.rint(semitones))
    stable=expit((abs(corr)-.80)*19)*expit((.115-error)*50)
    ambient=expit((7.-broad)*.75)
    central=expit((broad-20.)*.53)
    mag=np.sqrt(mono)
    floor=np.sqrt(_gauss(_avg(mono,.03),10,axis=1)+1.e-10)
    local_contrast=_clip((mag/floor-.4)*.65)
    residual=((1.-stable)**2+.05)*(.05+.95*local_contrast)
    highpass=expit((hz-125.)*.13)
    voice=(.11+.89*(1.-ambient))*residual*mag*highpass
    lead=voice*(.055+.945*central)
    choir=voice*(1.-.962*central)
    # Centered overtones are a more reliable sign of a close solo mic
    # than a single centered fundamental, which often belongs to a bass.
    band=(hz>=490.)&(hz<3200.)
    smoothed=_avg(mono,.02)[:,band]
    peaks=((smoothed>np.roll(smoothed,-1,axis=1))&
           (smoothed>np.roll(smoothed,1,axis=1)))
    salience=voice[:,band]**1.7*peaks
    centered=_clip((ratio[:,band]-17.)/9.)
    upper=salience.sum(1)
    close=(salience*centered).sum(1)
    unison=(salience*(1.-centered)).sum(1)
    lift=np.clip((hz/350.)**.44,.8,2.25)
    return (voice*lift,lead*lift,choir*lift),np.stack((upper,close,unison),axis=1)

def _periodicity(audio,frames,rate):
    """Estimate a solo period from its short-window harmonic structure.

    The real part of the inverse spectrum at a candidate pitch period
    detects an entire harmonic family. The frequency whitening helps stop
    one unusually loud overtone from attracting the track an octave up.
    """
    width=round(.096*rate)
    hop=round(rate*DT)
    nfft=2048
    view=np.lib.stride_tricks.sliding_window_view(audio,width,axis=0)[::hop]
    hz=np.arange(nfft//2+1,dtype='f')*rate/nfft
    grid=PITCH[:,None]+np.linspace(-.45,.45,5)
    fundamental=440*2**((grid.ravel()-69)/12.)
    phase=np.cos(2*np.pi*hz[:,None]/fundamental).astype('f')
    band=_clip((hz-90)/100)*_clip((4300-hz)/1200)
    weight=band*np.clip((hz/700.)**.35,.5,1.72)
    window=np.hanning(width).astype('f')
    contour=np.empty((frames,len(PITCH)),'f')
    center=np.empty(frames,'f')
    total=np.empty(frames,'f')
    for i in range(0,frames,192):
        sl=slice(i,min(frames,i+192))
        l,r=rfft(view[sl]*window,nfft,workers=1).transpose(1,0,2)
        m=abs(.5*(l+r))**2
        s=abs(.5*(l-r))**2
        ratio=_db((_gauss(m,2.,axis=1)+1.e-8)/(_gauss(s,2.,axis=1)+1.e-8))
        raw=np.sqrt(m+1.e-9)*weight
        lift=(_gauss(raw**2,30,axis=1)+1.e-5)**.20
        power=(raw+1.e-8)**1.25/lift*expit((ratio-6.)*.75)
        mono=power*expit((ratio-19.5)*.50)
        center[sl]=mono.sum(1)
        total[sl]=power.sum(1)
        score=(mono@phase)/(mono.sum(1,keepdims=True)+1.e-6)
        contour[sl]=score.reshape(len(score),len(PITCH),-1).max(2)
    fraction=_avg(center,.065)/(_avg(total,.065)+1.e-6)
    level=_db(_avg(center,.065)/(np.percentile(center,90)+1.e-6))
    return dict(periodicity=contour,close_fraction=fraction,close_db=level)

def _wave(folder,shift):
    rate=10000
    sr,x=wavfile.read(folder/'choir.wav',mmap=True)
    if x.ndim==1:x=x[:,None]
    if x.shape[1]==1:x=np.repeat(x,2,axis=1)
    y=resample_poly(x[:,:2].astype('f'),rate,sr,axis=0)
    y/=max(1.e-8,float(abs(y).max()))
    nfft=4096
    width=round(.215*rate)
    y=np.pad(y,((width//2,width//2+round(rate*DT)),(0,0)))
    view=np.lib.stride_tricks.sliding_window_view(y,width,axis=0)[::round(rate*DT)]
    frames=len(shift)
    if abs(len(view)-frames)>3:raise ValueError('WAV and evidence durations disagree')
    solo=_periodicity(y[width//2-round(.048*rate):],frames,rate)
    bank=np.empty((3,frames,nfft//2+1),'f')
    stereo=np.empty((frames,3),'f')
    win=np.hanning(width).astype('f')
    for i in range(0,frames,256):
        left=max(0,i-10)
        right=min(frames,i+266)
        sl=slice(i,min(i+256,frames))
        use=slice(i-left,sl.stop-left)
        stft=rfft(view[left:right]*win,nfft,workers=1).transpose(0,2,1)
        maps,info=_filter(stft,rate/nfft)
        for k,v in enumerate(maps):
            bank[k,sl]=v[use]
        stereo[sl]=info[use]
    return bank,stereo,rate/nfft,solo

def _partials(bank):
    # Preserve information lost by thresholding one pitch per semitone.
    p=PITCH
    h=np.arange(1,9)
    ix=np.rint(((p[:,None]+12*np.log2(h)-BOTTOM)*BINS)).astype(int)
    hit=_mx(bank,5,axis=1)[:,ix]
    valid=ix<bank.shape[1]
    hit=np.where(valid,hit,-1.)
    return hit

def _activity(stereo):
    total,lead,choir=_avg(stereo,.09).T
    baseline=max(1.e-8,float(np.percentile(total,88)))
    vol=_db(total/baseline)
    central=lead/(total+.000001*baseline)
    choir_db=_db(choir/baseline)
    close_db=_db(lead/baseline)
    # Weak vowels linking two strong ones may still carry a real pitch.
    voice=_clip((vol+16.)/8.)
    ensemble=_clip((choir_db+16.)/8.)
    close=_clip((central-.14)/.27)*_clip((close_db+18.)/8.)
    close*=.35+.65*_clip((_avg(close,.42)-.09)/.28)
    choir=ensemble*_clip((.82-central)/.48)
    return dict(voice_mix=voice,lead_mix=close,choir_mix=choir,
                voice_db=vol,choir_db=choir_db,lead_db=close_db,
                centered=central)

def analyze(folder):
    """Return pitch evidence and source region evidence on a 40 ms grid."""
    folder=Path(folder)
    with np.load(folder/'evidence.npz') as d:
        shift=d['shift']
        scale=d['scale']
        raw=d['raw']
    spectral,stereo,df,period=_wave(folder,shift)
    result=_activity(stereo)
    result.update(period)
    result.update(scale=scale,raw=raw,stereo=stereo)
    for name,mag in zip(('sung','lead','choir'),spectral):
        spec,level=features(mag,df,shift)
        result[name]=run(spec)
        result[name+'_level']=level
        result[name+'_partials']=_partials(spec)
    return result

def _source_gates(d,source):
    center=d['centered']
    vol=d['voice_db']
    choir_db=d['choir_db']
    solo=d['lead_mix']
    direct=source['frames']['lead']
    fraction=d.get('close_fraction',center)
    level=d.get('close_db',d['lead_db']+5.)
    dry=_clip((fraction-.215)/.205)*_clip((level+12.)/6.)
    # Link locally masked stretches across simultaneous backing responses.
    anchor=_clip((_avg(np.maximum(solo,dry*direct),.92)-.092)/.24)
    lead=np.maximum.reduce([dry,.93*solo,.86*direct*anchor*_clip((level+10.)/6.)])
    lead*=.07+.93*anchor
    lead*=_clip((d['lead_db']+35.)/11.)
    choir=np.maximum(d['choir_mix'],.77*_clip((choir_db+18.5)/8.)*
                     _clip((.81-center)/.44))
    choir=np.maximum(choir,.71*_max(choir,7)*_clip((vol+24.)/9.))
    # A percussive click can survive spatial masking. Look for weak
    # upper-partial activity and a lack of moving high overtones together.
    percussion=source['frames'].get('percussive',np.zeros_like(choir))
    weak=_clip((-d['lead_db']-21.)/8.)*_clip((-vol-5.5)/5.)
    choir*=1.-.88*weak*_avg(percussion,.12)
    choir*=1.-.77*_clip((fraction-.32)/.30)*_clip((-choir_db-7.)/6.)*lead
    return _avg(lead,.075),_avg(choir,.065)

def _pitch(d,source,lead=False):
    name='lead' if lead else 'choir'
    p=d[name]
    part=_clip((d[name+'_partials']+.34)/1.10)
    upper=part[:,:,1:]@np.array([.30,.23,.17,.10,.08,.07,.05],dtype='f')
    root=part[:,:,0]
    if lead:
        z=.46*p+.26*root+.15*upper+.13*source['lead']
        z+=.075*(d['sung']-.45)
        z+=.095*(source['lead']-.50)
    else:
        fixed=_clip((source['stationary']-.52)/.4)
        z=.43*p+.12*d['sung']+.15*d['raw']+.20*root+.10*upper
        z+=.105*(source['vocal']-.40)-.15*fixed*(1.-.68*p)
        z-=.21*_clip((source['lead']-.55)/.37)*d['lead_mix'][:,None]
        # The spatial filter may remove a wide-panned bass. Where the
        # unfiltered fundamental moves, recover it without its fixed octave.
        bassmask=_clip((59.-PITCH)/9.)*_clip((PITCH-40.)/5.)
        low=d['raw']*(1.-fixed)*(.45+.55*source['vocal'])
        z=np.maximum(z,.78*low*bassmask+.11*upper)
        z-=.12*source.get('transient',0.)+.12*source.get('electrical',0.)
    z-=.50*(_mx(z,3,axis=1)-z)
    z+=.15*(d['scale']-.71)
    z-=.15*_clip((46.-PITCH)/5.)
    z-=.18*_clip((PITCH-76.)/5.)
    z=_avg(z,.05)
    if lead and 'periodicity' in d:
        period=d['periodicity']
        z=.62*z+.38*_clip((period-.15)/.61)+.23*(d['scale']-.78)
        z-=.13*_clip((.46-period)/.3)
    return z

def _corroborate(z,d,source,q):
    """Combine short-window phase filtering with longer spatial estimates.

    The spatial filter is particularly useful where one octave of a
    sustained line is obscured by a fixed instrument in the shorter window.
    A match in another phrase alone can never create a pitch.
    """
    root=q['root']
    fixed=q['fixed']
    octave=q['octave'].copy()
    octave[:,12:]=np.maximum(octave[:,12:],q['octave'][:,:-12])
    direct=_clip((source['lead']-.55)/.37)*d['lead_mix'][:,None]
    observed=.65*q['pitch']+.35*_avg(q['pitch'],.085)
    evidence=observed+.092*(root-.46)+.08*(d['scale']-.66)
    evidence-=.10*fixed+.105*direct
    confidence=_clip((evidence-.33)/.32)*_clip(d['scale']+.5)
    low=_clip((65.-PITCH)/14.)[None,:]
    weight=.20+.17*low
    mixed=(1.-weight)*z+weight*evidence
    rescue=.88*evidence-.09*(1.-low)+.04*octave
    rescue-=.14*_clip((.23-z)/.31)
    rescue+=.07*_clip((root-.5)/.46)
    merged=mixed+confidence*np.maximum(0.,rescue-mixed)
    return merged+.035*octave-.035*fixed

def _texture(z,d,source,q,registers):
    """Estimate when one section pair plausibly rests through a response.

    Compare moving, non-instrumental fundamentals in overlapping lower
    and upper registers. A long-window test protects short weak vowels.
    This only reduces the likelihood of unsupported assignments.
    """
    if q is None:
        return np.zeros((len(z),2)),np.zeros_like(z),np.zeros_like(z)
    pivot=.5*(registers[1]+registers[2])
    root=np.exp((d['choir_partials'][:,:,0]-1.)/.41)
    energy=source['energy']
    amp=np.sqrt(energy/(energy.max(1,keepdims=True)+1.e-10))
    weight=_clip(.64*z+.36*q['pitch'])**1.8
    weight*=source['vocal']*(1.-_clip(q['fixed']))**1.2
    strength=(np.sqrt(amp*root)+.56*q['root'])*weight
    upper=_avg((strength*_clip((PITCH-pivot+2.)/6.)).max(1),.35)
    lower=_avg((strength*_clip((pivot+1.-PITCH)/5.)).max(1),.35)
    def absence(target,other):
        ratio=target/(target+other+.005)
        brief=_clip((.235-ratio)/.17)*_clip((.19-target)/.14)*_clip((other-.10)/.20)
        long=_clip((_avg(brief,.86)-.21)/.34)
        smoothed=_avg(brief,.37)
        return np.maximum(brief*long,smoothed*long)
    gap=np.column_stack((absence(upper,lower),absence(lower,upper)))
    shared=_avg(q['shared']-.15*q['fixed'],.08)
    octave=_avg(q['octave'],.08)
    return gap,shared,octave

def _events(event_data,frames,source):
    events=np.zeros(frames)
    for row in (event_data or {}).get('events',[]):
        t=int(round(row['time']/DT))
        if 0<=t<frames:
            events[t]=max(events[t],row.get(source,0.))
    return _mx(events,3)

def _guided(events,solo,choir,z,source,pulse=None):
    """Use optional pulse observations as a second source activity estimate.

    The interpolated source prior can mute unsupported piano spill or
    raise partially masked backing. Only measured F0s enter the decoder.
    """
    n=len(solo)
    close=_events(events,n,'lead')
    group=_events(events,n,'back')
    if pulse is None or len(pulse.get('grid',()))<2:
        return solo,choir,close,group
    grid=np.asarray(pulse['grid'])
    center=.5*(grid[:-1]+grid[1:])
    time=np.arange(n)*DT
    def component(role,attacks):
        occupancy=np.interp(time,center,pulse[role])
        strength=pulse.get(role+'_attack')
        if strength is not None:
            index=np.rint(grid[:-1]/DT).astype(int)
            keep=(index>=0)&(index<n)
            raw=np.zeros(n)
            np.maximum.at(raw,index[keep],np.asarray(strength)[keep])
            attacks=np.maximum(attacks,.74*_max(raw,3))
        return occupancy,attacks
    lead,close=component('lead',close)
    voices,group=component('choir',group)
    peak=_avg(np.maximum(0.,z),.085)
    vocal=_avg((peak*source['vocal']).max(1),.12)
    trust=_clip((vocal-.24)/.32)
    low=_clip((.49-voices)/.35)
    high=_clip((voices-.62)/.30)
    choir=choir+.80*low*(voices-choir)*(.1+.9*(1.-trust))
    choir+=.75*high*np.maximum(0.,voices-choir)*trust*(1.-.34*lead)
    solo=solo+.28*np.maximum(0.,lead-solo)-.22*np.maximum(0.,solo-lead)
    return solo,choir,close,group

def _lead_support(z,d,source):
    """A sustained dry F0 may be chromatic in the prevailing local key."""
    if 'periodicity' not in d:return z
    dry=np.minimum(d['raw'],d['lead'])*source['lead']
    agreement=_clip((_avg(dry,.12)-.36)/.46)
    periodic=_clip((_avg(d['periodicity'],.10)-.10)/.20)
    return z+.28*agreement*(1.35-d['scale'])*periodic

def _rapid(z,local,d,source,q,activity,attacks):
    """Compensate for temporal pooling of short-lived, corroborated pitches.

    Applied only during joint decoding, never to the confidence audit.
    Any peak boost requires the short and long spatial estimates to agree.
    """
    fast=_avg(z,.045)
    slow=_avg(z,.18)
    if q is None:return np.zeros_like(z)
    seen=_clip((np.minimum(local,q['pitch'])-.32)/.34)
    seen*=_clip((source['vocal']-.42)/.36)*(1.-.65*q['fixed'])
    seen*=_clip((d['scale']+.2)/.7)*(.25+.75*_clip((d['raw']-.14)/.32))
    recent=_mx(attacks,6,origin=2)
    gain=.4+1.25*_clip(.18+recent)
    gain*=_clip((activity-.30)/.33)
    peak=np.minimum(.21,np.maximum(0.,fast-slow-.03)*seen)
    return peak*gain[:,None]*_clip((.68-source['instrument'])/.40)

def _masked(z,d,source,activity,solo):
    """Preserve ensemble pitches lost to strong filtering in a loud chord.

    A momentary loss of separated F0s during a loud ensemble vowel can
    correspond to several visible, independently voiced raw fundamentals.
    Favor those raw ridges only while the residual is unusually sparse.
    The user recording supplies each recovered pitch.
    """
    power=_avg(z,.085)
    count=(_clip((power-.30)/.22)*(power>=_mx(power,3,axis=1))).sum(1)
    loud=np.minimum(1.-solo,_clip((activity-.69)/.25))
    poor=_clip((2.6-_avg(count,.11))/1.34)
    sparse=_max(loud*poor,5)
    active=_avg(d['raw'],.07)
    band=_clip((PITCH-41.)/9.)*_clip((78.-PITCH)/6.)
    seen=_clip((active-.13)/.37)*_clip(d['scale']+.12)*band
    seen*=_clip((_avg(source['vocal'],.12)-.06)/.32)
    seen*=1.-_clip(source.get('electrical',0.)+source.get('transient',0.))
    dense=_clip((_avg(seen.sum(1),.12)-1.5)/.66)
    return .58*np.maximum(0.,.81-z)*sparse[:,None]*dense[:,None]*seen

def _track_solo(z,activity,attacks,reference=None):
    # A solo uses exactly one F0 at a time. Slides across semitones cost
    # less during a measured attack, never create a second simultaneous note.
    states=np.r_[0,PITCH]
    steps=abs(states[:,None]-states[None,:])
    cost=(steps>0)*(1.34+.14*np.minimum(steps,12)+.12*np.maximum(0,steps-5))
    cost[0,1:]=1.25
    cost[1:,0]=1.25
    original=z if reference is None else reference
    use=(activity>.69)&(original.max(1)>.73)
    confident=PITCH[original[use].argmax(1)]
    center=np.median(confident) if len(confident) else np.median(PITCH)
    width=max(4.,1.48*np.median(abs(confident-center))) if len(confident) else 9.
    prior=(.90-.60*_clip((z-.50)/.40))*.15*((PITCH-center)/width)**2
    emissions=(z-.41-prior)*2.75+1.3*(activity[:,None]-.65)
    emissions-=1.32*_clip((.52-activity[:,None])/.30)
    emissions=np.column_stack((np.zeros(len(z)),emissions))
    back=np.zeros_like(emissions,dtype=np.int16)
    prev=np.zeros(len(states))
    for i,row in enumerate(emissions):
        m=prev[:,None]-cost*(1.-.30*attacks[i])
        back[i]=np.argmax(m,axis=0)
        prev=m.max(0)+row
    j=int(np.argmax(prev))
    pitches=np.zeros(len(z),int)
    for i in range(len(z)-1,-1,-1):
        pitches[i]=states[j]
        j=back[i,j]
    return pitches

@lru_cache(maxsize=1)
def _templates(maximum=8):
    """Enumerate ordered SATB, including rests and adjacent unisons."""
    from itertools import combinations_with_replacement
    result={}
    for n in range(1,maximum+1):
        groups=[(0,0,0,0)]
        for count in range(1,5):
            for voices in combinations(range(4),count):
                for ix in combinations_with_replacement(range(1,n+1),count):
                    row=[0]*4
                    for j,v in zip(voices,ix):row[j]=v
                    if ((row[1] and row[1]==row[2]) or
                        (row[0] and row[0]==row[2]) or (row[1] and row[1]==row[3])
                        or (row[0] and row[0]==row[3])):
                        continue
                    groups.append(tuple(row))
        result[n]=np.asarray(groups,dtype=int)
    return result

def _registers(z,activity):
    """Estimate a quartet center from locally reliable four-note spans.

    Ranking only the four strongest distinct fundamentals limits the
    influence of occasional high overtones and low percussive notes.
    A narrow range or sparse texture gives little information on seating.
    """
    baseline=np.array([70.,64.,57.,50.])
    power=_avg(z,.125)
    valid=(power>=_mx(power,3,axis=1))&(power>.46)
    good=(valid.sum(1)>=4)&(activity>.61)
    if good.sum()<15:return baseline
    order=np.argsort(-np.where(valid[good],power[good],0.),axis=1)[:,:4]
    quartet=np.sort(PITCH[order],axis=1)[:,::-1]
    span=quartet[:,0]-quartet[:,-1]
    broad=quartet[(span>=12)&(span<=32)]
    if len(broad)<15:return baseline
    observed=np.median(broad,axis=0)
    # Broad historical ranges are weakly regularized. Move them jointly
    # to follow the observed tessitura, then adapt the interior spacing.
    displacement=float(np.clip(np.median((broad[:,0]+broad[:,-1])*.5)-61.,-5.,5.))
    center=baseline+displacement
    adapted=center+.24*np.clip(observed-center,-3.,3.)
    return adapted

def _sonorities(p,gate,density,tmpl,beam,threshold,unison,centers,gap,shared,octave):
    ids=np.flatnonzero((p>=.19)&(p>=_mx(p,3)-.055)&(PITCH>=39)&(PITCH<=81))
    if not len(ids) or gate<.26:
        return np.zeros((1,4),int),np.zeros(1)
    ids=np.sort(ids[np.argsort(-p[ids])[:8]])[::-1]
    index=tmpl[len(ids)]
    notes=np.r_[0,PITCH[ids]][index]
    support=np.r_[0.,p[ids]][index]
    active=notes>0
    distinct=active.copy()
    distinct[:,1:]&=(notes[:,:-1]!=notes[:,1:])
    own=active&~distinct
    spread=np.array([6.,6.,6.,6.5])
    register=.20*((notes-centers)/spread)**2
    register+=.32*np.maximum(0,abs(notes-centers)-9.)
    score=(((support-threshold)*4.4+np.minimum(.0,(gate-.66)*2.85))*distinct).sum(1)
    score-=np.sum(register*active,axis=1)
    score-=1.67*(active[:,:2].sum(1)*gap[0]+active[:,2:].sum(1)*gap[1])
    count=active.sum(1)
    # A repeated pitch has only one acoustic likelihood. An octave can
    # support two independently measured F0s, each doubled within its section.
    duplicate=np.r_[0.,shared[ids]][index]
    score+=np.sum((unison+.30*(support-.65)+.28*duplicate-.61*(1.-gate))*own,axis=1)
    score+=density*gate*(.12*(count>=2)+.14*(count>=3)+.37*(count==4))
    score-=.38*((count>1)&((active[:,0]&~active[:,1]&active[:,2])|
                          (active[:,1]&~active[:,2]&active[:,3])))
    for j,k in combinations(range(4),2):
        both=active[:,j]&active[:,k]
        interval=notes[:,j]-notes[:,k]
        score-=both*((interval==1)*1.66+((interval%12)==11)*.20+((interval%12)==1)*.13)
        classes=interval%12
        score+=both*(.045*((classes==3)|(classes==4)|(classes==5)|(classes==7)|
                           (classes==8)|(classes==9))-.10*(classes==6))
        if k==j+1:
            score-=both*.16*np.maximum(0,interval-(10 if k<3 else 14))
        if (j,k) in ((0,2),(1,3)):
            strength=np.r_[0.,octave[ids]][index[:,k]]
            score+=(.11+.28*strength)*(interval==12)*both
    upperpair=active[:,0]&(notes[:,0]==notes[:,1])
    lowerpair=active[:,2]&(notes[:,2]==notes[:,3])
    score+=.54*upperpair*lowerpair*(notes[:,0]-notes[:,2]==12)*gate
    best=np.argsort(-score,kind='stable')[:beam]
    if 0 not in best:best[-1]=0
    return notes[best],score[best]

def _joint(z,activity,attacks,threshold=.39,unison=.16,beam=58,registers=None,
           texture=None):
    # Max-sum decoding. Candidate emissions are evaluated only once for
    # a shared F0. State transitions preserve singer identity across releases.
    tmpl=_templates()
    hop=2
    smoothed=.69*_avg(z,.07)+.31*_avg(z,.16)
    reach=_max(z,5)
    salience=.82*smoothed+.18*reach
    level=_avg(activity,.085)
    centers=_registers(z,activity) if registers is None else registers
    gap,shared,octave=(texture if texture is not None else
                       (np.zeros((len(z),2)),np.zeros_like(z),np.zeros_like(z)))
    # When independent fundamentals stay present across several attacks,
    # don't repeatedly shed an inner part during individual short consonants.
    count=(_clip((salience-.30)/.31)*(salience==_mx(salience,3,axis=1))).sum(1)
    density=_clip((_avg(count*level,.85)-1.45)/1.50)
    index=np.arange(0,len(z),hop)
    old=np.zeros((1,4),int)
    prev=np.array([0.])
    record=[]
    for i in index:
        notes,score=_sonorities(salience[i],level[i],density[i],tmpl,beam,
                               threshold,unison,centers,gap[i],shared[i],octave[i])
        step=abs(old[:,None,:]-notes[None,:,:])
        change=(step>0)
        release=(old[:,None,:]==0)|(notes[None,:,:]==0)
        costs=np.where(release,1.09,.85+.147*step+.21*np.maximum(0,step-6))
        cost=((change*costs).sum(2)-.17*np.maximum(0,change.sum(2)-1))
        attack=attacks[max(0,i-3):min(len(attacks),i+1)].max()
        cost*=1.-.39*attack
        matrix=prev[:,None]-cost
        best=matrix.argmax(0)
        prev=score+matrix.max(0)
        old=notes
        record.append((notes,best))
    state=int(prev.argmax())
    path=np.zeros((len(index),4),int)
    for j in range(len(index)-1,-1,-1):
        notes,best=record[j]
        path[j]=notes[state]
        state=best[state]
    return path[np.minimum((np.arange(len(z))+hop//2)//hop,len(index)-1)]

def _repair(track,z,scale,attacks):
    """Collapse short unstable approaches and fill very short dropped spans.

    Repairs can only use an immediately adjacent pitch of this exact part.
    Do not bridge an actual measured attack or introduce a crossing.
    """
    out=track.copy()
    for k,x in enumerate(track.T):
        edge=np.flatnonzero(np.diff(np.r_[-1,x,-1]))
        for a,b in zip(edge[1:-2],edge[2:-1]):
            n=b-a
            if n>7:continue
            left,cur,right=x[a-1],x[a],x[b]
            if not cur:
                if left!=right or n>3 or not left:continue
                if attacks[a:b+1].max()>.68:continue
                target=left
            else:
                offkey=scale[a:b,cur-PITCH[0]].mean()<.26
                tone=z[a:b,cur-PITCH[0]].mean()
                if n>=5 and not offkey:continue
                if left==right and left and (offkey or tone<.43 or n<=2):
                    target=left
                elif offkey or n<=2:
                    choices=[p for p in (left,right) if p and abs(p-cur)<=2]
                    if not choices:continue
                    def priority(p):
                        c=p-PITCH[0]
                        return z[a:b,c].mean()+.17*scale[a:b,c].mean()-.11*abs(p-cur)
                    target=max(choices,key=priority)
                    if n>=5 and (tone-priority(target)>.32 or attacks[a:b].max()>.48):
                        continue
                else:continue
            if k and (out[a:b,:k]>0).any():
                if np.any((out[a:b,:k]>0)&(out[a:b,:k]<target)):continue
            if k+1<track.shape[1] and np.any(out[a:b,k+1:]>target):continue
            out[a:b,k]=target
    return out

def _divisi(out,track,lead,z,activity,d,source):
    """Restore sustained simultaneous tones hidden by a single SATB slot.

    A fifth pitch must have its own full-mixture and residual evidence and
    persist through more than a glissando or brief crossover. Never create
    a harmony from an inferred chord label.
    """
    raw=d['raw']
    level=_avg(.45*z+.35*raw+.20*source['vocal'],.13)
    moving=_avg(z,.16)
    fixed=_avg(source['instrument'],.18)
    original=_avg(raw,.13)
    base=(level>=.63)&(moving>.47)&(original>.40)&(fixed<.61)
    # For a long-held sonority, the two simultaneous tones may alternate
    # dominance in the residual, even while both raw ridges remain.
    held=(_avg(raw,.42)>.80)&(_avg(z,.42)>.45)&(_avg(source['vocal'],.36)>.38)
    base=(base|held)&(activity[:,None]>.52)
    mask=_mn(_max(base,9),9,axis=0)&(activity[:,None]>.35)
    proposed=[]
    for j,m in enumerate(PITCH):
        spans=_runs(mask[:,j])
        for (start,left),(right,end) in zip(spans,spans[1:]):
            if right-left>13 or min(left-start,end-right)<12:continue
            dip=slice(left,right)
            context=track[left-3:right+3]
            steady=(np.min(context,axis=0)>0)&(np.ptp(context,axis=0)==0)
            if steady.sum()<3:continue
            if (np.min(activity[dip])>.42 and np.mean(z[dip,j])>.43
                    and np.mean(raw[dip,j])>.24 and np.mean(source['vocal'][dip,j])>.33
                    and np.min((track[dip]>0).sum(1))>=3):
                mask[dip,j]=True
        for a,b in _runs(mask[:,j]):
            if b-a<9 or b-a>len(track):continue
            same=track[a:b]==m
            absent=~same.any(1)
            if absent.sum()<6:continue
            nearby=abs(track[a:b]-m)==1
            if nearby[absent].any(1).mean()>.23:continue
            if (abs(lead[a:b]-m)<=1).mean()>.28:continue
            full=(track[a:b]>0).sum(1)
            if (full>=3).mean()<.73:continue
            if d['scale'][a:b,j].mean()<.48:continue
            if (level[a:b,j].mean()<.61 or source['vocal'][a:b,j].mean()<.41):continue
            if (original[a:b,j].mean()<.59 and b-a<16):continue
            if (fixed[a:b,j].mean()>.48 and b-a<25):continue
            if same.sum():
                part=PARTS[np.argmax(same.sum(0))]
            else:
                # Assign by the nearest active section, with a small
                # ordinary-tessitura prior and continuity at either end.
                cost=np.where(track[a:b],abs(track[a:b]-m),9.).mean(0)
                cost+=.38*abs(m-np.array([70,64,57,50]))
                before=track[max(0,a-5):a]
                after=track[b:b+5]
                cost-=2.*((before==m).any(0)|(after==m).any(0))
                part=PARTS[int(cost.argmin())]
            if part=='S' and not same.sum():part='S2'
            row=dict(part=part,midi=int(m),start=round(float(a)*DT,3),
                     end=round(float(b)*DT,3))
            proposed.append(row)
    if not proposed:return out,[]
    merged=[]
    for n in sorted(out+proposed,key=lambda v:(v['part'],v['midi'],v['start'])):
        if (merged and merged[-1]['part']==n['part'] and merged[-1]['midi']==n['midi']
                and merged[-1]['end']>=n['start']):
            merged[-1]['end']=max(merged[-1]['end'],n['end'])
        else:merged.append(dict(n))
    return merged,proposed

def _notes(track,parts):
    out=[]
    for part,x in zip(parts,track.T):
        edge=np.flatnonzero(np.diff(np.r_[0,x,0]))
        for i,j in zip(edge,edge[1:]):
            if x[i] and j-i>=3:
                out.append(dict(part=part,midi=int(x[i]),start=round(float(i)*DT,3),
                                end=round(float(j)*DT,3)))
    return out

def _regions(v):
    return [[round(float(a)*DT,3),round(float(b)*DT,3)] for a,b in _runs(_avg(v,.16)>.42)]

def prepare(folder,*,bank=None,source=None,events=None,dictionary=None,
            use_dictionary=True):
    """Return reusable keyword arguments for one or many calls to infer().

    Never modifies supplied banks. Set use_dictionary=False to bypass
    repeated-source inference, even when a dictionary was provided.
    """
    if source is None:
        import sources_ad
        source=sources_ad.analyze(folder)
    if source['profile']>=.45 and source['stereo']>=.035:
        if bank is None:bank=analyze(folder)
        if events is None:
            import rhythms_af
            events=rhythms_af.events(folder)
        if use_dictionary and dictionary is None:
            import dictionary_ad
            dictionary=dictionary_ad.analyze(folder,source=source)
    return dict(bank=bank,source=source,events=events,dictionary=dictionary,
                use_dictionary=use_dictionary)

def infer(notes,folder,*,bank=None,source=None,events=None,dictionary=None,
          use_dictionary=True,threshold=.39,unison=.16,beam=58,
          rapid=True,recover=True,pulse=None):
    """Decode a close solo and four ordered sections with sustained divisi.

    For a recording without a stable accompaniment or stereo image, preserve
    the caller's existing draft. Reuse banks with infer(notes,folder,**banks)
    where banks=prepare(folder). Each component is also optional individually.
    A precomputed pulse_ag.analyze result may be supplied as pulse.
    """
    banks=prepare(folder,bank=bank,source=source,events=events,dictionary=dictionary,
                  use_dictionary=use_dictionary)
    source=banks['source']
    if source['profile']<.45 or source['stereo']<.035:
        return [dict(n) for n in notes],dict(method='bypass',profile=float(source['profile']))
    d=banks['bank']
    events=banks['events']
    q=banks['dictionary'] if use_dictionary else None
    solo,choir=_source_gates(d,source)
    direct=_pitch(d,source,True)
    lead_pitch=_lead_support(direct,d,source)
    choir_pitch=_pitch(d,source)
    local=choir_pitch
    if q is not None:choir_pitch=_corroborate(choir_pitch,d,source,q)
    solo,choir,lead_attacks,choir_attacks=_guided(events,solo,choir,choir_pitch,source,pulse)
    lead_track=_track_solo(lead_pitch,solo,lead_attacks,reference=direct)
    lead_track=_repair(lead_track[:,None],lead_pitch,d['scale'],lead_attacks)[:,0]
    rows=np.arange(len(choir))
    keys=np.clip(lead_track-PITCH[0],0,len(PITCH)-1)
    choir_pitch[rows,keys]-=(lead_track>0)*solo*.21
    registers=_registers(choir_pitch,choir)
    texture=_texture(local,d,source,q,registers)
    peaks=_rapid(choir_pitch,local,d,source,q,choir,choir_attacks) if rapid else 0.
    rescue=_masked(choir_pitch,d,source,choir,solo) if recover else 0.
    choir_track=_joint(choir_pitch+peaks+rescue,choir,choir_attacks,
                       threshold=threshold,unison=unison,beam=beam,
                       registers=registers,texture=texture)
    choir_track=_repair(choir_track,choir_pitch,d['scale'],choir_attacks)
    out=_notes(lead_track[:,None],['V'])+_notes(choir_track,PARTS)
    out,extra=_divisi(out,choir_track,lead_track,choir_pitch,choir,d,source)
    trace=dict(method='residual',profile=float(source['profile']),
               dictionary=q is not None,pulse=pulse is not None,
               rapid=bool(rapid and q is not None),recover=bool(recover),
               masked_regions=_regions((rescue.max(1)>.075).astype(float)) if recover else [],
               upper_rest=_regions(texture[0][:,0]),lower_rest=_regions(texture[0][:,1]),
               lead=_regions(solo),choir=_regions(choir),
               registers=[round(float(x),2) for x in registers],
               divisi=extra,
               counts={part:sum(n['part']==part for n in out) for part in (*PARTS,'S2','V')},
               active_seconds={part:round(sum(n['end']-n['start'] for n in out
                   if n['part']==part),3) for part in (*PARTS,'S2','V')})
    return sorted(out,key=lambda x:(x['start'],x['part'],x['midi'])),trace


def notes_evidence(notes,*,bank=None,source=None,events=None,dictionary=None,
                   use_dictionary=True,pulse=None):
    """Audit any decoded or retimed notes, preserving their order.

    Supply the same keyword dictionary as infer, obtained via prepare.
    Scores summarize acoustic observations, not posterior probabilities.
    Margin compares against the strongest available nearby pitch inside
    the surrounding voice order. The identity of singers sharing one
    waveform cannot be established from a coincident F0 alone.
    """
    if bank is None or source is None:
        return [dict(available=False,reason='no residual analysis') for _ in notes]
    d=bank
    q=dictionary if use_dictionary else None
    solo,choir=_source_gates(d,source)
    local=_pitch(d,source)
    ensemble=local if q is None else _corroborate(local,d,source,q)
    solo,choir,close,group=_guided(events,solo,choir,ensemble,source,pulse)
    lead=_pitch(d,source,True)
    dry=_lead_support(lead,d,source)-lead
    rescue=_masked(ensemble,d,source,choir,solo)
    peak=_rapid(ensemble,local,d,source,q,choir,group)
    registers=_registers(ensemble,choir)
    texture=_texture(local,d,source,q,registers)[0]
    frames=len(solo)
    roles=('S','S2','A','T','B','V')
    active=np.zeros((frames,len(roles),len(PITCH)),bool)
    slices=[]
    for row in notes:
        j=int(row['midi'])-int(PITCH[0])
        part=row['part']
        start=max(0,round(float(row['start'])/DT))
        end=min(frames,max(start+1,round(float(row['end'])/DT)))
        if part not in roles or start>=end or not 0<=j<len(PITCH):
            slices.append(None)
            continue
        p=roles.index(part)
        active[start:end,p,j]=True
        slices.append((start,end,p,j))
    multiplicity=active.sum(1)
    high=np.where(active,PITCH,0).max(2)
    low=np.where(active,PITCH,127).min(2)
    onset=dict(lead=close,back=group)
    answer=[]
    for item in slices:
        if item is None:
            answer.append(dict(available=False,reason='outside acoustic grid'))
            continue
        start,end,p,j=item
        islead=roles[p]=='V'
        group=0 if p<=2 else 1
        sl=slice(start,end)
        vel=lead if islead else ensemble
        midi=int(PITCH[j])
        length=end-start
        # Favor the vowel portion of the note. Retimed attacks may begin
        # before the fundamental becomes measurable.
        x=(np.arange(length)+.5)/length
        weight=.28+.72*np.exp(-.5*((x-.53)/.29)**2)
        weight/=weight.sum()
        def mean(a):
            return round(float(weight@a),4)
        own=vel[sl,j]
        gate=solo[sl] if islead else choir[sl]*(1.-.72*texture[sl,group])
        detail=source['lead' if islead else 'ensemble'][sl,j]
        # A competing F0 must be free on this staff and cannot cross a
        # singer in the next staff. A solo need not respect SATB order.
        bounds=(abs(PITCH-midi)<=7)&(PITCH!=midi)
        if not islead:
            if p:
                ceiling=low[sl,:p].min(axis=1)
                bounds&=((PITCH[None,:]<=ceiling[:,None]).mean(0)>.60)
            if p<4:
                floor=high[sl,p+1:5].max(axis=1)
                bounds&=((PITCH[None,:]>=floor[:,None]).mean(0)>.60)
            bounds&=(multiplicity[sl].mean(0)<.35)
        else:
            bounds&=(active[sl,p].mean(0)<.35)
        average=weight@vel[sl]
        other=int(np.argmax(np.where(bounds,average,-np.inf))) if bounds.any() else None
        rival=float(max(0.,average[other])) if other is not None else 0.
        octaves=[k for k in (j-12,j+12) if 0<=k<len(PITCH)]
        octave=(multiplicity[sl][:,octaves]>0).any(1)
        unison=multiplicity[sl,j]>1
        track=onset['lead' if islead else 'back']
        onset_score=float(track[max(0,start-2):min(frames,start+4)].max())
        audit=dict(available=True,part=roles[p],midi=midi,
                   support=mean(_clip(own)),source_activity=mean(gate),
                   voice_support=mean(_clip(own)*gate),
                   source_support=mean(detail),raw_support=mean(d['raw'][sl,j]),
                   residual_support=mean(_clip((lead if islead else local)[sl,j])),
                   instrument=mean(source['instrument'][sl,j]),
                   runner_up=int(PITCH[other]) if rival>0. else None,
                   margin=round(float(average[j]-rival),4),
                   onset=round(onset_score,4),unison=mean(unison),octave=mean(octave),
                   supported_fraction=mean((own>.38)&(gate>.33)),
                   masked_support=0. if islead else mean(rescue[sl,j]),
                   peak_support=mean(dry[sl,j]) if islead else mean(peak[sl,j]))
        if q is not None:
            pair=np.zeros(length)
            for k in octaves:
                pair=np.maximum(pair,(multiplicity[sl,k]>0)*q['octave'][sl,min(k,j)])
            audit.update(dictionary_support=mean(q['pitch'][sl,j]),
                         recurring_fixed=mean(q['fixed'][sl,j]),
                         shared=mean(q['shared'][sl,j]),octave_support=mean(pair),
                         repeated_phrase=mean(q['match'][sl]*q['repeat'][sl,j]))
        answer.append(audit)
    return answer
