"""Adjust vocal event times from acoustic probabilities and the decoded recording.

The note hypothesis supplies only a loose neighborhood, voice, and pitch.
Re-estimate harmonic attack curves from short windows in the actual waveform.
"""
import json
from pathlib import Path
import numpy as np
from scipy import signal, fft
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

HZ = 100

def _smooth(x,s):
    return gaussian_filter1d(x, s, axis=0, mode='nearest')

def _lead(x,i):
    return x[np.clip(np.arange(len(x)) + i, 0, len(x)-1)]

def _clamp(x):
    return np.clip(x,0.,1.)

def _comb(folder,mids):
    """Local tuned energy. Summing channels as powers avoids phase cancellation."""
    rate,w = wavfile.read(folder/'choir.wav',mmap=True)
    duration = len(w)/rate
    sr = 8000
    if w.ndim == 1:
        w=w[:,None]
    x = signal.resample_poly(w.astype('f'),sr,rate,axis=0)
    x /= max(np.max(np.abs(x)),1.e-8)
    width,nfft=1120,2048
    padded = np.pad(x,((width//2,width//2),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(padded,width,axis=0)[::sr//HZ]
    window=np.hanning(width).astype('f')
    with np.load(folder/'evidence.npz') as f:
        tuning=f['shift']
    offset=np.interp(np.arange(len(frames))/4.,np.arange(len(tuning)),tuning)
    harm=np.arange(1,9)
    freq=440*2**((mids[:,None]-69)/12)*harm
    bank=np.empty((len(frames),len(mids),len(harm)),dtype='f')
    # Tolerate vibrato and slight tuning differences between sections.
    for i in range(0,len(frames),128):
        fr=frames[i:i+128]
        spectrum=fft.rfft(fr*window,nfft,workers=2)
        power=(spectrum.real**2+spectrum.imag**2).sum(axis=1)
        loc=freq[None,:,:]*2**(offset[i:i+len(fr),None,None]/12)
        center=np.rint(loc*nfft/sr).astype(int)
        half=np.maximum(1,np.rint(.025*loc*nfft/sr).astype(int))
        area=np.pad(np.cumsum(power,axis=1,dtype='d'),((0,0),(1,0)))
        j=np.arange(len(fr))[:,None,None]
        hi=area[j,np.minimum(center+half+1,power.shape[1])]
        lo=area[j,np.minimum(center-half,power.shape[1])]
        bank[i:i+len(fr)]=np.maximum(0,hi-lo)
    return _smooth(bank,1.5),duration

def _curves(folder,energy,mids):
    """Reward transitions to sustained vowels over narrow, unpitched bursts."""
    N = len(energy)
    with np.load(folder/'articulation.npz') as a:
        ix=np.arange(N).clip(0,len(a['hiss'])-1)
        spec=a['spec'][ix,:,:14].mean(1)
        hiss=a['hiss'][ix].mean(1)
        low=a['level'][ix].mean(1)
    # Per harmonic, compare local amplitude raised to a fractional power.
    # The resulting onset is between the start of phonation and full voice.
    floor=maximum_filter1d(energy[:,:,0].max(axis=1),71)*.0001+1.e-10
    db=10*np.log10(energy+floor[:,None,None])
    ref=maximum_filter1d(db,65,axis=0)
    relative=_clamp((ref-10*np.log10(floor)[:,None,None]-3.)/13)
    order=np.arange(1,energy.shape[2]+1)
    # Avoid dominant octave leakage in low voices by giving odd partials
    # some extra influence. The fundamental remains the strongest cue.
    weights=relative/order**1.2
    weights[:,:,0]*=1.6
    weights[:,:,1::2]*=.78
    weight=weights/(.44+weights.sum(2,keepdims=True))
    x=10**((db-ref)/40.)
    rise=(_lead(x,7)-_lead(x,-7))
    db_step=_lead(db,8)-_lead(db,-8)
    persistence=_clamp((_lead(_smooth(db,4),16)-_lead(db,-10)+4)/12)
    partial=(.68*rise+.32*np.tanh(db_step/15))*persistence
    fresh=_smooth((np.maximum(partial,0)*weight).sum(2),2.8)
    color=np.minimum(2.,np.abs(_lead(db,9)-_lead(db,-9))/8)
    motion=_smooth((color*weight).sum(2),3.)
    # Weak rearticulations can have no pitch change. Look for a noise
    # release followed by voicing, or a fresh change of harmonic ratios.
    trough=(_lead(low,8)-_lead(low,-4))
    spec_change=_lead(spec,8)-_lead(spec,-8)
    shape=_clamp((np.std(spec_change,axis=1)-2.0)/5.)
    fricative=_clamp((_lead(hiss,-9)-5)/12)*_clamp((_lead(hiss,-8)-_lead(hiss,5)+2)/13)
    vowel=_smooth(.43*shape+.32*_clamp((trough-1)/6)+.25*fricative,3)
    vowel*=_clamp((_lead(low,12)-np.percentile(low,80)+38)/23)
    repeats=.31*fresh+.31*motion+.38*vowel[:,None]
    return fresh, repeats, vowel

def _observations(notes,folder,beats,bank_time=None):
    mids=np.array(sorted({n['midi'] for n in notes}))
    idm={m:i for i,m in enumerate(mids)}
    bank,duration=_comb(folder,mids) if bank_time is None else bank_time
    fresh,repeats,vowel=_curves(folder,bank,mids)
    ends={(n['part'],n['midi'],round(n['end'],5)) for n in notes}
    times=np.array([n['start'] for n in notes],dtype=float)
    dt=np.median(np.diff(beats))
    radius=int(round(np.clip(.55*dt,.12,.42)*HZ))
    offs=np.arange(-radius,radius+1)
    idx=np.rint(times[:,None]*HZ).astype(int)+offs
    valid=(idx>=0)&(idx<len(fresh))
    idx=idx.clip(0,len(fresh)-1)
    mids_i=np.array([idm[n['midi']] for n in notes])
    is_rep=np.array([(n['part'],n['midi'],round(n['start'],5)) in ends for n in notes])
    pitch=fresh[idx,mids_i[:,None]]
    syll=repeats[idx,mids_i[:,None]]
    # Timbre changes supply secondary evidence when a pitch is masked.
    score=np.where(is_rep[:,None], .79*syll+.21*pitch,
                   .83*pitch+.12*syll+.05*vowel[idx])
    score-=np.percentile(score,20,axis=1,keepdims=True)
    score=np.maximum(0,score)
    scale=np.clip(dt*.24,.060,.17)
    weighted=score-.068*(offs[None,:]/(HZ*scale))**2
    weighted[~valid]=-10
    best=weighted.argmax(1)
    ix=np.arange(len(best))
    peak=weighted[ix,best]
    strength=_clamp((peak-.045)/.265)
    strength[is_rep]*=.68
    center=idx[ix,best]/HZ
    # We do not count exact unisons multiple times as evidence of a beat.
    priority=np.argsort(-strength,kind='stable')
    keys=np.stack([times,mids_i],axis=1)
    unique=priority[np.unique(keys[priority],axis=0,return_index=True)[1]]
    vote=np.zeros(len(fresh))
    hint=np.zeros_like(vote)
    np.add.at(vote, idx[unique,best[unique]],strength[unique])
    np.add.at(hint,idx[unique,radius],np.where(is_rep[unique],.59,.8))
    def bumps(v,s):
        return _smooth(v,s)*np.sqrt(2*np.pi)*s
    vot=bumps(vote,.115*HZ*dt)
    raw=bumps(hint,.164*HZ*dt)
    tone=(1-np.exp(-vot*1.35))
    cue=(1-np.exp(-raw))
    pulse=bumps(np.bincount(np.rint(beats*HZ).astype(int).clip(0,len(fresh)-1),
                            minlength=len(fresh)),.18*dt*HZ)
    # Pulse is a loose phase guide. Multiple voices already snapped to
    # one pulse should not be able to swamp new evidence from the audio.
    field=1.2*tone+.62*cue+.39*_smooth(vowel,4)+.17*pulse
    return dict(times=times,center=center,strength=strength,field=field,repeat=is_rep,
                duration=duration,idx=idx,score=score)

def _track(field,beats):
    """Find a smoothly accelerating beat sequence. Each beat has a hidden
    spacing state, with a robust escape penalty at phrase discontinuities."""
    period=np.median(np.diff(beats))*HZ
    smooth_period=_smooth(np.gradient(beats),3.)*HZ
    local=np.interp(np.arange(len(field))/HZ,beats,smooth_period)
    d=np.arange(max(5,int(period*.65)),int(period*1.58)+1)
    tempo=np.log(d[:,None]/d)
    change=np.minimum(.5*(tempo/.078)**2,1.9+1.5*np.abs(tempo))
    obs=field-_smooth(field,.56*period)-.105
    prior=.5*(np.log(d[None,:]/local[:,None])/.183)**2
    value=np.full((len(field),len(d)),-1.e7)
    back=np.zeros_like(value,dtype=np.int16)
    ii=np.arange(len(d))
    stop=min(round(period),len(value))
    for k in range(len(field)):
        if k<stop:
            value[k]=obs[k]-prior[k]
        else:
            candidates=value[(k-d).clip(0)]-change
            ptr=candidates.argmax(1)
            value[k]=obs[k]-prior[k]+candidates[ii,ptr]
            back[k]=ptr
    k,j=np.unravel_index(value[-stop:].argmax(),value[-stop:].shape)
    k+=len(field)-stop
    ticks=[]
    while k>=0:
        ticks.append(k/HZ)
        if k<stop:
            break
        k,j=k-d[j],back[k,j]
    return np.array(ticks[::-1])

def _align(notes,o,ticks,mode):
    """Estimate a shared attack only when independent event times agree."""
    times=o['times']
    strength=o['strength']
    center=o['center']
    # Distinct pitches at exactly the same time form one proposed chord.
    starts,labels=np.unique(np.round(times,6),return_inverse=True)
    labels=labels.ravel()
    index=np.array([np.argmin(abs(ticks-t)) for t in starts])
    local=np.gradient(ticks)[index]
    ref=ticks[index]
    loud=np.empty_like(starts)
    vowel=np.empty_like(starts)
    for k,start in enumerate(starts):
        voices=np.flatnonzero(labels==k)
        distinct={notes[i]['midi']:i for i in sorted(voices,key=lambda i:strength[i])}
        ix=[distinct[m] for m in sorted(distinct)]
        weights=strength[ix]**1.4
        mean=np.sum(weights*(center[ix]-start))/(.16+weights.sum())
        loud[k]=1.-np.prod(1.-strength[ix])
        vowel[k]=start+mean
    # Reject the beat explanation for strong off-beat pitches and for
    # subdivisions. Ambiguity is greater if the attack is softly voiced.
    d=(.58*starts+.42*vowel-ref)/local
    near=np.exp(-.5*(d/(.218-.063*loud))**2)
    heard=starts+(vowel-starts)*(.48+.45*loud)
    joint=ref.copy()
    for i in np.unique(index):
        group=np.flatnonzero(index==i)
        weights=near[group]*(.22+1.22*loud[group])
        movement=(heard[group]-ref[group]).clip(-.13,.13)
        joint[group]+=np.sum(weights*movement)/(1.1+weights.sum())
    if mode=='vowel':
        blend=near*(.83-.62*loud)
        target=heard+blend*(joint-heard)
    elif mode=='shared':
        # A single matched chord can move as a unit, but two separate
        # pitches with reliable displaced attacks remain separate.
        blend=np.minimum(1,near*1.36)*(.99-.23*loud)
        target=heard+blend*(joint-heard)
        match=(np.abs(starts-ref)<=.17*local)&(np.abs(vowel-ref)<=.18*local)
        target[match]=joint[match]
    elif mode=='metric':
        blend=_clamp((.43-np.abs(d))/.17)
        target=heard+blend*(ref-heard)
    else:
        raise ValueError("mode must be shared, vowel, or metric")
    return target[labels],loud[labels]

def _project(notes,proposed,reliability,o,ticks):
    """Keep equal boundaries tied. A monotone map within each part
    preserves every non-overlap, including in divisi and repeated notes."""
    from scipy.optimize import isotonic_regression
    result=[dict(n) for n in notes]
    for part in {n['part'] for n in notes}:
        ids=[i for i,n in enumerate(notes) if n['part']==part]
        knots=np.unique([notes[i][side] for i in ids for side in ('start','end')])
        targets=knots.copy()
        weights=np.ones(len(knots))
        for k,t in enumerate(knots):
            idx=[i for i in ids if notes[i]['start']==t]
            if idx:
                targets[k]=proposed[idx[0]]
                weights[k]=2+reliability[idx[0]]
            else:
                # At an isolated release keep most of the observed tail.
                # Follow a close beat only if the distance is small.
                nearest=ticks[np.argmin(abs(ticks-t))]
                scale=np.median(np.diff(ticks))*.145
                targets[k]+= .44*(nearest-t)*np.exp(-.5*((nearest-t)/scale)**2)
        # Guarantee at least 45% of every pre-existing positive separation,
        # limited to 180 ms for larger gaps, including note durations.
        gap=np.r_[0.,np.cumsum(np.minimum(.45*np.diff(knots),.18))]
        iso=isotonic_regression(targets-gap,weights=weights).x
        corrected=np.clip(iso,0.,max(o['duration'],knots[-1])-gap[-1])+gap
        if np.diff(knots).min(initial=1.)>.0001:
            corrected=np.round(corrected,5)
        mapping=dict(zip(knots,corrected.tolist()))
        for i in ids:
            for side in ('start','end'):
                result[i][side]=mapping[notes[i][side]]
    return result

def _report(notes,out,o,ticks,mode):
    t=o['times']
    new=np.array([n['start'] for n in out])
    strong=o['strength']>=.75
    def measure(time):
        grid=np.abs(time[:,None]-ticks).min(1)
        return dict(unique_starts=len(np.unique(np.round(time,5))),
                    within_60ms=int((grid<=.06001).sum()),
                    clear_pitch_median_ms=round(float(np.median(abs(time[strong]-o['center'][strong])))*1000,2) if strong.any() else None)
    assert all(n['start']<n['end'] for n in out)
    assert all(a['midi']==b['midi'] and a['part']==b['part'] for a,b in zip(notes,out))
    return dict(mode=mode,count=len(out),clear_pitches=int(strong.sum()),
                initial=measure(t),refined=measure(new),
                shift_ms=np.round(1000*np.percentile(new-t,[0,10,50,90,100]),2).tolist(),
                mean_abs_shift_ms=round(float(np.mean(abs(new-t)))*1000,2))

def variants(notes,folder):
    """Process all three timing hypotheses in one waveform pass."""
    if not notes:
        return {key:([],dict(count=0,mode=key)) for key in ('shared','vowel','metric')}
    folder=Path(folder)
    beats=np.load(folder/'pulse.npy')
    if len(beats)<2 or np.any(np.diff(beats)<=0):
        raise ValueError('pulse.npy requires increasing pulse times in seconds')
    o=_observations(notes,folder,beats)
    ticks=_track(o['field'],beats)
    if len(ticks)<2:
        ticks=beats
    result={}
    for mode in ('shared','vowel','metric'):
        proposed,reliability=_align(notes,o,ticks,mode)
        out=_project(notes,proposed,reliability,o,ticks)
        result[mode]=(out,_report(notes,out,o,ticks,mode))
    return result

def adjust(notes,folder,mode='shared'):
    """Return refined notes in original row order and JSON-safe diagnostics."""
    return variants(notes,folder)[mode]

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path(__file__).resolve().parent)
    parser.add_argument('--input',default='rhy_vote.json')
    parser.add_argument('--output',type=Path,default=Path('pulse_v.json'))
    parser.add_argument('--mode',choices=('shared','metric','vowel'),default='shared')
    args=parser.parse_args()
    notes=json.loads((args.folder/args.input).read_text(encoding='utf-8-sig'))
    out,diagnostics=adjust(notes,args.folder,args.mode)
    args.output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(diagnostics))
