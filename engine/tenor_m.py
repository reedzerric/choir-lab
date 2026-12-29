"""Estimate lower choral lines under octave collisions from a blind SATB proposal.

The input files are choir.wav, octave_j.json, evidence.npz, and optionally
pulse.npy. For the arrays, the script also checks v4/temp relative to its
own location. Running the script writes tenor_m.json with times in seconds.
The soprano and alto rows are copied exactly from the input.
"""
import json
from functools import lru_cache
from itertools import combinations
from math import gcd
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.io.wavfile import read
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.signal import resample_poly

ROOT = Path(__file__).parent
DT = .04
LOW, HIGH = 35, 66
MIDI = np.arange(LOW, HIGH+1)


def blur(x,seconds):
    return gaussian_filter1d(x,seconds/DT,axis=0,mode='nearest')


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)


def load():
    path=ROOT/'evidence.npz'
    if not path.exists():
        path=ROOT/'v4/temp/evidence.npz'
    with np.load(path) as z:
        features={k:z[k] for k in ('shift','raw','broad','peak','scale','contrast')}
    notes=json.loads((ROOT/'octave_j.json').read_text(encoding='utf-8'))
    return notes,features


def raster(notes, frames, step=DT):
    data=np.zeros((frames,4,128),bool)
    for row in notes:
        a,b=[round(row[key]/step) for key in ('start','end')]
        data[a:b,"SATB".index(row["part"]),row["midi"]]=True
    return data


def stereo(z):
    # The centered spectrum permits complex interpolation at moving frequencies.
    fs,x=read(ROOT/'choir.wav')
    if x.ndim==1:
        x=np.stack([x,x],axis=1)
    rate=6000
    g=gcd(fs,rate)
    x=resample_poly(x[:,:2].astype(np.float32),rate//g,fs//g,axis=0)
    hop=round(rate*DT)
    length,nfft=2160,8192
    x=np.pad(x,((length//2,length//2+hop*2),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(x,length,axis=0)[::hop]
    window=np.hanning(length).astype(np.float32)
    window*=2/window.sum()
    rotation=np.exp(2j*np.pi*(length//2)*np.arange(nfft//2+1)/nfft).astype(np.complex64)
    f=np.arange(nfft//2+1)*rate/nfft
    n=len(z['shift'])
    target=440*2**((MIDI[None,:]+z['shift'][:,None]-69)/12)
    harmonics=np.arange(1,8)
    coeff=np.zeros((n,len(MIDI),2),np.complex64)
    partial=np.zeros((n,len(MIDI),len(harmonics)),np.float32)
    detune=np.zeros_like(partial)
    reliable=np.zeros_like(partial)
    low_noise=np.zeros(n)
    ref=np.zeros(n)
    # Gather narrow local maxima. Keep tuning independent of amplitude.
    for i in range(0,n,64):
        sl=slice(i,min(n,i+64))
        Z=rfft(frames[sl]*window,nfft,axis=-1,workers=2)*rotation
        power=np.mean(abs(Z)**2,axis=1)
        ref[sl]=np.sqrt(power[:,(f>60)&(f<2300)].max(axis=1))
        low_noise[sl]=np.sqrt(np.median(power[:,(f>42)&(f<58)],axis=1))
        t=np.arange(len(Z))[:,None]
        bins=target[sl]*nfft/rate
        k0=bins.astype(int)
        mix=bins-k0
        coeff[sl]=Z[t,:,k0]*(1-mix[:,:,None])+Z[t,:,k0+1]*mix[:,:,None]
        ispeak=(power>np.roll(power,1,axis=1))&(power>np.roll(power,-1,axis=1))
        for h in harmonics:
            # The strongest pitch-aligned peak within a semitone window.
            span=int(np.max(bins)*h*.043)+2
            k=(k0*h)[:,:,None]+np.arange(-span,span+1)
            delta=12*np.log2(k/(h*bins[:,:,None]))
            merit=power[t[:,:,None],k]*np.exp(-(delta/.40)**2)*(ispeak[t[:,:,None],k]+.015)
            best=np.take_along_axis(k,np.argmax(merit,axis=2)[:,:,None],axis=2)[:,:,0]
            tune=12*np.log2(best/(bins*h))
            valid=ispeak[t,best]&(abs(tune)<.72)
            partial[sl,:,h-1]=np.sqrt(power[t,best])*np.exp(-.5*(tune/.52)**2)*valid
            detune[sl,:,h-1]=tune
            reliable[sl,:,h-1]=valid
    # A lower voice alone predicts phase locking at its partials. Average
    # over a syllable and compare to neighboring delayed phase trajectories.
    unit=coeff/(abs(coeff)+1e-8)
    locked=[]
    coherence_long=[]
    for h,interval in ((2,12),(3,19)):
        product=unit[:,interval:,:]*unit[:,:-interval,:].conj()**h
        coherence=abs(blur(product,.20)).mean(axis=2)
        sustained=abs(blur(product,.36)).mean(axis=2)
        coherence_long.append(np.pad(sustained,((0,0),(interval,0))))
        lagged=[]
        for shift in (-4,4):
            delayed=unit[:,interval:,:]*np.roll(unit[:,:-interval,:],shift,axis=0).conj()**h
            lagged.append(abs(blur(delayed,.20)).mean(axis=2))
        confidence=coherence-.5*np.mean(lagged,axis=0)
        locked.append(np.pad(confidence,((0,0),(interval,0))))
    tune=blur(partial*detune,.15)/(blur(partial,.15)+1e-7)
    noise=np.maximum(blur(low_noise,.2),np.median(low_noise)*.5+1e-6)
    return dict(power=np.sqrt(blur(partial**2,.09)),tune=tune,
                coverage=blur(reliable,.12),lock=np.stack(locked,axis=-1),
                sustained=np.stack(coherence_long,axis=-1),
                ref=blur(ref,.11)+1e-6,noise=noise)

def pulse_grid():
    """Use the optional pulse grid as a weak timing cue."""
    for path in (ROOT/'pulse.npy',ROOT/'v4/temp/pulse.npy'):
        if path.exists():
            ticks=np.load(path,allow_pickle=False).ravel()
            if len(ticks)>4 and np.all(np.isfinite(ticks)) and np.all(np.diff(ticks)>0):
                return ticks
    return np.empty(0)


def recurrence(z,ticks):
    """Vote on uncertain pitches from nonlocal, similar chord progressions.

    Compare current and surrounding pulses. A soft vote can only strengthen
    already observed fundamentals and never substitute for a missing one.
    """
    raw=z["raw"]*(.15+.85*z['scale'])
    n=len(raw)
    if len(ticks)<16:
        return np.zeros((n,len(MIDI)))
    edges=np.clip(np.rint(ticks/DT).astype(int),0,n)
    totals=np.r_[np.zeros((1,raw.shape[1])),np.cumsum(raw,axis=0,dtype=float)]
    fingerprint=np.diff(totals[edges],axis=0)/np.maximum(1,np.diff(edges))[:,None]
    fingerprint=np.maximum(fingerprint-.08,0)
    normalized=fingerprint/np.maximum(np.linalg.norm(fingerprint,axis=1,keepdims=True),.2)
    sim=normalized @ normalized.T
    # Look one and several pulses either way. Current chord dominates.
    match=.50*sim
    for d,w in ((1,.12),(2,.07),(4,.06)):
        match[d:,d:]+=w*sim[:-d,:-d]
        match[:-d,:-d]+=w*sim[d:,d:]
    ids=np.arange(len(sim))
    match[abs(ids[:,None]-ids[None,:])<=6]=0
    match=np.where(match>=np.sort(match,axis=1)[:,-6,None],match,0)
    weights=np.clip((match-.54)/.30,0,1)**3
    votes=(weights @ (fingerprint-.30))/np.maximum(1,weights.sum(axis=1,keepdims=True))
    prior=np.zeros_like(raw)
    indices=np.searchsorted(edges,np.arange(n),side='right')-1
    valid=(indices>=0)&(indices<len(votes))
    prior[valid]=votes[indices[valid]]
    return blur(prior[:,MIDI-32],.1)


def activity(seed):
    # Process ensembles with independent lower and upper voices. Duplicated
    # unisons are assignments in their own right and remain untouched.
    distinct=seed.any(axis=1).sum(axis=1)
    mixed=seed[:,2:].any(axis=(1,2))&seed[:,:2].any(axis=(1,2))&(distinct>=3)
    active=maximum_filter1d(blur(mixed.astype(float),.4)>.32,91)
    for l,r in runs(active):
        if r-l<110:active[l:r]=False
    return active


def observations(seed,z,s,ticks):
    """Construct local signed support and costs for coincident harmonics."""
    column=MIDI-32
    raw=blur(.69*z['raw'][:,column]+.31*z['broad'][:,column],.08)
    scale=z['scale'][:,column]
    peak=blur(z['peak'][:,column],.1)
    contrast=blur(z['contrast'][:,column],.12)
    power=s['power']
    level=power[:,:,0]
    noise=s['noise'][:,None]
    ref=s['ref'][:,None]
    # Do not normalize a decaying reverb tail up to full amplitude.
    local_ref=maximum_filter1d(ref,39,axis=0)
    relative=level/(.64*ref+.36*local_ref)
    snr=level/noise
    stable=s['coverage'][:,:,0]
    parent=np.zeros_like(raw)
    exact=np.zeros_like(raw)
    ghost=np.zeros_like(raw)
    for h,d in enumerate((12,19)):
        low=raw[:,:-d]
        gain=level[:,d:]/(level[:,:-d]+noise)
        mismatch=abs(s['tune'][:,d:,0]-s['tune'][:,:-d,0])
        same=np.clip(1.2-2.3*mismatch,0,1)
        lock=np.clip((s['lock'][:,d:,h]-.13)*4.0,0,1)
        weak=np.clip((7-gain)/5,0,1)
        predicted=low*(.30+.25*same+.24*weak+.21*lock)
        # A nearly deterministic phase relationship across a syllable
        # is stronger evidence than a momentary correlation in reverberation.
        rigid=np.clip((s['sustained'][:,d:,h]-.76)/.18,0,1)
        explained=rigid*same*np.clip((3-gain)/1.4,0,1)*low
        exact[:,d:]=np.maximum(exact[:,d:],explained)
        ghost[:,d:]=np.maximum(ghost[:,d:],predicted)
        parent[:,d:]=np.maximum(parent[:,d:],low)
    # Low register: require a real fundamental far above ambient noise.
    # Upper register: require enough salience independent of bass partials.
    bass=MIDI<=51
    floor=np.where(bass,.012,.031)
    strength=np.minimum(np.log2(1+relative/floor)/2.1,np.log2(1+snr/4)/2.1).clip(0,1)
    harm=np.minimum(power[:,:,1:]/ref[:,:,None]/.045,1)
    body=.3*harm[:,:,0]+.45*harm[:,:,1]+.25*harm[:,:,3]
    prior=blur(seed[:,2:,:][:,:,MIDI].astype(float),.16)
    known=prior.max(axis=1)
    high=blur(seed[:,:2,MIDI].any(axis=1).astype(float),.12)
    # A weak, displaced peak may straddle two bins. Pool a small portion of
    # adjacent salience only when that neighbor has very low tonal support.
    off=raw*(1-scale)
    adjacent=np.maximum(np.roll(off,1,axis=1),np.roll(off,-1,axis=1))
    raw_adj=np.maximum(raw,.69*adjacent*scale)
    observed=(.58*raw_adj+.11*peak+.09*contrast+.14*strength+.05*stable+.03*body)
    score=1.74*(observed-.47)+.19*known-.41*ghost-1.07*exact
    score+=.16*recurrence(z,ticks)
    score+=np.where(bass,.10,.03)*(strength-.2)
    score-=.65*(1-scale)**1.5
    score-=.80*high*(1-known)
    score-=.11*(MIDI>=61)*(1-known)+.32*(MIDI>=63)*(1-known)
    score-=.35*(MIDI<39)+.10*(MIDI<41)*(1-known)
    score-=.42*np.clip((.50-strength)/.40,0,1)
    score-=.24*np.clip((.27-raw_adj)/.26,0,1)
    score-=.50*np.clip(1-relative/(.58*floor),0,1)
    cold=(snr<2.8)|(relative<.006)|(stable<.18)
    score[cold]=np.minimum(score[cold],-.69)
    score[ref[:,0]<np.percentile(ref,70)*.05]=-1
    score=blur(score,.07)
    return dict(score=score,prior=prior,raw=raw,ghost=ghost,parent=parent,
                strength=strength,relative=relative,known=known)


@lru_cache(maxsize=512)
def configurations(pitches):
    """All register-ordered B/B/T/T assignments for a small candidate pool."""
    patterns=[()]
    for count in range(1,min(4,len(pitches))+1):
        for group in combinations(pitches,count):
            for split in range(max(0,count-2),min(count,2)+1):
                if any(MIDI[p]>57 for p in group[:split]):continue
                if any(MIDI[p]<52 for p in group[split:]):continue
                patterns.append(tuple((1 if i<split else 0,p) for i,p in enumerate(group)))
    rows=np.zeros((len(patterns),2,len(MIDI)),np.float32)
    for i,pattern in enumerate(patterns):
        for part,p in pattern:rows[i,part,p]=1
    union=rows.sum(axis=1)
    adjacent=union[:,1:]*union[:,:-1]
    divisi=(rows.sum(axis=2)>1).sum(axis=1)
    # Ambiguous notes around the register boundary can follow either line.
    tenor_cost=np.clip((55-MIDI)*.027,0,.15)+np.maximum(0,MIDI-61)*.033
    bass_cost=np.clip((MIDI-52)*.061,0,.4)
    cost=.075*divisi+rows[:,0]@tenor_cost+rows[:,1]@bass_cost
    return rows,union,adjacent,cost


def pulse_strength(n,ticks):
    if not len(ticks):return np.zeros(n)
    frames=np.zeros(n)
    frames[np.clip(np.rint(ticks/DT).astype(int),0,n-1)]=1
    return blur(frames,.065)/.245


def viterbi(seed,s,o,ticks):
    """Search jointly over lower harmonies and voice assignments.

    Compare legal register-ordered configurations every 80 ms. A sustained
    tone pays no additional attack cost while the other voices move.
    """
    score=o['score']
    n=len(score)
    near=maximum_filter1d(score,11,axis=0)
    prior=o['prior']
    active=activity(seed)
    pulses=pulse_strength(n,ticks)
    # Adjacent semitones require distinct, well-separated peaks. This stops
    # a single detuned voice occupying two neighboring bins simultaneously.
    separation=1+np.diff(s['tune'][:,:,0],axis=1)
    pair=np.minimum(o['raw'][:,1:],o['raw'][:,:-1])
    conflict=.86-.79*np.clip((separation-.54)*4,0,1)*np.clip((pair-.54)*5,0,1)
    # Independent evidence for a real change weakens the transition penalty.
    rising=np.maximum(0,np.roll(score,-3,axis=0)-np.roll(score,3,axis=0))
    falling=np.maximum(0,np.roll(score,3,axis=0)-np.roll(score,-3,axis=0))
    result=seed[:,2:,MIDI].copy()
    for start,end in runs(active):
        prev=np.zeros((1,2*len(MIDI)),np.float32)
        costs=np.zeros(1)
        history=[]
        for t in range(start,end,2):
            b=min(t+2,end)
            pool=np.flatnonzero((near[t]>-.14)|(o['known'][t]>.34))
            if len(pool)>7:
                top=np.argsort(near[t,pool]+.2*o['known'][t,pool])[-7:]
                pool=np.sort(pool[top])
            rows,union,adjacent,regularizer=configurations(tuple(map(int,pool)))
            local=score[t:b].mean(axis=0)
            quality=union@local+np.einsum('kip,ip->k',rows,prior[t])*.11
            quality-=adjacent@conflict[t]+regularizer
            if len(quality)>44:
                keep=np.argsort(-quality,kind="stable")[:44]
                keep=np.unique(np.r_[0,keep])
                rows=rows[keep]
                quality=quality[keep]
            curr=rows.reshape(len(rows),-1)
            base=.134*(1-.28*pulses[t])
            attack=np.tile(base*(1-.34*np.minimum(1,rising[t])),2)
            release=np.tile(base*(1-.32*np.minimum(1,falling[t])),2)
            shared=np.einsum('ij,kj->ik',prev*(attack+release),curr)
            # Charge extra for changing the section label of a held pitch.
            swapped=np.einsum('ij,kj->ik',prev,rows[:,::-1].reshape(len(rows),-1))
            transitions=costs[:,None]+shared-(prev@release)[:,None]-(curr@attack)[None,:]-.28*swapped
            best=transitions.argmax(axis=0)
            costs=transitions[best,np.arange(len(curr))]+quality*((b-t)*DT)
            history.append((t,b,rows,best))
            prev=curr
        index=np.argmax(costs-.10*prev.sum(axis=1))
        for t,b,rows,best in reversed(history):
            result[t:b]=rows[index].astype(bool)
            index=best[index]
    return result


def attacks(z):
    """Measure cuts at 20 ms resolution on a much shorter analysis window.

    A sung re-attack can occur without a pitch change. Inspect the trough
    between the two vowels and the recovery of the first few partials.
    """
    fs,x=read(ROOT/'choir.wav')
    if x.ndim==1:x=np.stack([x,x],axis=1)
    rate=8000
    g=gcd(fs,rate)
    x=resample_poly(x[:,:2].astype(np.float32),rate//g,fs//g,axis=0)
    length,nfft=1152,2048
    hop=round(rate*DT/2)
    x=np.pad(x,((length//2,length//2+3*hop),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(x,length,axis=0)[::hop]
    window=np.hanning(length).astype(np.float32)
    window*=2/window.sum()
    n=len(z['shift'])*2
    hz=440*2**((MIDI[None,:]+np.repeat(z['shift'],2)[:,None]-69)/12)
    orders=np.arange(1,6)
    amp=np.zeros((n,len(MIDI),len(orders)),np.float32)
    bands=np.zeros((n,161),np.float32)
    for i in range(0,n,128):
        sl=slice(i,min(n,i+128))
        Z=rfft(frames[sl]*window,nfft,axis=-1,workers=2)
        mag=np.sqrt(np.mean(abs(Z)**2,axis=1))
        bands[sl]=np.sqrt(np.mean(mag[:,12:978].reshape(len(Z),161,6)**2,axis=2))
        targets=hz[sl,:,None]*orders[None,None,:]*nfft/rate
        k=np.rint(targets).astype(int)
        amp[sl]=maximum_filter1d(mag,3,axis=1)[np.arange(len(k))[:,None,None],k]
    # Use normalized band flux to reduce the influence of sustained volume.
    mag=np.log1p(bands/(np.median(bands,axis=0)+1e-6))
    last=maximum_filter1d(mag,3,axis=1)
    flux=np.mean(np.maximum(0,np.roll(mag,-2,axis=0)-np.roll(last,2,axis=0)),axis=1)
    baseline=gaussian_filter1d(flux,18)
    flux=np.clip(flux/(baseline+.12*np.mean(flux)+1e-6)/2.5,0,1)
    # Time offsets are relative to a prospective onset.
    left=maximum_filter1d(amp,9,axis=0,origin=4)
    right=maximum_filter1d(amp,9,axis=0,origin=-4)
    low=minimum_filter1d(amp,7,axis=0,origin=1)
    before=np.roll(left,4,axis=0)
    after=np.roll(right,-5,axis=0)
    depth=(1-low/(np.minimum(before,after)+1e-6)).clip(0,1)
    rebound=(1-low/(after+1e-6)).clip(0,1)
    # At a real octave the fundamental can stay loud under a new attack.
    # Measure agreement among several partials separately from the direct peak.
    detail=np.partition(np.minimum(depth,rebound),2,axis=2)[:,:,2]
    weight=np.array([.48,.21,.15,.09,.07])
    depth=depth@weight
    rebound=rebound@weight
    return dict(flux=flux,depth=depth,rebound=rebound,detail=detail,amp=amp[:,:,0])


def repeat_evidence(notes,z,att,ticks,chosen):
    n=len(att['flux'])
    seed_starts=np.zeros((n,len(MIDI)))
    votes=np.zeros(n)
    ended={(r['part'],r['midi'],round(r['end']*2/DT)) for r in notes}
    for row in notes:
        t=round(row['start']*2/DT)
        if t>=n:continue
        p=row['midi']
        votes[t]+=1.
        if LOW<=p<=HIGH and row['part'] in 'TB' and (row['part'],p,t) in ended:
            seed_starts[t,p-LOW]=1
    beat=np.zeros(n)
    beat[np.clip(np.rint(ticks*2/DT).astype(int),0,n-1)]=1
    beat=gaussian_filter1d(beat,4)/.1
    votes=np.clip(gaussian_filter1d(votes,5)/.16,0,1)
    repeat=gaussian_filter1d(seed_starts,4,axis=0)/.1
    change=np.zeros(n)
    change[2::2]=np.sum(chosen[1:]&~chosen[:-1],axis=(1,2))
    change=np.clip(gaussian_filter1d(change,4)/.15,0,1)
    depth=att['depth']
    score=.42*depth+.18*att['rebound']+.15*att['flux'][:,None]
    score+=(.065*beat+.063*votes+.035*change)[:,None]
    score+=.12*repeat
    # Permit the median of five partial troughs to carry a masked attack
    # only when a lower singer's second or third harmonic occupies this bin.
    heard=np.repeat(chosen.any(axis=1),2,axis=0)
    masked=np.zeros_like(heard)
    for d in (12,19):
        masked[:,d:]|=heard[:,:-d]
    extra=.66*att['detail']+(.16*att['flux']+.08*beat)[:,None]
    score=np.where(masked,np.maximum(score,extra),score)
    return gaussian_filter1d(score,.9,axis=0),repeat


def clean(choice,seed,s,o):
    """Bridge momentary dips and trim decaying tails at close voice moves."""
    active=activity(seed)
    result=choice.copy()
    low_power=s['power'][:,:,0]
    for part in range(2):
        for k,m in enumerate(MIDI):
            row=result[:,part,k]
            for a,b in runs(~row):
                if (a==0 or b==len(row) or b-a>16 or not active[a:b].all() or
                    np.any(result[a:b,:,k]) or np.any(result[a:b,part].sum(axis=1)>=2)):
                    continue
                interior=slice(a+(b-a)//4,b-(b-a)//4)
                if (np.mean(o['raw'][a:b,k])>.21 and
                    np.mean(o['raw'][interior,k])>.16 and
                    np.mean(o['score'][interior,k])>-.52 and
                    np.mean(o['strength'][a:b,k])>.30 and
                    not np.any(result[a:b,:,max(k-1,0):k+2])):
                    row[a:b]=True
            for a,b in runs(row):
                if not active[a:b].any():continue
                if b-a<6:
                    row[a:b]=False
                    continue
                # A quieter remnant under the next pitch may be room decay.
                for j in range(max(0,k-5),min(k+6,len(MIDI))):
                    if j==k or not result[b-1,part,j]:continue
                    prev=np.flatnonzero(~result[a:b,part,j])
                    if not len(prev):continue
                    c=a+int(prev[-1])+1
                    if c-a<12 or b-c<3 or b-c>17:continue
                    pre=np.median(low_power[max(a,c-12):c,k])
                    tail=np.median(low_power[c+2:b,k])
                    if tail<.49*pre and o['raw'][c:b,k].mean()<.62:
                        row[c:b]=False
                        break
    return result


def boundary_map(notes,chosen,att,ticks):
    """Map transition times jointly so divisi limits survive retiming."""
    n=len(chosen)
    pulse=np.zeros(n*2)
    if len(ticks):
        pp=np.clip(np.rint(ticks*2/DT).astype(int),0,len(pulse)-1)
        pulse[pp]=1
        pulse=gaussian_filter1d(pulse,3.0)/.133
    vote=np.zeros(n*2)
    for r in notes:
        i=round(r['start']*2/DT)
        if i<len(vote):vote[i]+=1.
    vote=np.clip(gaussian_filter1d(vote,4)/.175,0,1)
    on=np.zeros_like(chosen)
    on[1:]=chosen[1:]&~chosen[:-1]
    count=np.zeros(n*2)
    count[::2]=on.sum(axis=(1,2))
    consensus=gaussian_filter1d(count,4)/.20
    merit=.39*pulse+.15*vote+.15*consensus+.24*att['flux']
    out=np.arange(n+1)*2
    changes=np.flatnonzero(np.any(chosen[1:]!=chosen[:-1],axis=(1,2)))+1
    previous=0
    for t in changes:
        targets=on[t].any(axis=0)
        begin=2*t
        if targets.any():
            grid=np.arange(max(0,begin-8),min(n*2,begin+10))
            strengths=merit[grid]+.25*att['rebound'][grid][:,targets].mean(axis=1)
            center=begin+1
        else:
            grid=np.arange(max(0,begin-16),min(n*2,begin+5))
            strengths=merit[grid]
            center=begin-5
        best=grid[np.argmax(strengths-.006*(grid-center)**2)]
        if best-previous<=5:best=previous
        out[t]=best
        previous=best
    return out


def assemble(notes,seed,chosen,att,z,ticks):
    active=activity(seed)
    mapping=boundary_map(notes,chosen,att,ticks)
    re,_=repeat_evidence(notes,z,att,ticks,chosen)
    # Preserve all upper assignments and the lower notes outside polyphony.
    out=[r for r in notes if r['part'] in 'SA' or
         not active[round(r['start']/DT):round(r['end']/DT)].any()]
    for i,label in enumerate("TB"):
        for k,m in enumerate(MIDI):
            for a,b in runs(chosen[:,i,k]):
                if not active[a:b].any():continue
                lo,hi=int(mapping[a]),int(mapping[b])
                if hi-lo<10:continue
                local=re[lo:hi,k]
                peak=np.flatnonzero((local==maximum_filter1d(local,29))&(local>.515))
                cuts=[lo,hi]
                for ix in sorted(peak,key=lambda j:-local[j]):
                    t=int(ix)+lo
                    if min(abs(t-r) for r in cuts)<17:continue
                    if att['depth'][t,k]<.23:continue
                    cuts.append(t)
                cuts.sort()
                for left,right in zip(cuts,cuts[1:]):
                    out.append(dict(start=round(left*.5*DT,3),end=round(right*.5*DT,3),
                                    midi=int(m),part=label))
    return sorted(out,key=lambda r:(r['start'],'SATB'.index(r['part']),-r['midi']))


def solve(notes,z,s,att,ticks):
    seed=raster(notes,len(z['shift']))
    o=observations(seed,z,s,ticks)
    chosen=viterbi(seed,s,o,ticks)
    chosen=clean(chosen,seed,s,o)
    result=assemble(notes,seed,chosen,att,z,ticks)
    # A refitted path may extend over an untouched boundary. Resolve that
    # overlap on the same part and pitch exactly once, keeping real adjacent
    # attacks as separate notes. Never duplicate the carried interval.
    fixed=[];prev={}
    for n in result:
        key=(n['part'],n['midi'])
        if key in prev and prev[key]['end']>n['start'] and n['part'] in ('T','B'):
            tail=prev[key]
            if n['start']-tail['start']<.12 or n['end']<=tail['end']+.04:
                tail['end']=max(n['end'],tail['end'])
                continue
            tail['end']=n['start']
        item=dict(n)
        fixed.append(item)
        prev[key]=item
    return fixed


def verify(notes,result,n):
    before=raster(notes,2*n,DT/2)
    after=raster(result,2*n,DT/2)
    assert np.array_equal(before[:,:2],after[:,:2])
    assert all(r['end']>r['start']>=0 and r['part'] in 'SATB' for r in result)
    assert np.all(after.sum(axis=-1)<=2)
    for i in range(4):
        length=sum(r['end']-r['start'] for r in result if r['part']=='SATB'[i])
        assert abs(after[:,i].sum()*DT*.5-length)<.05
    print('Notes',len(notes),'->',len(result),'added seconds',
          np.round((after&~before).sum(axis=(0,2))*DT/2,2),'removed',
          np.round((before&~after).sum(axis=(0,2))*DT/2,2))


def main():
    notes,z=load()
    s=stereo(z)
    att=attacks(z)
    result=solve(notes,z,s,att,pulse_grid())
    verify(notes,result,len(z['shift']))
    (ROOT/'tenor_m.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
