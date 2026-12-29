"""Restore sustained low voices in a blind SATB estimate from stereo audio.

Inputs beside this file: choir.wav, voice_g.json and evidence.npz (also
accepted under v4/temp). Times in the JSON are seconds. The NPZ arrays raw
and scale start at MIDI 32. Shift is a tuning offset in semitones. All
three arrays advance in 40 ms steps. The output octave_j.json permits
two simultaneous pitches per section for divisi. Upper voices stay fixed.
"""
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import rfft
from scipy.io.wavfile import read
from scipy.signal import resample_poly

ROOT = Path(__file__).parent
DT = .04
PITCH = np.arange(35, 57)


def smooth(z, seconds):
    return ndi.gaussian_filter1d(z, seconds / DT, axis=0, mode="nearest")


def load():
    path = ROOT/"evidence.npz"
    if not path.exists():
        path = ROOT/"v4/temp/evidence.npz"
    with np.load(path) as z:
        data = {k:z[k] for k in ("shift","raw","scale")}
    if any(data[key].shape[0] != len(data["shift"]) for key in ("raw","scale")):
        raise ValueError("Tuning and pitch evidence have different frame counts")
    return json.loads((ROOT/"voice_g.json").read_text(encoding="utf-8")), data


def analyze(data):
    """Track the first, second, third, fifth and seventh partials of each pitch."""
    # Retain complex left and right spectra until computing local cross power.
    fs, x = read(ROOT/"choir.wav")
    if x.ndim == 1:
        x = np.tile(x[:,None],(1,2))
    rate = 4000
    g = gcd(rate,fs)
    x = resample_poly(x[:,:2].astype(np.float32),rate//g,fs//g,axis=0)
    length, nfft = 1760, 8192
    half = length//2
    x=np.pad(x, ((half,half+2*int(rate*DT)),(0,0)))
    frames = np.lib.stride_tricks.sliding_window_view(x, length, axis=0)[::int(rate*DT)]
    window = np.hanning(length).astype(np.float32)
    n = len(data['shift'])
    if len(frames) < n:
        raise ValueError("The audio is shorter than its 40 ms evidence grid")
    centers = 440 * 2**((PITCH[None,:]+data['shift'][:,None]-69)/12)
    # Keep only local peaks within 75 cents of the tuned target.
    freq = np.arange(nfft//2+1)*rate/nfft
    f0 = centers[:,:,None] * np.array([1.,2.,3.,5.,7.])[None,None,:]
    nh = f0.shape[2]
    fields = np.empty((n,len(PITCH),nh,5),np.float32)
    noise, top = np.empty(n),np.empty(n)
    for i in range(0,n,64):
        sl = slice(i,min(i+64,n))
        F = rfft(frames[sl]*window,nfft,axis=-1,workers=2) * (2/window.sum())
        L,R = F[:,0,:], F[:,1,:]
        amp = np.hypot(abs(L),abs(R)) / np.sqrt(2)
        noise[sl] = np.median(amp[:,(freq>=39)&(freq<=57)],axis=1)
        top[sl] = amp[:,(freq>=60)&(freq<=1600)].max(axis=1)
        peaks = (amp>np.roll(amp,1,1))&(amp>np.roll(amp,-1,1))
        for h in range(nh):
            target=f0[sl,:,h]
            span = int(np.max(target)*.046*nfft/rate) + 3
            k = np.rint(target*nfft/rate).astype(int)[:,:,None]+np.arange(-span,span+1)
            err = 12*np.log2(freq[k]/target[:,:,None])
            t = np.arange(len(amp))[:,None,None]
            weights = np.exp(-.5*(err/.40)**2)
            merit = amp[t,k]*weights * (peaks[t,k]+.02)
            best = np.take_along_axis(k,np.argmax(merit,axis=-1)[:,:,None],axis=-1)[:,:,0]
            t = t[:,:,0]
            delta = 12*np.log2(freq[best]/target)
            cross = L[t,best]*R[t,best].conj()
            fields[sl,:,h,0] = amp[t,best]
            fields[sl,:,h,1] = delta
            fields[sl,:,h,2] = cross.real
            fields[sl,:,h,3] = cross.imag
            fields[sl,:,h,4] = peaks[t,best] * (abs(delta)<.75)
    A,D,Cr,Ci,good = fields.transpose(3,0,1,2)
    # Average complex cross power before taking its magnitude. Unstable
    # interchannel phase cancels, including for high-energy diffuse noise.
    coherence = np.hypot(smooth(Cr,.18),smooth(Ci,.18))/(smooth(A*A,.18)+1e-8)
    amp = np.sqrt(smooth(A**2 * good * np.exp(-.5*(D/.51)**2),.105))
    rms = np.sqrt(smooth(top**2,.15))[:,None,None] + 1e-7
    base = smooth(noise,.18)[:,None,None]
    base = np.maximum(base,np.percentile(base,50)*.55 + 1e-7)
    err = smooth(D*A*good,.18)/(smooth(A*good,.18)+1e-7)
    return amp,coherence,rms,base,err


def ranges(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)


def tracks(z, features):
    """Gate salience by independent fundamental energy, then bridge short dips."""
    amp,coh,rms,noise,err = features
    n = len(rms)
    raw = smooth(z["raw"][:,PITCH-32],.095)
    scale = z["scale"][:,PITCH-32]
    snr,rel = (amp/noise)[:,:,0],(amp/rms)[:,:,0]
    # A source an octave higher can create even harmonics. Require actual
    # first-partial power, then look for odd overtones and a tracked octave.
    support = np.minimum(amp/noise/7,amp/rms/.045).clip(0,1)
    odd = .5*support[:,:,2] + .3*support[:,:,3] + .2*support[:,:,4]
    fund = (.54*np.log2(np.maximum(snr,1e-5)/6.5) +
            .46*np.log2(np.maximum(rel,1e-5)/.019)).clip(-2,1.1)
    score = (.52*fund + .96*(raw-.37) + .37*(odd-.45) +
             .18*(support[:,:,1]-.5)+ .33*(coh[:,:,0]-.55) -
             .48*np.maximum(abs(err[:,:,0])-.36,0) -
             .85*(1-scale)**1.5)
    score -= (PITCH[None,:]<39)*.42
    score -= (PITCH[None,:]>=51)*.24
    score -= (PITCH[None,:]>=54)*.09
    score[(rel<.006)|(snr<2.8)|(rms[:,:,0]<np.percentile(rms,70)*.06)] = -1
    # Resolve competing semitones by sustained support and tonal context.
    quality = smooth(score,.2)
    near = ndi.maximum_filter1d(quality,3,axis=1)
    score -= 1.7 * (near-quality)
    result = []
    for k,m in enumerate(PITCH):
        accept = smooth(score[:,k],.09)>.03
        for a,b in ranges(~accept):
            if 0<a and b<n and b-a<=9 and np.mean(score[a:b,k])>-.65:
                accept[a:b]=True
        for a,b in ranges(accept):
            ix=slice(a,b)
            mean_raw = raw[ix,k].mean()
            if (b-a<10 or mean_raw<.19 or score[ix,k].mean()<.17 or
                np.median(snr[ix,k])<4.4 or np.mean(rel[ix,k])<.012 or
                np.mean(odd[ix,k])<.21):
                continue
            result.append((a,b,int(m),score[ix,k].mean(), mean_raw))
    return sorted(result)


def grid(notes,n):
    # Use twice the spectral frame rate to preserve the seed's boundary times.
    active=np.zeros((n,4,128),bool)
    for r in notes:
        a,b = [round(r[key]*2/DT) for key in ('start','end')]
        active[a:b,"SATB".index(r['part']),r['midi']]=True
    return active


def proposals(notes,z,features,events):
    amp,_,rms,_,err=features
    n = len(rms)*2
    seed=grid(notes,n)
    # Don't hallucinate extra voices in unison sections.
    harmony = seed.any(axis=1).sum(axis=1)>=3
    harmony = ndi.maximum_filter1d(harmony, size=81)
    male = ndi.maximum_filter1d(seed[:,2:].any(axis=(1,2)),size=151)
    additions=np.zeros((n,128),np.float32)
    for a,b,m,v,q in events:
        k = m-PITCH[0]
        d = (b-a)*DT
        # Reject transient glides, diffuse rumble and low-confidence semitones.
        if (d<.68 or q<.37 or (m<40 and (q<.68 or v<.82)) or
                (m>=52 and q<.43) or m>54 or
                z["scale"][a:b,m-32].mean()<.47):
            continue
        if (np.mean(abs(err[a:b,k,0]))>.42 and q<.58):continue
        # The direct partial has to be audible throughout. Limit reverberant
        # tails using each tone's own nearby peak, even under a louder vowel.
        x=amp[a:b,k,0]
        local=ndi.maximum_filter1d(x, size=31)
        strong=(x>np.maximum(.33*local,.42*np.percentile(x,75)))
        for l,r in ranges(~strong):
            if l>0 and r<len(x) and r-l<=9:strong[l:r]=True
        for l,r in ranges(strong):
            if r-l<13:continue
            s,e = (a+l)*2,(a+r)*2
            if np.mean(harmony[s:e]&male[s:e]) < .55:continue
            # Reward real fundamentals and sustained, consonant partials.
            confidence=.60 + .53*min(1.,v) + .45*q
            if m<51:confidence+=.24
            if m<=45 and q>=.48:confidence+=.39
            if m<=45 and q>=.70:confidence+=.38
            if m>=52:confidence-=.12
            additions[s:e,m]=confidence
    return seed,additions


def choices(original,added):
    """Generate register-ordered divisi configurations for this time span."""
    tenor,bass = original
    if not added.any():
        return [(frozenset([(i,int(k)) for i,row in enumerate(original)
                             for k in np.flatnonzero(row)]),0.)]
    lut=[]
    for pitch in np.flatnonzero(original.any(axis=0)|(added>0)):
        p=int(pitch)
        if tenor[p] and bass[p]:
            lut.append(((1,p,2.5),))
            lut.append(((0,p,2.5),))
            continue
        conf=float(added[p])
        prev=bool(tenor[p] or bass[p])
        # A single peak between semitones cannot support two nearby notes.
        if prev and not conf and 0 < p <= 50:
            neighbors = max(added[p-1],added[p+1])
            if neighbors>1 and not tenor[p]:continue
        wt=conf if not prev else (2.0+.35*conf)
        opts=[]
        if (not tenor[p] and p<=57) or bass[p]:
            opts.append((1,p,wt-(.18 if p>=54 else 0)))
        if tenor[p] or 52<=p<=56:
            penalty=(0 if tenor[p] else (.32 if bass[p] else .16))
            opts.append((0,p,wt-penalty))
        lut.append(opts)
    states=[(frozenset(),0.)]
    for opts in lut:
        new=[]
        for part,p,reward in opts:
            for state,value in states:
                if sum(1 for i,j in state if i==part)>=2:continue
                if part==1 and any(i==0 for i,j in state):continue
                if any(abs(p-j)==1 and (not original[part,p] or not original[i,j])
                       for i,j in state):continue
                new.append((state|{(part,p)},value+reward))
        states+=new
    needed = {(0,int(p)) for p in np.flatnonzero(tenor)}
    states = [item for item in states if item[0]>=needed]
    states.sort(key=lambda a:-a[1])
    return states[:32]


def decode(seed,added):
    """Choose a continuous register assignment by dynamic programming.

    Evaluate only spans with constant candidates. Score a pitch per second
    of support, charging once for each start, stop or section change.
    """
    active=seed[:,2:]
    changes=np.any(active[1:]!=active[:-1],axis=(1,2))|np.any(added[1:]!=added[:-1],axis=1)
    ix=np.r_[0,np.flatnonzero(changes)+1,len(active)]
    prev=[frozenset()]
    costs=np.zeros(1)
    history=[]
    for l,r in zip(ix[:-1],ix[1:]):
        cur=choices(active[l],added[l])
        scores=[]
        links=[]
        for state,value in cur:
            transitions=costs-np.array([.205*len(state^s) for s in prev])
            best=np.argmax(transitions)
            scores.append(transitions[best]+value*(r-l)*DT*.5)
            links.append(best)
        prev=[s for s,v in cur]
        costs=np.asarray(scores)
        history.append((l,r,prev,links))
    last=np.argmax(costs)
    chosen=np.zeros_like(active)
    for l,r,states,links in reversed(history):
        for part,p in states[last]:
            chosen[l:r,part,p]=True
        last=links[last]
    return chosen


def reassemble(notes,chosen,features):
    result=[r for r in notes if r['part'] in 'SA']
    amp=features[0]
    onsets=np.zeros(len(chosen)+1)
    for row in notes:
        onsets[round(row['start']*2/DT)]+=1
    onsets=ndi.uniform_filter1d(onsets,13)*13
    for i,role in enumerate('TB'):
        for m in np.flatnonzero(chosen[:,i].any(axis=0)):
            orig=[(round(x['start']*2/DT),round(x['end']*2/DT))
                  for x in notes if x['part']==role and x['midi']==m]
            for a,b in ranges(chosen[:,i,m]):
                if b-a<10 and (a,b) not in orig and not any(l<b and a<r for l,r in orig):continue
                # Keep genuine re-attacks from the seed, never quantize to a beat.
                cuts = {l for l,r in orig if any(s==l for t,s in orig) and a+10<=l<=b-10}
                if b-a>=65 and m in PITCH:
                    trace = np.repeat(amp[:,m-PITCH[0],0],2)
                    local = ndi.maximum_filter1d(trace,51)
                    minima = ndi.minimum_filter1d(trace,19)
                    for off in np.flatnonzero((trace[a:b]==minima[a:b])&
                                              (trace[a:b]<.46*local[a:b])&
                                              (onsets[a:b]>=1.95)):
                        t = int(a+off)
                        if (min(abs(t-s) for s in cuts|{a,b})>=21 and
                           trace[t+3:t+18].max()>trace[t]*1.65):
                            cuts.add(t)
                bounds=sorted(cuts|{a,b})
                result.extend(dict(start=round(float(x)*DT*.5,3),end=round(float(y)*DT*.5,3),
                                   midi=int(m),part=role) for x,y in zip(bounds[:-1],bounds[1:]))
    return sorted(result,key=lambda x:(x['start'],'SATB'.index(x['part']),-x['midi']))


def main():
    notes,z=load()
    features=analyze(z)
    events=tracks(z,features)
    seed,added=proposals(notes,z,features,events)
    chosen=decode(seed,added)
    result=reassemble(notes,chosen,features)
    final=grid(result,len(seed))
    assert np.array_equal(seed[:,:2],final[:,:2])
    assert not np.any(seed[:,2] & ~final[:,2])
    assert not np.any(final.sum(axis=-1)>2)
    assert all(r['start']<r['end'] for r in result)
    print('Events',len(notes),len(result),'new seconds by part',
          np.round((final&~seed).sum(axis=(0,2))*DT/2,2),'removed',
          np.round((seed&~final).sum(axis=(0,2))*DT/2,2))
    (ROOT/'octave_j.json').write_text(json.dumps(result,indent=1)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()
