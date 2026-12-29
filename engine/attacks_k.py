"""Refine note boundaries using vocal articulation in the user's stereo recording."""
from pathlib import Path
import json
import numpy as np
from scipy import fft, ndimage as ndi, signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent
STEP = .02

def db(power):
    return 10*np.log10(np.maximum(1.e-14,power))

def smooth(data,sigma):
    return ndi.gaussian_filter1d(data,sigma,axis=0,mode='nearest')

def spectrum():
    rate, wav = wavfile.read(ROOT/'choir.wav',mmap=True)
    stride = round(rate*STEP)
    width = 4*stride
    window = np.hanning(width).astype(np.float32)
    norm = 1 / (np.iinfo(wav.dtype).max if wav.dtype.kind=='i' else 1)
    data = np.pad(wav,((width//2,width//2),(0,0)))
    frames = np.lib.stride_tricks.sliding_window_view(data,width,axis=0)[::stride]
    F = fft.rfftfreq(width,1/rate)
    flo = np.searchsorted(F,5000)
    fhi = np.searchsorted(F,13500)
    spec = np.empty((len(frames),2,flo),np.float32)
    noise = np.empty((len(frames),2,2),np.float32)
    for i in range(0,len(frames),128):
        fr = frames[i:i+128].astype(np.float32)
        z = fft.rfft(fr*(norm*window),axis=2,workers=2)[:,:,:fhi]
        power = z.real**2+z.imag**2
        spec[i:i+len(fr)] = power[:,:,:flo]
        hf = power[:,:,flo:fhi]
        noise[i:i+len(fr),:,0] = np.mean(hf,axis=2)
        noise[i:i+len(fr),:,1] = np.median(hf,axis=2)
    return F[:flo],spec,noise

def global_features(freq,spec,noise):
    # A weighted average of log-spaced bands detects changes in vowel shape.
    edges = np.unique(np.searchsorted(freq,np.geomspace(90,5000,35)))
    energies = np.add.reduceat(spec,edges[:-1],axis=2)
    total = np.sum(energies,axis=2)
    env = db(smooth(total,1.5))
    lo = db(smooth(np.sum(spec[:,:,8:88],axis=2),1.5))
    hi = db(smooth(np.sum(spec[:,:,88:],axis=2),1.5))
    hf = db(smooth(noise[:,:,1],1.4))
    reference = ndi.percentile_filter(env,75,size=(101,1))
    x = smooth(energies,2.5)**.35
    x /= np.maximum(1.e-12,np.linalg.norm(x,axis=2,keepdims=True))
    dist = np.sqrt(np.sum((np.roll(x,-6,axis=0)-np.roll(x,6,axis=0))**2,axis=2))
    low = ndi.minimum_filter1d(lo,5,axis=0)
    high = ndi.minimum_filter1d(hi,5,axis=0)
    future = lambda z: np.roll(ndi.maximum_filter1d(z,9,axis=0),-8,axis=0)
    past = lambda z: np.roll(ndi.maximum_filter1d(z,9,axis=0),8,axis=0)
    a = np.stack([env,lo,hi,hf-reference,dist*20,future(lo)-low,
                  future(hi)-high, np.minimum(past(hi),future(hi))-high,
                  hf - ndi.percentile_filter(hf,35,size=(41,1))],axis=2)
    return a.mean(axis=1)

def harmonic_energy(freq, integral, tuning, midi):
    f0 = 440 * 2.0**((midi+tuning-69)/12.)
    max_h = min(14,int((freq[-1]-160)/max(f0)))
    harmonics = f0[:,None] * np.arange(1,max_h+1)
    center = np.rint(harmonics/freq[1]).astype(int)
    bandwidth = (15+.026*harmonics)/freq[1]
    frame = np.arange(len(tuning))[:,None]

    low = np.maximum(0,np.rint(center-bandwidth).astype(int))
    high = np.minimum(len(freq),np.rint(center+bandwidth+1).astype(int))
    energy = integral[frame,:,high]-integral[frame,:,low]
    return energy

def harmonic_change(H):
    x = db(smooth(np.maximum(H,0),1.5))
    x=np.maximum(x,x.max(axis=1,keepdims=True)-40)
    p=smooth(x,3.)
    future=np.roll(p,-9,axis=0)
    past=np.roll(p,9,axis=0)
    difference=future-past

    coloration=np.std(difference,axis=1)
    attack=np.mean(np.maximum(difference,0),axis=1)
    dip=np.mean(np.minimum(past,future)-x,axis=1)
    contour=np.std(difference[:,:5],axis=1)
    rise=np.mean(future-x,axis=1)
    amplitude=np.mean(x,axis=1)
    return np.stack([coloration,attack,dip,contour,rise,amplitude],axis=2).mean(axis=1)


def collect_runs(notes):
    """First remove arbitrary subdivisions. Save the old cuts as weak priors."""
    runs=[]
    for part in 'SATB':
        track=sorted((n for n in notes if n['part']==part),key=lambda n:n['start'])
        prev={}
        for n in track:
            m=n['midi']
            old=prev.get(m)
            if old and n['start']<=old['end']+.181 and not any(
                  old['end']+.015 < k['start'] < n['start']-.01 and
                  k['midi']!=m for k in track):
                old['cuts'].append(n['start'])
                old['end']=max(old['end'],n['end'])
            else:
                r=dict(n,cuts=[])
                prev[m]=r
                runs.append(r)
    return sorted(runs,key=lambda n:n['start'])

def frame(t):
    return round(t/STEP)

def density_and_changes(runs,evidence):
    active=np.zeros((len(evidence),53),bool)
    change=np.zeros_like(active,dtype='float32')
    for r in runs:
        a,b,m=frame(r['start']),frame(r['end']),r['midi']-32
        active[a:b,m]=True
        # Tiny, weak fragments are unreliable timing anchors.
        strength=np.clip((b-a)/24,0,1)*np.clip(np.mean(evidence[a:b,m])/.56,.25,1)
        change[a,m]=max(change[a,m],strength)
    density=smooth(active.sum(axis=1).astype(float),4)
    return density,ndi.gaussian_filter1d(change,4,axis=0)*10

def local_pulse(runs):
    lengths=np.array([r['end']-r['start'] for r in runs])
    times=np.array([r['start'] for r in runs])
    valid=(lengths>.39)&(lengths<1.6)
    choices=np.arange(.45,.84,.01)
    # Several neighboring short steps set the subdivision in rubato passages.
    errors=np.abs(lengths[valid,None]/choices)
    matching=np.exp(-.5*((errors-1)/.17)**2)+.36*np.exp(-.5*((errors-2)/.22)**2)
    pulse={}
    for t in np.unique(times):
        weights=np.exp(-.5*((times[valid]-t)/6.)**2)
        vote=(weights[:,None]*matching).sum(axis=0)
        pulse[t]=choices[np.argmax(vote+.15*np.exp(-.5*((choices-.62)/.11)**2))]
    return pulse

def trim_release(r,h,ev,g,density):
    a,b=frame(r['start']),frame(r['end'])
    if b-a<33: return b
    # Reverb can carry a convincing pitch after a phrase. Require a sustained
    # decay, measured relative to this note, before ending the voiced region.
    amplitude=h[:,5]
    idx=np.arange(max(a+18,b-52),b-5)
    if not len(idx): return b
    local=g[:,0]
    for i in idx:
        before=slice(max(a,i-42),i)
        after=slice(i,b)
        if np.max(local[before])-np.min(local[after])<9 and np.max(ev[after])<.65 and np.max(amplitude[before])-np.min(amplitude[after])<8.5:
            continue
        if np.max(local[before])-np.min(local[after])<9 and np.min(ev[after])>=.23:
            continue
        upper=np.percentile(local[before],80)
        lost=upper-np.percentile(local[after],90)
        harmonic_loss=np.percentile(amplitude[before],80)-np.percentile(amplitude[after],85)
        unvoiced=np.percentile(ev[after],80)<.23
        if (lost>9.0 and (harmonic_loss>3.0 or density[i]<1.3)) or (unvoiced and harmonic_loss>8.5 and b-i>8):
            return i
    return b

def articulation_scores(r,h,ev,g,noise,density,change,pulse,b):
    a=frame(r['start'])
    m=r['midi']-32
    idx=np.arange(a,b)
    # Local pulse is a preference, never sufficient evidence for an attack.
    period=pulse/STEP
    count=max(1,round((b-a)/period))
    grid=(b-a)/count
    if abs(grid/period-1)>.16: grid=period
    beat=np.exp(-.5*(((idx-a+grid/2)%grid-grid/2)/5.)**2)
    nearest=np.zeros(len(idx))
    for t in r['cuts']:
        nearest=np.maximum(nearest,np.exp(-.5*((idx-frame(t))/5.)**2))
    sync=(change[idx].sum(axis=1)-change[idx,m]).clip(0,2)
    dense=np.clip(density[idx]-1.,0,1)
    color,attack,dip,contour,rise,amp=h[idx].T
    # Local high-frequency explosions in both channels indicate fricatives.
    # Pair the burst with the following vowel, using spatial balance to
    # reduce cross-talk in staggered entries.
    hiss=g[:,8].clip(0,21)*np.clip((g[:,3]+78)/10,0,1)
    azimuth=db(noise[:,0,1])-db(noise[:,1,1])
    side=np.clip((np.percentile(azimuth[hiss>8],85) if np.any(hiss>8) else 4),2.,7.)
    seat=side*dict(S=1.,A=.10,T=-.8,B=-.55)[r['part']]
    confidence=1.-dense[:,None]*.78
    prev=np.clip(idx[:,None]-np.arange(0,13),0,len(g)-1)
    placement=np.exp(-.5*((azimuth[prev]-seat)/2.65)**2)
    consonant=(hiss[prev]*(confidence+(1.-confidence)*placement)*
               np.exp(-.5*((np.arange(13)-6)/4.)**2)).max(axis=1)
    # A change in several harmonic ratios is considerably more reliable than
    # just a dip in total level, which is common in long choral vowels.
    vowel=np.minimum(1.6,np.maximum(0.,color-1.85)/2.9)
    swell=np.clip((attack-1.2)/4.,0,1.5)
    fresh=np.clip((g[idx,5]-5)/8,0,1.25)
    flux=np.clip((g[idx,4]-5)/5,0,1)
    breath=np.clip((consonant-4)/10.,0,1.5)
    salience=.77*vowel+.29*swell+.30*fresh+.22*flux+.87*breath
    timing=.18*nearest+.18*beat+(.24*sync)*dense
    score=salience+timing-.52*dense
    # Suppress leakage from other changing pitches. Low harmonics contain
    # a stronger signature of the individual pitch than upper partials.
    score-=dense*.18*(1.-nearest)*np.clip(1.-breath,0.,1.)
    score+=dense*np.clip((contour-3.)/5.,-.25,.3)
    score+=.19*dense*nearest
    score+=.14*dense*(breath>.5)

    score-=np.clip((g[a,0]-g[idx,0]-10.)/7.,0,1.) * (1.-np.clip(fresh,0,1))
    # Don't count a consonant heard at the end of a fading note as a restart.
    base=smooth(g[:,0],3.)
    baseline=ndi.maximum_filter1d(base,41)
    score-=np.clip((baseline[idx]-base[np.minimum(len(ev)-1,idx+9)]-8)/6,0.,1.)

    # Discount leakage from stronger voices when the candidate pitch has
    # almost disappeared. Do not suppress a genuine restart from silence.
    post=np.minimum(len(ev)-1,idx+7)
    score-=np.clip((.43-ev[post])*2,0,.55)
    if m>=12:
        # A new fundamental one octave lower can masquerade as a fresh
        # attack of the current note during a voice handover.
        score-=np.clip(change[idx,m-12]*1.15*(.88-ev[post]),0,.50)
    score-=np.clip((-rise-1.)/5,0,.65)
    return score, np.stack([color,attack,g[idx,4],consonant,sync,beat,nearest],axis=1)

def split_points(r,h,ev,g,noise,density,change,pulse,b,trace=False):
    a=frame(r['start'])
    if b-a<35: return []
    score,feat=articulation_scores(r,h,ev,g,noise,density,change,pulse,b)
    margin=max(22,round(.69*pulse/STEP))
    adjusted=score.copy()
    if (b-a)*STEP<.98 and not r['cuts']: return []
    # A second weak articulation can be masked by resonance of the first
    # in unison. A consonant or distinct harmonic change on one beat lends
    # support to vowel changes on the adjacent beats.
    sparse=np.mean(density[a:b])<1.23
    if sparse and (b-a)*STEP>3.35*pulse:
        step=pulse/STEP
        for i in range(margin,b-a-margin):
            if feat[i,0]<3.0: continue
            left=score[max(margin,i-round(1.3*step)):max(margin,i-round(.77*step))]
            right=score[min(len(score)-margin,i+round(.77*step)):min(len(score)-margin,i+round(1.3*step))]
            neighbor=max(left.max(initial=0.),right.max(initial=0.))
            if neighbor>.93: adjusted[i]+=.34
            if neighbor>.63 and feat[i,0]>3.2: adjusted[i]+=.10
    # In a passage with soft attack consonants, look for paired vowel
    # transitions following a clear fricative. Require movement in the
    # lower partials, which are less likely to represent a different note.
    prior=max(0,a-14)
    hiss=g[prior:a+6,8]
    if (len(hiss) and hiss.max()>8 and b-a>3*pulse/STEP
            and np.percentile(ev[a:a+round(2.5*pulse/STEP)],60)>.67):
        period=pulse/STEP
        lower=h[a:b,3]
        art=.6*feat[:,0]+.4*lower
        j=np.arange(len(score))
        early=np.where((j>=max(margin,.84*period))&(j<1.33*period),art,-1)
        late=np.where((j>1.66*period)&(j<2.33*period),art,-1)
        i1,i2=early.argmax(),late.argmax()
        if (early[i1]>2.8 and late[i2]>3.4 and i2-i1>=margin
            and i2-i1<1.48*period and min(ev[a+i1],ev[a+i2])>.45):
            for i in (i1,i2):
                adjusted[i]=max(adjusted[i],1.25)
    # Strongly attenuate the trailing edge of the previous vowel when the
    # first syllable grows slowly at the start of a phrase.
    if b-a>2*margin and g[a+margin,0]-g[a,0]>9:
        adjusted[margin:margin+5]-=.55

    # During very long steady pitches, a soft fricative may be the only
    # audible onset. Require the pitch to be supported past the burst.
    if b-a>8*pulse/STEP:
        raw=g[a:b,8]*np.clip((g[a:b,3]+77)/8,0,1)
        for k in signal.find_peaks(raw,distance=margin,height=8.5)[0]:
            i=k+6
            if i<margin or i>=b-a-margin: continue
            if (ev[a+i:a+i+10].mean()>.74 and
                    adjusted[max(0,i-55):i+55].max()<1.04 and
                    feat[i,2]>2.6):
                adjusted[i]=1.05
    adjusted[:margin]=-1
    adjusted[-margin:]=-1
    # Non-maximal suppression removes several peaks surrounding one sibilant.
    peaks=signal.find_peaks(adjusted,height=.65,distance=margin)[0]
    if trace and len(peaks):
        print(r['part'],r['midi'],r['start'],r['end'],'->',round(b*STEP,2),' '.join(
              f'{(i+a)*STEP:.2f}/{score[i]:.2f}('+','.join(f'{v:.1f}' for v in feat[i])+')' for i in peaks))
    accepted=[a+i for i in peaks if adjusted[i]>=1.04]
    return accepted

def refine(notes,trace=False):
    path=ROOT/'evidence.npz'
    if not path.exists(): path=ROOT/'v4'/'temp'/'evidence.npz'
    freq,spec,noise=spectrum()
    with np.load(path) as data:
        tuning=np.interp(np.arange(len(spec))/2,np.arange(len(data['shift'])),data['shift'])
        evidence=np.repeat(data['evidence'],2,axis=0)[:len(spec)]
    g=global_features(freq,spec,noise)
    integral=np.cumsum(np.pad(spec,((0,0),(0,0),(1,0))),axis=2,dtype='float64')
    runs=collect_runs(notes)
    density,change=density_and_changes(runs,evidence)
    pulse=local_pulse(runs)
    features={}
    out=[]
    for r in runs:
        m=r['midi']
        if m not in features:
            features[m]=harmonic_change(harmonic_energy(freq,integral,tuning,m))
        h=features[m]
        ev=evidence[:,m-32]
        original=slice(frame(r['start']),frame(r['end']))
        if r['end']-r['start']<.46 and np.max(ev[original])<.3:
            continue
        b=trim_release(r,h,ev,g,density)
        # If the ending is swallowed by a lower octave, truncate the
        # reverberant tail at the handover instead of splitting both notes.
        a=frame(r['start'])
        if m>=44 and b-a>75 and np.percentile(ev[a:b],75)>.88:
            arrivals=signal.find_peaks(change[max(a+30,b-55):b,m-44],height=.78)[0]
            for i in arrivals+max(a+30,b-55):
                if b-i>9 and np.percentile(ev[i:b],80)<.62:
                    b=int(i)
                    break
        points=[frame(r['start'])]+split_points(r,h,ev,g,noise,density,change,pulse[r['start']],b,trace)+[b]
        # Notes separated by a marked pause can share pitch. Trim each
        # isolated decay without shifting the following attack.
        for start,end in zip(points,points[1:]):
            if end!=b and end-start>=40:
                core=g[start+5:end-15,0]
                valley=g[end-20:end,0]
                if len(core) and np.percentile(core,65)-np.percentile(valley,30)>15:
                    below=np.where(valley<np.percentile(core,65)-10)[0]
                    if len(below)>5: end=end-20+int(below[0])

            out.append(dict(start=round(start*STEP,2),end=round(end*STEP,2),midi=m,part=r['part']))
    return sorted(out,key=lambda n:(n['start'],'SATB'.index(n['part']),n['midi']))

if __name__=='__main__':
    notes=json.loads((ROOT/'voice_g.json').read_text(encoding='utf-8-sig'))
    result=refine(notes)
    (ROOT/'attacks_k.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f'{len(notes)} input, {len(collect_runs(notes))} pitch runs, {len(result)} notes after verification')
