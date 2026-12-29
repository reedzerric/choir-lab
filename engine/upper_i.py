"""Blind repeated-melody and divisi experiment for a choir recording.

Run with Python, NumPy and SciPy in the folder containing choir.wav and
the two upstream note lists. Both the contour and any entry lag are
estimated from those files and the recording. No score metadata is used.

Use transcribe(notes, combined) to get just events, or infer(notes, combined)
for the companion diagnostic trace. Time fields are seconds, pitches MIDI.
This approach requires a substantial shared upper-voice statement to learn
a contour. A staggered entry is a phrase-level inference. The microphone
cannot establish who doubles whom during simultaneous unison notes.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d
import json
ROOT=Path(__file__).resolve().parent
FPS=25


def load():
    npz=ROOT/'evidence.npz'
    with np.load(npz if npz.exists() else ROOT/'v4/temp/evidence.npz') as d:
        return {k:d[k] for k in d.files}


def spectrum(audio, shift):
    sr, y=wavfile.read(audio,mmap=True)
    if y.ndim==1:y=y[:,None]
    y=resample_poly(y.astype(np.float32),8000,sr,axis=0)
    padding=max(1600,320*len(shift)+800-len(y))
    y=np.pad(y,((800,padding),(0,0)))
    win=np.hanning(1600).astype(np.float32)[:,None]
    pitch=np.arange(32,85)
    amp=np.zeros((len(shift),len(pitch),y.shape[-1]),dtype=np.float32)
    for a in range(0,len(shift),128):
        ts=np.arange(a,min(len(shift),a+128))
        block=y[ts[:,None]*320+np.arange(1600)]
        fft=np.abs(rfft(block*win,n=4096,axis=1))
        peak=440*2**((pitch[None,:]+shift[ts,None]-69)/12)
        bins=4096/8000*peak[:,:,None]*2**(np.linspace(-.47,.47,9)/12)
        inds=np.rint(bins).astype(int)
        fft[:,-1]=0
        val=fft[np.arange(len(ts))[:,None,None],np.minimum(2048,inds)]
        amp[ts]=np.max(val,axis=-2)
    return amp


def template(notes):
    # Learn the longest monophonic stretch of the upper line
    # shared across both parts, collapsing uncertain repeated syllables.
    def note_key(n):
        return n['midi'],n['start'],n['end']
    altos={note_key(n) for n in notes if n['part']=='A'}
    both=[dict(n) for n in notes if n['part']=='S' and note_key(n) in altos]
    groups=[]
    for n in sorted(both,key=lambda x:x['start']):
        if not groups or n['start']-groups[-1][-1]['end']>.2:groups.append([])
        if groups[-1] and groups[-1][-1]['midi']==n['midi']:
            groups[-1][-1]['end']=n['end']
        else: groups[-1].append(n)
    if not groups:return []
    return max(groups,key=len)


def features(d,amp):
    ev=d['evidence']
    f=np.linalg.norm(amp,axis=-1)
    # Emphasize new energy over the room tail using the change in
    # smoothed fundamental strength over a quarter of a second.
    a=gaussian_filter1d(f,1.5,axis=0)
    floor=max(np.quantile(np.max(a,axis=1),.75)*.035,1e-10)
    rise=np.log((a+floor)/(np.roll(a,6,axis=0)+floor))
    energy=gaussian_filter1d(np.clip(np.log((a+floor)/(floor+np.max(a,axis=1)[:,None]*.14))*.48+.5,0,1),1,axis=0)
    onset=gaussian_filter1d(np.clip(rise,0,1.2)*energy,1.8,axis=0)
    onset=np.roll(onset,-3,axis=0)
    onset[:3]=0
    onset[-3:]=0
    salience=.47*ev+.19*d['raw']+.34*energy
    return salience,onset,energy


def match(motif,sal,attack,tempo=1):
    # Score each possible landing frame by dynamic programming.
    n=len(sal)
    score=np.zeros(n)
    tracks=[]
    for k,note in enumerate(motif):
        p=note['midi']-32
        dur=(note['end']-note['start'])*FPS*tempo
        if k==len(motif)-1:dur=min(dur,2*FPS)
        lens=np.arange(max(5,round(dur*.66)),max(5,round(dur*1.42))+1)
        prefix=np.r_[0,np.cumsum(sal[:,p])]
        cost=np.full((len(lens),n),-1e6)
        for j,l in enumerate(lens):
            m=(prefix[l:n]-prefix[:n-l])/l
            cost[j,l:]=score[:-l]+m+.51*attack[:-l,p]-.095*((l/dur-1)/.29)**2
        best=cost.argmax(0)
        score=cost[best,np.arange(n)]
        tracks.append(lens[best])
    def trace(i):
        out=[]
        for note,t in zip(motif[::-1],tracks[::-1]):
            j=i-t[i]
            out.append((note['midi'],j,i))
            i=j
        return out[::-1]
    return score,trace


def align_pairs(motif,sal,attack,center,tempo=1.1):
    # Test for delayed parallel entries. For each plausible lag, dynamic
    # programming refits the entire motif with one shared timing curve.
    from scipy.ndimage import maximum_filter1d
    beats=np.array([n['end']-n['start'] for n in motif])
    pulse=np.median(beats[beats<=np.median(beats)])
    offsets=np.arange(round(pulse*1.25*FPS),round(pulse*5*FPS)+1,2)
    delays=offsets[:,None]
    width=round(tempo*beats.sum()*FPS*1.23)
    start=max(0,center-width)
    stop=min(center+round(FPS*5),len(sal))
    n=stop-start
    cols=np.arange(n)[None,:]
    delays=np.minimum(delays+cols,n-1)
    score=np.zeros_like(delays,dtype=float)
    tracks=[]
    attack=maximum_filter1d(attack,size=3,axis=0)
    for k,note in enumerate(motif):
        p=note['midi']-32
        dur=(note['end']-note['start'])*FPS*tempo
        if k==len(motif)-1:dur=min(dur,2*FPS)
        lens=np.arange(max(5,round(dur*.71)),max(5,round(dur*1.33))+1)
        signal=sal[start:stop,p]
        at=attack[start:stop,p]
        prefix=np.c_[np.zeros(len(delays)),np.cumsum(.5*(signal[delays]+signal),axis=1)]
        best=np.full_like(score,-1e6)
        ix=np.zeros_like(score,dtype=int)
        base=score+.35*(at[delays]+at)
        for l in lens:
            m=(prefix[:,l:n]-prefix[:,:n-l])/l
            cost=base[:,:-l]+m-.15*((l/dur-1)/.29)**2
            ix[:,l:][cost>best[:,l:]]=l
            np.maximum(best[:,l:],cost,out=best[:,l:])
        score=best
        tracks.append(ix)
    score[:,np.abs(np.arange(n)+start-center)>round(4*FPS)]=-1e6
    def trace(k):
        i=score[k].argmax()
        out=[]
        for note,t in zip(motif[::-1],tracks[::-1]):
            j=i-t[k,i]
            out.append((note['midi'],start+j,start+i))
            i=j
        return out[::-1]
    return offsets,score.max(1)/len(motif),trace


def field(notes,parts,shape):
    x=np.zeros(shape)
    for n in notes:
        if n['part'] in parts:
            b,c=round(FPS*n['start']),round(FPS*n['end'])
            if 32<=n['midi']<=84:x[b:c,n['midi']-32]=1
    return x


def detect(motif,sal,atk,d):
    from scipy.signal import find_peaks
    if len(motif)<9 or any(n['end']<=n['start'] or not 32<=n['midi']<=84 for n in motif):
        return []
    sc,tr=match(motif,sal,atk,1.07)
    out=[]
    dur=motif[-1]['end']-motif[0]['start']
    for i in find_peaks(sc,distance=round(dur*FPS*.6))[0]:
        if sc[i]/len(motif)<1.05:continue
        seq=tr(i)
        if seq[0][1]<0 or seq[0][1]/FPS<=motif[-1]['end']-.5:continue
        ev=np.array([d['evidence'][b:c,p-32].mean() for p,b,c in seq])
        if ev.mean()<.72 or np.quantile(ev,.2)<.5:continue
        offs,joint,trd=align_pairs(motif,sal,atk,i)
        k=int(joint.argmax())
        lag=int(offs[k])
        paired=2<=k<len(offs)-2 and joint[k]>joint[0]+.042 and joint[k]>np.median(joint)+.061
        if paired:
            pair=trd(k)
            evidence=[]
            for delta in (0,lag):
                E=[];F=[]
                for p,b,c in pair:
                    b,c=b+delta,c+delta
                    E.append(d['evidence'][b:c,p-32].mean() if c<len(sal) else 0.)
                    F.append(max(atk[max(0,b-3):b+4,p-32],default=0.))
                evidence.append([float(np.mean(E)),float(np.mean(np.array(F)>.45))])
            paired=all(e>.67 and f>.32 for e,f in evidence)
            if paired:seq=pair
        if not paired:
            # A harmonized restatement can depart from the unison tune.
            # Stop before a sustained note supported mostly by an octave
            # harmonic, retaining the original upper line from that point.
            for j,(p,b,c) in enumerate(seq):
                if (c-b>FPS and ev[j]<.62 and d['raw'][b:c,p-32].mean()<.36
                        and max(atk[b-3:b+4,p-32])<.23):
                    cutoff=j-int(j>0 and seq[j-1][2]-seq[j-1][1]<FPS)
                    if cutoff>=len(motif)*.55:seq=seq[:cutoff]
                    break
        checks=[]
        if paired:
            # Cross-check the timing in disjoint note ranges. A stable
            # stagger should recur on more than one conspicuous attack.
            for left,right in ((0,len(motif)//2),(len(motif)//2,len(motif))):
                opts,curve,_=align_pairs(motif[left:right],sal,atk,seq[right-1][2])
                checks.append(dict(first_index=left,num_notes=right-left,
                                   delay_seconds=float(opts[curve.argmax()]/FPS),
                                   gain_over_shortest_delay=round(float(curve.max()-curve[0]),4)))
        out.append({'items':seq,'checks':checks,'lag':lag if paired else 0,'score':float(sc[i]/len(motif)),
                    'lag_scores':[[float(j/FPS),round(float(v),4)] for j,v in zip(offs,joint)]})
    return out


def make(p,b,c,part):
    return dict(midi=int(p),start=round(float(b)/FPS,2),end=round(float(c)/FPS,2),part=part)


def viterbi(lo,hi,points,emission,atk,penalty=1.7):
    ps=np.asarray([0]+list(points))
    ds=np.abs(ps[:,None]-ps)
    cost=penalty+.065*np.minimum(ds,10)
    cost[0,:]=cost[:,0]=penalty*.65
    np.fill_diagonal(cost,0.)
    v=np.zeros(len(ps));v[1:]=-penalty*.5
    path=[]
    for t in range(lo,hi):
        extra=np.r_[0,atk[t,ps[1:]-32]]*.55
        m=v[:,None]-cost+extra[None,:]*(ds>0)
        q=m.argmax(0)
        path.append(q)
        v=m[q,np.arange(len(ps))]+np.r_[0,emission[t,ps[1:]-32]]
    j=int(np.argmax(v));steps=[]
    for q in path[::-1]:
        steps.append(ps[j])
        j=q[j]
    x=np.asarray(steps[::-1])
    ix=np.r_[0,np.flatnonzero(np.diff(x))+1,len(x)]
    return [(int(x[a]),int(a+lo),int(b+lo)) for a,b in zip(ix,ix[1:]) if x[a] and b-a>=6]


def residual(seg,d,sal,atk,base,combined,upper):
    from scipy.ndimage import maximum_filter1d
    seq,lag=seg['items'],seg['lag']
    lo,hi=seq[0][1],min(len(sal),seq[-1][2]+lag)
    main=field(upper,{'S','S2'},sal.shape)
    held=maximum_filter1d(main,9,axis=0)
    low=field(base,{'T','B'},sal.shape)
    pri=field(base,{'A'},sal.shape)
    alt=field(combined,{'A'},sal.shape)
    # Earlier direct sound does not demonstrate a continuing voice. Use
    # framewise pitch cue and prior assignment only as weak evidence.
    emo=.53*sal+.27*d['evidence']+.20*d['raw']-.62+.10*pri+.055*alt-.17*low
    emo-=.83*main+.20*held
    # A third entry is a soft prior only when multiple staggered attacks
    # are present. An isolated harmonic cannot create another voice.
    if lag:
        extra=[]
        for p,b,c in seq:
            b+=2*lag;c=min(hi,c+2*lag)
            if b>=c:break
            fresh=max(atk[b-4:b+5,p-32])
            energy=sal[b:c,p-32].mean()
            extra.append((p,b,c,float(fresh),float(energy)))
        for j,(p,b,c,f,e) in enumerate(extra):
            neighbors=extra[max(0,j-2):j+3]
            if sum(f1>.35 and e1>.6 for _,_,_,f1,e1 in neighbors)>=2 and e>.57:
                emo[b:c,p-32]+=.28+.18*min(1,f)
                if f>.43:emo[b:c,p-32]+=.6*main[b:c,p-32]
    notes=[]
    if not lag:
        # Extra high notes require a coherent moving phrase. Otherwise
        # the lower line is best described as alto or a decaying lead.
        alt_high=emo.copy()+.10*field(base,{'S'},sal.shape)
        alt_high[:, :67-32]-=.08
        alt_high+=.075*pri
        cand=viterbi(lo,hi,range(66,77),alt_high,atk,1.45)
        clusters=[]
        for p,b,c in cand:
            if not clusters or b-clusters[-1][-1][2]>7:clusters.append([])
            clusters[-1].append((p,b,c))
        for cluster in clusters:
            if len(cluster)<3 or max(p for p,b,c in cluster)<68:continue
            b,c=cluster[0][1],cluster[-1][2]
            # A separate candidate below a moving upper pair is needed.
            support=0
            for p,u,v in cluster:
                other=emo[u:v,59-32:p-33]
                if other.size:support+=int((other.max(axis=1)>.02).sum())
            if support<.18*(c-b):continue
            for p,u,v in cluster:
                # A candidate continuing a just-ended lead note belongs
                # to its decaying tail unless a new attack is visible.
                if np.any(main[max(0,u-6):u,p-32]) and max(atk[u-2:u+4,p-32])<.54:
                    continue
                if d['evidence'][u:v,p-32].mean()<.55:continue
                notes.append(make(p,u,v,'S2'))
                emo[u:v,p-32]-=.95
    a=viterbi(lo,hi,range(59,74),emo,atk,1.55)
    notes.extend(make(p,b,c,'A') for p,b,c in a)
    return notes


def refine(seq,shift,attack,sal):
    # The fitted lag describes the average delay over a phrase. Let
    # each attack settle independently within a fraction of a syllable.
    bounds=[int(b+shift) for p,b,c in seq]+[int(seq[-1][2]+shift)]
    actual=bounds.copy()
    for i in range(1,len(seq)):
        t=bounds[i]
        p=seq[i][0]-32
        r=min(5,(bounds[i+1]-t)//4,(t-bounds[i-1])//4)
        if r<1 or t-r<5 or t+r+5>=len(attack):continue
        choices=np.arange(t-r,t+r+1)
        step=np.array([sal[u:u+5,p].mean()-sal[u-5:u,p].mean() for u in choices])
        score=attack[choices,p]+.35*step-.23*((choices-t)/r)**2
        actual[i]=int(choices[np.argmax(score)])
    return [(p,actual[i],actual[i+1]) for i,(p,b,c) in enumerate(seq)]


def transcribe(notes,combined=None):
    return infer(notes,combined)[0]


def infer(notes,combined=None):
    combined=notes if combined is None else combined
    d=load();amp=spectrum(ROOT/'choir.wav',d['shift'])
    sal,atk,_=features(d,amp)
    motif=template(combined)
    entries=detect(motif,sal,atk,d)
    if entries:
        import mono_z
        if mono_z._mono(ROOT):
            for seg in entries:
                mono_z.recover_start(seg,motif,sal,atk,d)
                import echo_ak
                echo_ak.recover_phase(seg,motif,sal,atk,d,FPS)
    additions=[];spans=[];source={}
    key=lambda n:(n['start'],n['part'],n['midi'])
    for seg in entries:
        seq,lag=seg['items'],seg['lag']
        lo,hi=seq[0][1],seq[-1][2]+lag
        spans.append((lo/FPS,hi/FPS))
        upper=[]
        for part,shift in [('S',0)]+([('S2',lag)] if lag else []):
            for p,b,c in refine(seq,shift,atk,sal):
                if c>len(sal) or sal[b:c,p-32].mean()<.41 or d['evidence'][b:c,p-32].mean()<.36:continue
                n=make(p,b,c,part);upper.append(n)
                source[key(n)]='delayed motif' if lag else 'motif'
        others=residual(seg,d,sal,atk,notes,combined,upper)
        for n in others:source[key(n)]='residual'
        additions+=upper+others
    result=[];excluded=[]
    for old in notes:
        n=dict(old)
        if n['part'] in ('S','S2','A'):
            for lo,hi in spans:
                if lo<n['end'] and hi>n['start']:
                    if n['start']<lo:n['end']=float(lo)
                    else:n['start']=float(hi)
            if n['end']-n['start']<.20:continue
            p=n['midi']-32
            b,c=round(n['start']*FPS),round(n['end']*FPS)
            if n['part']=='S' and d['evidence'][b:c,p].mean()<.52 and d['raw'][b:c,p].mean()<.35:
                excluded.append(n);continue
        result.append(n)
    # Outside the fit, keep each original upper voice monophonic. Give
    # precedence to the upstream event shared by both blind estimates.
    fixed=[n for n in result if n['part'] in ('B','T')]
    original=field(combined,{'A'},sal.shape),field(combined,{'S'},sal.shape)
    for part in ('S','S2','A'):
        chosen=[]
        def strength(n):
            b,c=round(n['start']*FPS),round(n['end']*FPS)
            p=n['midi']-32
            return float(original[int(part!='A')][b:c,p].mean()*.6+sal[b:c,p].mean())
        for n in sorted((n for n in result if n['part']==part),key=strength,reverse=True):
            for prior in chosen:
                if n['end']<=prior['start'] or n['start']>=prior['end']:continue
                if prior['start']-n['start']<n['end']-prior['end']:n['start']=prior['end']
                else:n['end']=prior['start']
            if n['end']-n['start']>=.2:chosen.append(n)
        fixed.extend(chosen)
    result=fixed
    # Do not keep tiny fragments of the old line at a replacement seam.
    result=[n for n in result if n['part'] in {'B','T'} or n['end']-n['start']>.30 or
            not any(n['start']==b or n['end']==a for a,b in spans)]
    result.extend(additions)
    result.sort(key=key)
    for part in ('S','S2','A'):
        line=[n for n in result if n['part']==part]
        for n,m in zip(line,line[1:]):
            if n not in result:continue
            if (n['midi']==m['midi'] and 0<=m['start']-n['end']<.05 and
                    source.get(key(n))!=source.get(key(m))):
                n['end']=m['end']
                result.remove(m)
    traces=[]
    # Exact same-pitch overlaps do not reveal how many singers are present.
    assigned={p:field(result,{p},sal.shape) for p in ('S','S2','A')}
    for n in result:
        if n['part'] not in {'S','S2','A'}:continue
        b,c=round(n['start']*FPS),round(n['end']*FPS)
        p=n['midi']-32
        e=float(d['evidence'][b:c,p].mean())
        fresh=float(max(atk[max(0,b-4):b+5,p],default=0))
        raw=float(d['raw'][b:c,p].mean())
        confidence=.49*e+.25*raw+.16*min(1.,fresh)+.10*float(sal[b:c,p].mean())
        shared=float(np.mean(np.maximum.reduce([a[b:c,p] for part,a in assigned.items() if part!=n['part']])))
        traces.append(dict(n,confidence=round(confidence,3),origin=source.get(key(n),'retained'),
                           shared_pitch_fraction=round(shared,3),
                           onset=round(fresh,3),evidence=round(e,3),raw=round(raw,3)))
    trace={'confidence_definition':'Uncalibrated acoustic support for this pitch and onset. Part labels are hypotheses.',
           'template':motif,'repetitions':[{'start':float(s['items'][0][1]/FPS),
           'delay_seconds':s['lag']/FPS,'match_score':s['score'],'delay_curve':s['lag_scores'],
           'phrase_checks':s['checks'],'matched_notes':len(s['items'])} for s in entries],
           'score_definition':'Match and delay scores are optimization values. Each delay curve maps candidate lag in seconds to joint fit.',
           'overlap_definition':'Shared pitch fraction measures the time when another upper part has the same pitch.',
           'excluded_low_support':excluded,'notes':traces}
    return result,trace

if __name__=='__main__':
    notes=json.loads((ROOT/'voice_g.json').read_text(encoding='utf-8-sig'))
    combined=json.loads((ROOT/'combined_v4input.json').read_text(encoding='utf-8-sig'))
    result,trace=infer(notes,combined)
    for part in ('S','S2','A'):
        line=[n for n in result if n['part']==part]
        assert all(x['end']<=y['start'] for x,y in zip(line,line[1:])),part
    for part in ('T','B'):
        original=sorted((n['midi'],n['start'],n['end']) for n in notes if n['part']==part)
        retained=sorted((n['midi'],n['start'],n['end']) for n in result if n['part']==part)
        assert original==retained,part
    assert all(n['end']>n['start'] for n in result)
    (ROOT/'upper_i.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (ROOT/'upper_i_trace.json').write_text(json.dumps(trace,indent=2),encoding='utf-8')
    print(len(result),'events',len(trace['template']),'template notes')
    for s in trace['repetitions']:print(s['start'],s['delay_seconds'],s['match_score'])
