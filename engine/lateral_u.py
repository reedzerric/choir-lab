"""Follow voice overlap with narrow-band harmonic and spatial measurements.

Run python lateral_u.py beside choir.wav and contour_sound_s.json, with
upper_i_trace.json, imitator_l_trace.json, pulse.npy, articulation.npz,
clarity.npz and evidence.npz beside it or under v4/temp. Requires NumPy
and SciPy. To compare identities call infer(keep_high_s=True). Set width
in seconds or pass a shifted pulse grid to check acoustic sensitivity.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft
from scipy.signal import resample_poly
import json

ROOT = Path(__file__).resolve().parent
FPS = 25
MINP = 32

def located(filename):
    for base in (ROOT, ROOT / 'v4' / 'temp'):
        file = base / filename
        if file.exists():
            return file
    raise FileNotFoundError(filename)

def read(name):
    return json.loads(located(name+'.json').read_text(encoding='utf-8-sig'))

def samples(t):
    return int(round(t * FPS))

def measure(path, shift, lo, hi, width=.24, rate=10000):
    """Measure local energy above spectral shoulders and the stereo covariance.

    Use an independently tuned filter on each harmonic. A centered partial
    should be stronger than energy halfway to either adjacent semitone.
    """
    sr, wave = wavfile.read(path, mmap=True)
    first = max(0,samples(lo)-FPS)
    last = min(len(shift),samples(hi)+FPS)
    wave = wave[round(sr*first/FPS):round(sr*last/FPS)]
    if wave.ndim == 1:
        wave = np.repeat(wave[:,None],2,axis=1)
    y = resample_poly(wave.astype(np.float32),rate,sr,axis=0)
    y /= max(1., np.max(np.abs(y)))
    hw = round(width*rate*.5)
    step = round(rate/FPS)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(y,((hw,hw+step),(0,0))),hw*2,axis=0)[::step]
    win = np.hanning(hw*2).astype(np.float32)
    pitch = np.arange(MINP,85)
    harmonics=np.arange(1,5)
    nfft = 8192
    template = (nfft/rate) * 440 * 2**((pitch[:,None]-69)/12) * harmonics
    # Integrate a sparse log-frequency bank. Weight the center smoothly
    # enough to follow small pitching differences and within-choir vibrato.
    radius = np.linspace(-1.12,1.12,29)
    inner = np.exp(-.5*(radius/.31)**2)
    flank = np.exp(-.5*((np.abs(radius)-.86)/.17)**2)
    inner = (inner/inner.sum()).astype('f')
    flank = (flank/flank.sum()).astype('f')
    shape = len(shift),len(pitch),len(harmonics)
    amp=np.zeros(shape,'f')
    pan=np.zeros(shape,'f')
    coh=np.zeros(shape,'f')
    sharp=np.zeros(shape,'f')
    for i in range(first,last,64):
        t = np.arange(i,min(last,i+64))
        f = rfft(frames[t-first]*win,n=nfft,axis=-1,workers=2)
        j = np.rint(template[None,:,:,None]*2**((shift[t,None,None,None]+radius)/12)).astype(int).clip(1,nfft//2)
        u=t[:,None,None,None]-first-(i-first)
        left,right=f[u,0,j],f[u,1,j]
        pl,pr=abs(left)**2,abs(right)**2
        p=pl+pr
        core=np.sum(p*inner,axis=-1)
        skirts=np.sum(p*flank,axis=-1)
        pan[t]=np.sum((pr-pl)*inner,axis=-1)/(core+1e-6)
        coh[t]=2*np.sum((left*right.conj()).real*inner,axis=-1)/(core+1e-6)
        sharp[t]=core/(core+skirts+1e-6)
        amp[t]=np.sqrt(np.maximum(core*.06,core-.68*skirts))
    return dict(amp=amp,pan=pan,coh=coh,sharp=sharp)

def features(width=.24):
    z = {}
    with np.load(located("evidence.npz")) as d:
        for k in ("raw","shift"):
            z[k] = d[k]
    with np.load(located("clarity.npz")) as d:
        for k in ("score","attack"):
            z[k] = d[k]
    # Include the whole recording when testing displaced alignments.
    z.update(measure(located("choir.wav"),z['shift'],0.,len(z['shift'])/FPS,width))
    return z


def nearest(grid, t):
    return int(np.argmin(abs(grid-t)))


def summarize(z, grid):
    """Vowel nuclei on the fitted pulse grid. Only the opening edge is trimmed."""
    rows = {}
    for k in ('amp','pan','coh','sharp','score','raw'):
        x=z[k]
        rows[k] = np.array([x[samples(a+.20*(b-a)):max(samples(a+.20*(b-a))+1,samples(b))].mean(0)
                            for a,b in zip(grid,grid[1:])])
    ref=np.quantile(rows['amp'][:,:,0].max(axis=1),.70)
    rows['unit']=max(float(ref),1e-6)
    rows['voice']=(.42*rows['score']+.22*rows['raw']+
                   .20*np.clip((rows['sharp'][:,:,0]-.28)/.58,0,1)+
                   .16*np.clip(rows['amp'][:,:,0]/(.28*rows['unit']),0,1))
    return rows


def feature_cost(q, refs, target, pitch):
    """Match harmonics to the same sung syllable, allowing leakage from neighbors.

    Compare at the *same pitch*. A stereo difference for two unrelated
    frequencies can reflect the recording room instead of a singer's position.
    """
    p=pitch-MINP
    a=np.linspace(0,len(refs),len(target),endpoint=False)+.5*len(refs)/len(target)
    a=np.minimum(len(refs)-1,a.astype(int))
    v=refs[a]
    u=np.array(target)
    floor=.024*q['unit']
    left=q['amp'][v,p,:3]
    right=q['amp'][u,p,:3]
    ratio=np.log((right+floor)/(left+floor))
    cost=np.maximum(-ratio,ratio*.58) @ np.array([.51,.31,.18])
    stereo=np.abs(q['pan'][v,p,:2]-q['pan'][u,p,:2]) @ np.array([.73,.27])
    spatial=np.abs(q['coh'][v,p,0]-q['coh'][u,p,0])
    broadness=np.maximum(0,q['sharp'][v,p,0]-q['sharp'][u,p,0])
    return cost+.18*stereo+.07*spatial+.52*broadness


def fit_tail(tr,record,order,grid,q):
    """Complete a partly detected recurrence by fitting its remaining vowels.

    The pulse count between syllables varies in the performance. Penalize
    stretches rather than fixing an onset or copying the original durations.
    """
    motif=tr['template']
    k=record['matched_notes']
    timing=order['lead_onset_beats']
    if not 0<k<len(motif) or len(timing)!=len(motif):
        return None
    origin=nearest(grid,record['start'])
    expected=[origin+round(float(beat)) for beat in timing[k:]]
    source=[nearest(grid,n['start']) for n in motif[k:]]
    source.append(nearest(grid,motif[-1]['end']))
    lens=np.diff(source)
    if min(lens)<1 or expected[0]<3:
        return None
    expected.append(expected[-1]+int(lens[-1]))
    if expected[-1]+2>=len(grid):
        return None
    work={b:(0.,[b]) for b in range(expected[0]-2,expected[0]+3)}
    refs=[np.arange(a,b) for a,b in zip(source,source[1:])]
    for ix,(m,r) in enumerate(zip(motif[k:],refs)):
        nxt={}
        for b,(cost,path) in work.items():
            for c in range(max(b+1,expected[ix+1]-2),expected[ix+1]+3):
                if c-b<.53*len(r) or c-b>1.65*len(r)+.3: continue
                ec=feature_cost(q,r,np.arange(b,c),m['midi'])
                val=cost+float(ec.mean())+.38*((c-b-len(r))/len(r)**.5)**2
                val+=.062*(b-expected[ix])**2
                if c not in nxt or val<nxt[c][0]:
                    nxt[c]=(val,path+[c])
        work=nxt
        if not work:
            return None
    _,path=min(work.values())
    # A fixed-shape scan provides an empirical negative control. The same
    # pitches should fit much worse away from the proposed alignment.
    def evaluate(offset):
        vals=[]
        for j,(m,r) in enumerate(zip(motif[k:],refs)):
            ix=np.arange(path[j],path[j+1])+offset
            vals.append(float(feature_cost(q,r,ix,m['midi']).mean()))
        return np.array(vals)
    alt=[evaluate(s).mean() for s in range(-path[0],len(grid)-path[-1])
         if abs(s)>=3 and not abs(path[0]+s-source[0])<=2
         and np.max(q['amp'][path[0]+s:path[-1]+s])>0]
    fits=evaluate(0)
    if not alt:
        return None
    rank=float(np.mean(np.asarray(alt)<fits.mean()))
    log=dict(template_start=motif[k]['start'],fitted_pulse_boundaries_seconds=[float(grid[i]) for i in path],
             cost_by_pitch=[dict(midi=m['midi'],cost=round(float(val),3))
                            for m,val in zip(motif[k:],fits)],
             fitted_cost=round(float(fits.mean()),3),other_window_median=round(float(np.median(alt)),3),
             fraction_of_other_windows_with_lower_cost=round(rank,4),other_windows=len(alt))
    accepted=(rank<.08 and fits.mean()<.84 and np.median(alt)>fits.mean()+.18)
    log['accepted']=bool(accepted)
    return motif[k:],source,path,log

def event(part,pitch,a,b):
    return dict(part=part,midi=int(pitch),start=round(float(a),3),end=round(float(b),3))


def hiss_near(art, t, beat):
    h=art['hiss'].mean(axis=1)
    i=max(0,round((t-.62*beat)*100))
    j=min(len(h),round((t+.14*beat)*100))
    if j<=i: return dict(time=round(float(t),2),db=0.,pan=0.)
    k=i+int(np.argmax(h[i:j]))
    pan=np.median(art['pan'][max(0,k-3):k+4])
    return dict(time=round(k/100,2),db=round(float(h[k]),2),pan=round(float(pan),2))


def positions(notes,m):
    """Find articulations restored by the upstream syllable pass."""
    times=[m['start']]
    for n in notes:
        if (n['part']=='S' and n['midi']==m['midi'] and
                m['start']+.2<n['start']<m['end']-.2):
            times.append(n['start'])
    return sorted(set(times))


def delayed_lines(tr,entries):
    """Find matched parallel renditions for independent stereo controls."""
    voices=[]
    for h in tr['repetitions']:
        if not h['delay_seconds']:continue
        end=min([j['start'] for j in tr['repetitions'] if j['start']>h['start']]+[float('inf')])
        lines={}
        for part in ('S','S2'):
            line=[a for a in tr['notes'] if a['origin']=='delayed motif' and
                  a['part']==part and h['start']-.15<=a['start']<end]
            if [n['midi'] for n in line]==[n['midi'] for n in tr['template']]:
                lines[part]=line
        e=min(entries,key=lambda x:abs(x['phrase_start']-h['start']))
        if e.get('detected') and len(e.get('line',[]))==len(tr['template']):
            lines['A']=e['line']
        if len(lines)>=2:
            voices.append(lines)
    return voices


def pan_test(notes,tail,grid,art,voices):
    """Test part identity at strong, repeated sibilants.

    Compare timing-normalized *homologous* syllables. The overall stereo
    balance of an unrelated high note is not reliable evidence of identity.
    """
    motif,src,path,log=tail
    hits=[]
    for j,m in enumerate(motif):
        i=src[j]
        a,b=path[j:j+2]
        for t in positions(notes,m)[1:]:
            r=(nearest(grid,t)-i)/(src[j+1]-i)
            src_hit=hiss_near(art,t,grid[i+1]-grid[i])
            if src_hit['db']<16:continue
            target=grid[a]+r*(grid[b]-grid[a])
            target_hit=hiss_near(art,target,grid[a+1]-grid[a])
            if target_hit['db']<12:continue
            for bundle in voices:
                ref={}
                for part,line in bundle.items():
                    v=line[len(line)-len(motif)+j]
                    k=nearest(grid,v['start'])
                    tprime=v['start']+r*(v['end']-v['start'])
                    ref[part]=hiss_near(art,tprime,grid[k+1]-grid[k])
                if len({p['time'] for p in ref.values()})<2:
                    continue
                hits.append(dict(source=src_hit,target=target_hit,delayed=ref))
    dist={}
    for part in ('S','S2','A'):
        pairs=[(h['target'],h['delayed'][part]) for h in hits if part in h['delayed']]
        if pairs:
            dist[part]=round(float(np.mean([abs(a['pan']-b['pan']) for a,b in pairs])),2)
    return dict(markers=hits,mean_absolute_pan_difference_db=dist,
                interpretation='Left-minus-right dB at consonants. Independent repeated syllables can suggest part identity but cannot count singers in exact unison.')


def bridge_held(notes,a,b,grid,q,report):
    """Keep a supported inner pitch to its acoustic release.

    A new alto assignment at an outer-voice boundary may actually enter
    later. Require a surviving predecessor and an independently supported
    later attack. Do not count an octave alone as a pitch change.
    """
    inner=sorted([n for n in notes if n['part']=='A' and a<=n['start']<b],key=lambda n:n['start'])
    for n in inner:
        onset=nearest(grid,n['start'])
        stop=nearest(grid,min(b,n['end']))
        if stop-onset<3: continue
        old=[u for u in inner if abs(u['end']-n['start'])<.07 and u['midi']!=n['midi']]
        if not old:continue
        for prev in old:
            p=prev['midi']-MINP
            r=n['midi']-MINP
            options=[]
            for at in range(onset+1,stop):
                before=slice(onset,at)
                later=slice(at,min(stop,at+2))
                hold=q['voice'][before,p]
                early=q['voice'][before,r]
                after=q['voice'][later,r]
                rise=(q['amp'][later,r,0].mean()+.01*q['unit'])/(q['amp'][before,r,0].mean()+.01*q['unit'])
                if (hold.min()<.66 or early.mean()>.48 or after.mean()<.61 or
                        rise<2.05 or q['voice'][at,r]<.58): continue
                gain=np.sum(hold-early)+.55*after.mean()+.16*np.log(rise)
                options.append((float(gain),at,float(hold.mean()),float(early.mean()),float(after.mean()),float(rise)))
            if not options: continue
            gain,at,hold,early,after,rise=max(options)
            cut=round(float(grid[at]),3)
            if n['end']-cut<.22: continue
            shared=any(x['part']=='S' and x['midi']==prev['midi'] and x['start']<cut and x['end']>n['start'] for x in notes)
            report.append(dict(start=n['start'],new_boundary=cut,from_pitch=prev['midi'],to_pitch=n['midi'],
                               shared_with_lead=shared,continuing_support=round(hold,3),
                               new_pitch_before=round(early,3),new_pitch_after=round(after,3),
                               fundamental_amplitude_factor=round(rise,2)))
            prev['end']=n['start']=cut
            break


def inner_motion(notes,a,b,grid,q,report):
    """Look for a voice arriving at a sustained pitch and then separating.

    Require several simultaneous changes. The old vowel must brighten at
    the entrance. Its neighbor must then take over, yield, and recur on
    the next identified inner note. A substantial fundamental and at least
    one upper partial must move together. Preserve the held outer note.
    """
    for n in list(notes):
        if n['part']!='S' or not a<=n['start']<b: continue
        u,v=nearest(grid,n['start']),nearest(grid,n['end'])
        if v-u<4 or v+1>=len(grid):continue
        nxt=[x for x in notes if x['part']=='A' and abs(x['start']-n['end'])<.1
             and 0<n['midi']-x['midi']<=3]
        if not nxt:continue
        p=n['midi']-MINP
        for x in nxt:
            r=x['midi']-MINP
            i=v-3
            ix=np.arange(i,v+1)
            path=[p,r,p,r]
            other=[r,p,r,p]
            support=q['voice'][ix,path]
            selected=q['amp'][ix,path,:3]
            h=selected[:,0]
            alternate=q['amp'][ix,other,0]
            bright=np.linalg.norm(selected[:,1:],axis=1)
            past=np.linalg.norm(q['amp'][i-1,p,1:3])
            if (support.min()<.64 or min(h)/q['unit']<.25
                    or bright[0]<max(2.15*past,.27*q['unit'])
                    or min(bright)<.16*q['unit']
                    or min(h/(alternate+.01*q['unit']))<.88):
                continue
            # Retain lower notes. When a held inner pitch alternates with
            # another already measured tenor/alto line, shorten only the
            # unsupported middle of the sustained lower pitch.
            lower=[y for y in notes if y['part']=='A' and y['start']<=grid[i]+.08 and
                   y['end']>=grid[i+2]+.16 and y['midi']<x['midi']]
            companion=[]
            for y in lower:
                py=y['midi']-MINP
                strength=q['amp'][ix[:3],py,0]
                if strength[1]>min(strength[0],strength[2])*.45: continue
                if min(q['voice'][ix[[0,2]],py])<.66:continue
                candidates=[z for z in notes if z['part'] in ('T','A') and
                        0<y['midi']-z['midi']<=4 and z['start']<grid[i+1]+.12 and
                        z['end']>grid[i+2]-.12 and q['voice'][i+1,z['midi']-MINP]>.72]
                if not candidates: continue
                w=max(candidates,key=lambda z:q['voice'][i+1,z['midi']-MINP])
                remaining=dict(y,start=float(grid[i+2]))
                y['end']=float(grid[i+1])
                notes.append(remaining)
                companion.append([y['midi'],w['midi'],y['midi']])
            if not companion: continue
            part='S2' if not any(y['part']=='S2' and y['start']<n['end'] and y['end']>grid[i] for y in notes) else 'A'
            additions=[event(part,pp+MINP,grid[t],grid[t+1] if t+1<v else n['end'])
                       for pp,t in zip(path[:-1],ix[:-1])]
            notes.extend(additions)
            report.append(dict(events=additions,neighboring_line=companion,
                               partial_amplitude_factor=round(float(bright[0]/max(.01*q['unit'],past)),2),
                               selected_support=np.round(support,3).tolist(),
                               competing_fundamentals=np.round(np.stack([h,alternate],axis=1).astype(float),2).tolist()))
            break

def project_tail(notes,tail,grid,part):
    motif,src,path,_=tail
    out=[]
    for j,m in enumerate(motif):
        a,b=path[j:j+2]
        indices={a}
        for t in positions(notes,m)[1:]:
            fraction=(nearest(grid,t)-src[j])/(src[j+1]-src[j])
            k=a+round((b-a)*fraction)
            if a<k<b:indices.add(k)
        starts=sorted(indices)+[b]
        out.extend(event(part,m['midi'],grid[i],grid[k]) for i,k in zip(starts,starts[1:]))
    return out


def refine_high(high,melody,z,art,beat,log):
    """Locate an independent upper attack and remove copied boundaries.

    An articulation in the newly followed line does not justify reattacking
    an unchanged neighbor unless a second onset is present in that register.
    """
    out=[]
    for v in high:
        if not out or abs(out[-1]['end']-v['start'])>.06:
            out.append(v)
            continue
        last=out[-1]
        t=v['start']
        p=v['midi']-MINP
        j=samples(t)
        w=max(2,samples(.27*beat))
        f=z['amp'][:,p,:2]
        env=np.linalg.norm(f,axis=-1)
        rise=float(env[j+1:j+w+1].mean()/max(1e-6,env[j-w:j].mean()))
        attack=float(z['attack'][j-w:j+w+1,p].max())
        if v['midi']==last['midi']:
            concurrent=min(abs(x['start']-t) for x in melody)<.60*beat
            hiss=hiss_near(art,t,.55*beat)
            if concurrent and rise<1.56 and attack<.39 and hiss['db']<12:
                log.append(dict(action='sustain',at=t,midi=v['midi'],
                                amplitude_factor=round(rise,2),attack=round(attack,3),
                                hiss=hiss))
                last['end']=v['end']
                continue
        elif attack<.29 and t-last['start']>1.28*beat:
            # Search a single local pulse behind the old hand-off.
            lo=max(samples(last['start']+.5*beat),j-samples(1.06*beat))
            stop=j-samples(.28*beat)
            candidates=[]
            for k in range(lo,stop):
                before=slice(k-w,k)
                after=slice(k+1,k+w+1)
                gain=env[after].mean()/max(.03*env[j-w:j+w].mean(),env[before].mean(),1.e-6)
                outgoing=z['amp'][:,last['midi']-MINP,0]
                dec=outgoing[after].mean()/max(1.e-6,outgoing[before].mean())
                fresh=z['attack'][k,p]
                if (fresh>.48 and gain>1.85 and dec<.92 and
                        env[after].mean()>.44*env[j-w:j+w].mean()):
                    candidates.append((float(np.log(gain)+fresh-.28*dec),k,float(gain),float(dec)))
            if candidates:
                _,k,inc,dec=max(candidates)
                tnew=round(k/FPS,3)
                last['end']=v['start']=tnew
                log.append(dict(action='earlier independent attack',at=t,replaced_by=tnew,
                                midi=v['midi'],amplitude_factor=round(inc,2),
                                preceding_pitch_factor=round(dec,2)))
        out.append(v)
    # Test for a final arrival on the already sustained pitch. The exact
    # count of voices sharing that pitch cannot be determined acoustically.
    if not out:return out
    v=out[-1]
    m=melody[-1]
    t=v['end']
    if not (m['start']+.6*beat<t<m['end']-.7*beat and
            0<v['midi']-m['midi']<=3):
        return out
    j=samples(t)
    w=max(2,samples(.30*beat))
    h=hiss_near(art,t,beat)
    p=m['midi']-MINP
    f=z['amp'][:,p,0]
    rise=float(f[j:j+w].mean()/max(f[j-w:j].mean(),1.e-6))
    sharp=float(z['sharp'][j:j+w,p,0].mean())
    if rise>1.26 and sharp>.68 and h['db']>12:
        out.append(event(v['part'],m['midi'],t,m['end']))
        log.append(dict(action='possible shared arrival',at=t,midi=m['midi'],
                        amplitude_factor=round(rise,2),center_fraction=round(sharp,3),
                        hiss=h))
    return out


def finish_tail(notes,tail,grid,q,z,art,pan,keep_high_s):
    """Replace only a fragment already supported by a second upper line."""
    desc=tail[-1]
    trial=project_tail(notes,tail,grid,'S2')
    a,b=trial[0]['start'],trial[-1]['end']
    beat=float(np.median(np.diff(grid[tail[2][0]:tail[2][-1]+1])))
    seed=[v for v in notes if v['part']=='S2' and a<=v['start']<b]
    overlap=lambda v,y:max(0,min(v['end'],y['end'])-max(v['start'],y['start']))
    coverage=sum(overlap(v,y) for v in seed for y in trial if v['midi']==y['midi'])
    desc['same_pitch_support_from_existing_second_line']=round(coverage/(b-a),3)
    if coverage<.36*(b-a) or any(not any(y['midi']==v['midi'] and overlap(y,v)>.08 for y in trial) for v in seed):
        desc['decision']='retain input due to conflicting or insufficient second-line coverage'
        return
    if any(v['part']=='S2' and v['start']<a<v['end'] for v in notes):
        desc['decision']='retain input due to an existing crossing'
        return
    # Preserve a supported release measured more precisely by the upstream
    # frame pass. This also avoids extending a tail into the next phrase.
    end=seed[-1]['end']
    if (seed[-1]['midi']==trial[-1]['midi'] and abs(end-b)<1.25*beat and
            end-trial[-1]['start']>.4*beat):
        j=samples(end)
        f=z['amp'][:,trial[-1]['midi']-MINP,0]
        w=samples(.65*beat)
        if f[j-w:j].mean()>1.6*f[j+2:j+2+w].mean():
            b=trial[-1]['end']=end
    old=[v for v in notes if v['part']=='S' and v['end']>a and v['start']<b]
    if not old or any(v['end']>b for v in old):
        desc['decision']='retain input due to an incomplete upper branch'
        return
    # Use a measurable separation in the delayed rendition, when available.
    scores=pan['mean_absolute_pan_difference_db']
    identity=(len(pan['markers'])>=2 and 'S' in scores and
              all(scores[p]>scores['S']+1.0 for p in scores if p!='S'))
    carry=identity and not keep_high_s
    lead='S' if carry else 'S2'
    above='S2' if carry else 'S'
    for n in trial:n['part']=lead
    high=[dict(n,part=above) for n in old]
    prefix=[]
    if carry and high[0]['start']<a:
        if a-high[0]['start']<.2 or high[0]['end']-a<.2:
            desc['decision']='retain input to avoid a very short split'
            return
        prefix=[dict(old[0],end=a)]
        high[0]['start']=a
    changes=[]
    high=refine_high(high,trial,z,art,beat,changes)
    for n in old+seed:
        notes.remove(n)
    notes.extend(prefix+high+trial)
    desc.update(decision='continue the recurring tune',melody_part=lead,
                neighboring_part=above,continuation=trial,neighbor=high,changes=changes)


def infer(notes=None,keep_high_s=False,width=.24,z=None,grid=None):
    """Return a copy of the event list and an acoustic audit trace.

    Set keep_high_s=True to test the alternate part assignment at a fork.
    This changes part identity and leaves the two pitch paths unchanged.
    """
    if notes is None:notes=read('contour_sound_s')
    result=[dict(n) for n in notes]
    tr=read('upper_i_trace')
    entries=read('imitator_l_trace')['entries']
    if grid is None:grid=np.load(located('pulse.npy'))
    if z is None:z=features(width)
    q=summarize(z,grid)
    with np.load(located('articulation.npz')) as pack:
        art={k:pack[k] for k in ('hiss','pan')}
    voices=delayed_lines(tr,entries)
    log=dict(method='Pitch-specific harmonic envelopes, matched vowel timing and stereo consonants. No part identities are read from a score.',
             limitations='A shared fundamental does not reveal the number of singers. Stereo cues are comparisons across matching syllables, not proof of individual voice identity. Costs and support are uncalibrated.',
             alternate='infer(keep_high_s=True) preserves the higher branch as S across the fork.',
             window_seconds=width,phrases=[])
    for rec in tr['repetitions']:
        if rec['delay_seconds'] or not entries:continue
        entry=min(entries,key=lambda x:abs(x['phrase_start']-rec['start']))
        if entry.get('detected') or abs(entry['phrase_start']-rec['start'])>.5*entry['pulse_seconds']:
            continue
        tail=fit_tail(tr,rec,entry,grid,q)
        if tail is None:continue
        phrase=dict(start=rec['start'],tail=tail[-1],inner_boundaries=[],independent_turns=[])
        log['phrases'].append(phrase)
        if not tail[-1]['accepted']:continue
        a=rec['start']
        b=float(grid[tail[2][0]])
        pan=pan_test(notes,tail,grid,art,voices)
        phrase['stereo']=pan
        bridge_held(result,a,b,grid,q,phrase['inner_boundaries'])
        inner_motion(result,a,b,grid,q,phrase['independent_turns'])
        finish_tail(result,tail,grid,q,z,art,pan,keep_high_s)
    result.sort(key=lambda n:(n['start'],n['part'],n['midi']))
    log.update(removed=[n for n in notes if n not in result],added=[n for n in result if n not in notes])
    assert all(n['end']>n['start'] for n in result)
    assert all(n['part'] in ('S','S2','A') for n in log['added']+log['removed'])
    return result,log


if __name__=='__main__':
    result,trace=infer()
    for name,data in (('lateral_u.json',result),('lateral_u_trace.json',trace)):
        (ROOT/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(len(result),'events',len(trace['removed']),'superseded',len(trace['added']),'new or revised')
