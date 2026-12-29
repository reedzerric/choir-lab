"""Blind middle-voice audit for a harmonized, non-imitative return.

Use infer(notes, folder) on a proposed transcription. The original notes and
the PCM are never written. Edit histories retain every removed and added row.
Part labels are hypotheses. The source is mixed and true unison is ambiguous.
"""
from pathlib import Path
import json
import numpy as np
from scipy.fft import rfft
from scipy.io import wavfile
from scipy.signal import resample_poly

STEP = .04
NOTES = np.arange(32, 85)
H = np.arange(1, 10)

def _order(n):
    return n['start'], n['part'], n['midi'], n['end']

def _load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def _round(x):
    return round(float(x), 4)

def _avg(x, w):
    return float(np.sum(x*w)/(np.sum(w)+1e-12))

def _intervals(folder):
    reps=sorted(_load(folder/'upper_i_trace.json')['repetitions'],key=lambda r:r['start'])
    for rep,nxt in zip(reps,reps[1:]):
        if abs(rep['delay_seconds']) < .05:
            yield float(rep['start']),float(nxt['start'])

def _peaks(filename,start,end,shift,width,hop=STEP,rate=12000):
    """Centered STFT of just this occurrence. Integrate around harmonic peaks.
    Channel statistics are normalized per frequency bin to temper room modes.
    """
    sr,wav=wavfile.read(filename,mmap=True)
    if wav.ndim!=2 or wav.shape[1]!=2:
        raise ValueError('Middle voice location requires stereo PCM')
    x=wav[round(start*sr):round(end*sr)].astype(np.float32)
    x=resample_poly(x,rate,sr,axis=0)
    x/=max(np.abs(x).max(),1.e-8)
    size=2*round(width*rate/2)
    window=np.hanning(size).astype(np.float32)
    frames=np.lib.stride_tricks.sliding_window_view(
        np.pad(x,((size//2,size//2),(0,0))),size,axis=0)[::round(rate*hop)]
    nfft=rate
    useful=(NOTES>=46)&(NOTES<=79)
    output=np.zeros((len(shift),len(NOTES),len(H),5),np.float32)
    output[...,0]=-110
    delta=np.linspace(-.55,.55,17,dtype=np.float32)
    grid=2**(delta/12)
    env=np.exp(-.5*(delta/.30)**2)
    for lo in range(0,len(shift),32):
        hi=min(len(shift),lo+32)
        z=rfft(frames[lo:hi]*window,nfft,axis=-1,workers=1)
        L,R=z[:,0],z[:,1]
        a,b=abs(L)**2,abs(R)**2
        p=a+b+1.e-12
        c=2*R*np.conj(L)/p
        pol=(b-a)/p
        base=440*2**((NOTES[None,useful,None]+shift[lo:hi,None,None]-69)/12)
        hz=base*H
        freq=hz[...,None]*grid
        k=np.rint(freq).astype('i').clip(1,p.shape[1]-2)
        t=np.arange(hi-lo)[:,None,None,None]
        amp=p[t,k]
        peak=np.argmax(amp*env,axis=3)
        key=peak[...,None]
        val=np.take_along_axis(amp,key,-1)[...,0]
        w=(amp/(val[...,None]+1e-12))**.85*env
        w/=np.sum(w,axis=-1,keepdims=True)+1.e-10
        values=[10*np.log10(val+1.e-12)]
        for a in (pol,c.real,c.imag):
            values.append(np.sum(w*a[t,k],axis=-1))
        values.append(delta[peak])
        out=np.stack(values,axis=-1)
        out[hz>.455*rate,:]=[-110,0,0,0,0]
        output[lo:hi,useful]=out
    return output

def _collisions(active):
    """Discount harmonics that another concurrent tone can also produce."""
    d=NOTES[:,None,None]-NOTES[None,:,None]+12*np.log2(H)
    order=np.maximum(1,np.rint(2**(d/12)))
    near=np.exp(-.5*((d-12*np.log2(order))/.38)**2)
    near*=np.minimum(1.,(5/order)**1.4)*(NOTES[:,None,None]!=NOTES[None,:,None])
    out=np.zeros((len(active),len(NOTES),len(H)),np.float32)
    for m in np.flatnonzero((NOTES>=46)&(NOTES<=79)):
        use=np.flatnonzero(near[m].max(1)>.05)
        out[:,m]=np.max(active[:,use,None]*near[m,use],axis=1)
    return out

class Hearing:
    def __init__(self,notes,folder,start,end,width):
        self.start,self.end=start,end
        self.notes=[n for n in notes if n['start']>=start and n['end']<=end]
        pulse=np.load(folder/'pulse.npy')
        self.beats=pulse[(pulse>start)&(pulse<end)]
        self.beat=float(np.median(np.diff(self.beats)))
        self.ts=np.arange(start,end-1.e-7,STEP)
        ix=np.rint(self.ts/STEP).astype(int)
        with np.load(folder/'clarity.npz') as f:
            self.score,self.attack,self.F,self.tune=[f[k][ix] for k in ('score','attack','F','tune')]
        with np.load(folder/'evidence.npz') as f:
            self.raw,self.shift=f['raw'][ix],f['shift'][ix]
        self.support=.63*self.score+.37*self.raw
        self.x=_peaks(folder/'choir.wav',start,end,self.shift,width)
        self.db,self.pan,self.real,self.imag,self.dev=np.moveaxis(self.x,-1,0)
        self.db-=np.percentile(self.db[:,:,0].max(1),.85*100)
        presence=np.clip((self.support-.44)/.36,0,1)
        for n in self.notes:
            i=self.period(n['start'],n['end'])
            m=n['midi']-32
            presence[i,m]=np.maximum(presence[i,m],.60+.4*presence[i,m])
        self.share=_collisions(presence)
        self.w0=np.exp(-.5*(self.dev/.33)**2)*np.clip((self.db+46)/27,0,1)
        self.w=self.w0*(1-.84*self.share)
        self.freq=440*2**((NOTES[:,None]-69)/12)*H

    def period(self,left,right,trim=0.):
        pad=min((right-left)/5.,trim)
        return (self.ts>=left+pad)&(self.ts<right-pad)

    def report(self,n):
        m=n['midi']-32
        index=self.period(n['start'],n['end'],.095)
        if not np.any(index):
            index[np.abs(self.ts-.5*(n['start']+n['end'])).argmin()]=True
        w,wp=self.w[index,m],self.w0[index,m]
        pan,co,im=self.pan[index,m],self.real[index,m],self.imag[index,m]
        d=self.db[index,m]
        freq=self.freq[m]
        features=[]
        # Compute averages over harmonics, and also over broad, fixed Hz
        # bands, so a room resonance at a single frequency cannot dominate.
        for mask in [H==1,H==2,(H>=2)&(H<=4),H>3,H>1,
                     (freq>430)&(freq<920),(freq>=920)&(freq<1550),
                     (freq>=1550)&(freq<3500)]:
            features.append(_avg(pan,w*mask))
        features.extend((_avg(pan,wp*(H>1)),_avg(pan,w),
                         _avg(co,w*(H>1)),_avg(im,w*(H>1))))
        salience=float(np.mean(self.support[index,m]))
        # The band-limited spectrum is a secondary diagnostic only. An
        # octave's upper harmonics can give misleading apparent vowel color.
        fund=float(np.median(d[:,0]))
        second=float(np.median(d[:,1]))
        return dict(note=n.copy(),support=_round(salience),fundamental_db=_round(fund),
                    second_db=_round(second),shared=_round(_avg(self.share[index,m],wp)),
                    stereo=[_round(x) for x in features],
                    detuning=_round(_avg(self.dev[index,m],w)),
                    reliability=_round(np.clip(w.sum(1).mean()/2,0,1)))

def _concurrent(a,b,minoverlap=.06):
    return a['start']+minoverlap<b['end'] and b['start']+minoverlap<a['end']

def _anchors(hear,part):
    anchors=[]
    for n in hear.notes:
        if n['part']!=part or n['end']-n['start']<.24: continue
        if any(o['part']!=part and o['midi']==n['midi'] and _concurrent(n,o)
               for o in hear.notes): continue
        r=hear.report(n)
        if r['support']<.56 or r['reliability']<.22:continue
        anchors.append(r)
    return anchors

def _model(left,right):
    # Learn the orientation of the microphones, including a swapped stereo
    # pair, from single-pitch upper and inner anchors in this occurrence.
    x=np.array([z['stereo'] for z in left+right])
    y=np.arange(len(x))>=len(left)
    center=np.array([np.mean(x[y==c],axis=0) for c in (0,1)])
    delta=center[1]-center[0]
    residual=x-center[y.astype(int)]
    scale=np.sqrt(np.mean(residual**2,axis=0)+.15**2)
    # Heavy shrinkage for short passages. The real and imaginary parts
    # of cross-coherence serve only to downweight apparent outliers.
    weights=np.array([.38,.68,.85,.72,1.,.45,.60,.56,.88,.58,.28,.28])
    axis=weights*delta/scale**2
    norm=axis@delta
    return axis/max(norm,.1),center.mean(0),norm

def _classify(row,model):
    axis,mid,_=model
    return float((np.asarray(row['stereo'])-mid)@axis)

def _test(left,right):
    # Hold out all notes on the tested pitch together. This limits leakage
    # from the same room resonance or overlapping octaves in adjacent frames.
    scores=[[],[]]
    for i,group in enumerate((left,right)):
        for row in group:
            m=row['note']['midi']
            train=[[j for j in g if j['note']['midi']!=m] for g in (left,right)]
            if min(map(len,train))<3:continue
            scores[i].append(_classify(row,_model(*train)))
    if min(map(len,scores))<1:return 0.
    return _round(np.mean(np.subtract.outer(scores[1],scores[0])>0))

def _matched_test(left,right):
    # Restrict the test to equal-pitch pairs. Otherwise just learning that
    # sopranos are often higher can look like good source discrimination.
    overlap={r['note']['midi'] for r in left}&{r['note']['midi'] for r in right}
    wins=total=0
    for m in sorted(overlap):
        train=[[r for r in g if r['note']['midi']!=m] for g in (left,right)]
        if min(map(len,train))<3:continue
        model=_model(*train)
        scores=[[_classify(r,model) for r in g if r['note']['midi']==m] for g in (left,right)]
        pairs=np.subtract.outer(scores[1],scores[0])
        wins+=int(np.count_nonzero(pairs>0))
        total+=pairs.size
    return dict(consistent=wins,pairs=total,pitches=sorted(overlap))

def _runs(notes,part,gap):
    out=[]
    for n in sorted((n for n in notes if n['part']==part),key=_order):
        if not out or n['start']-out[-1][-1]['end']>gap: out.append([])
        out[-1].append(n)
    return out

def _edit(rows,report,reason,remove,add,**data):
    proposal=rows.copy()
    for n in remove:proposal.remove(n)
    proposal.extend(add)
    if any(n['end']-n['start']<.17 for n in add):return False
    for n in add:
        for o in proposal:
            if o is not n and o['part']==n['part'] and o['midi']==n['midi'] and _concurrent(o,n,.0001):
                return False
        events=[(o['start'],1) for o in proposal if o['part']==n['part'] and _concurrent(o,n,0)]
        events.extend((o['end'],-1) for o in proposal if o['part']==n['part'] and _concurrent(o,n,0))
        if np.max(np.cumsum([i for _,i in sorted(events)]))>2:return False
    rows[:]=proposal
    report['edits'].append(dict(reason=reason,remove=remove,add=add,**data))
    return True

def _cross(rows,h,log):
    anchor=[_anchors(h,pt) for pt in ('S','A')]
    log['anchor_count']=list(map(len,anchor))
    if min(map(len,anchor))<4:return
    model=_model(*anchor)
    auc=_test(*anchor)
    log['leave_pitch_out_anchor_auc']=auc
    log['held_out_equal_pitch_pairs']=_matched_test(*anchor)
    log['anchor_means']=[np.mean([r['stereo'] for r in g],axis=0).round(3).tolist() for g in anchor]
    log['weights']=model[0].round(4).tolist()
    for run in _runs(h.notes,'S2',h.beat*.40):
        rr=[h.report(n) for n in run]
        weights=np.array([min(r['note']['end']-r['note']['start'],2*h.beat)*(.4+.6*r['reliability']) for r in rr])
        prediction=np.array([_classify(r,model) for r in rr])
        # A sustained crossing has to survive both omitting the strongest
        # note and removing the tuning region of any one anchor pitch.
        exc=[]
        for m in {r['note']['midi'] for g in anchor for r in g}:
            sub=[[r for r in g if r['note']['midi']!=m] for g in anchor]
            if min(map(len,sub))<3:continue
            mm=_model(*sub)
            exc.append(_avg(np.array([_classify(r,mm) for r in rr]),weights))
        score=_avg(prediction,weights)
        consistency=_avg(prediction>0,weights)
        low=min(exc) if exc else score
        loo=min((_avg(prediction,weights*(np.arange(len(rr))!=k)) for k in range(len(rr))),default=score)
        data=dict(notes=run,projection=[_round(v) for v in prediction],
                  mean=_round(score),positive_duration=_round(consistency),
                  worst_pitch_omission=_round(low),worst_note_omission=_round(loo))
        log['crossings'].append(data)
        if len(run)>=2 and auc>.74 and model[2]>.7 and score>.13 and consistency>.58 and min(low,loo)>.015:
            data['moved']=_edit(rows,log,'crossing matches the harmony channel',
                                run,[dict(n,part='A') for n in run])
    return model


def infer(notes,folder,mode='crossing',width=.27):
    """Return copied notes and reversible evidence, without modifying files.

    'crossing' only relabels evidence-backed S2 runs. 'sustain' additionally
    corrects releases, pitch interruptions, and simultaneous lead-only cuts.
    'divisi' additionally tests continuations of a split alto branch currently
    assigned to tenor. These latter edits are exploratory.
    """
    if mode not in ('crossing','sustain','divisi'):raise ValueError(mode)
    folder=Path(folder)
    rows=[n.copy() for n in notes]
    report=dict(mode=mode,window=width,regions=[],
                warning='Internal separability scores are based on candidate anchors, not verified section accuracy.',
                features=['fundamental pan','second pan','H2-H4 pan','H4+ pan','H2+ pan',
                          '430-920 Hz pan','920-1550 Hz pan','1550-3500 Hz pan',
                          'H2+ pan before collision discount','pan','real coherence','imaginary coherence'])
    for left,right in _intervals(folder):
        log=dict(start=left,end=right,edits=[],crossings=[])
        report['regions'].append(log)
        if not any(left<=n['start']<right for n in rows):continue
        h=Hearing(rows,folder,left,right,width)
        model=_cross(rows,h,log)
        if model is None:continue
        log['tenor_alto_anchor_auc']=_test(_anchors(h,'T'),_anchors(h,'A'))
        log['observations']=[]
        for n in h.notes:
            if n['part']=='B':continue
            r=h.report(n)
            r['spatial_projection']=_round(_classify(r,model))
            log['observations'].append(r)
        if mode in ('sustain','divisi'):
            _sustain(rows,h,model,log)
        if mode=='divisi':
            _divisi(rows,h,model,log)
    if any(reg['edits'] for reg in report['regions']):rows.sort(key=_order)
    assert sorted([n for n in rows if n['part'] in ('S','B')],key=_order)==sorted([n for n in notes if n['part'] in ('S','B')],key=_order)
    return rows,report

def undo(notes,report):
    """Apply recorded edits in reverse. The original row order is canonicalized."""
    rows=notes.copy()
    for reg in reversed(report['regions']):
        for op in reversed(reg['edits']):
            for row in op['add']:rows.remove(row)
            rows.extend(op['remove'])
    return sorted(rows,key=_order)


def _rise(h,t,m):
    i=m-32
    before=h.period(t-.28,t-.08)
    after=h.period(t+.06,t+.28)
    mid=h.period(t-.11,t+.10)
    d=h.db[:,i]
    rise=d[after].mean(0)-d[before].mean(0)
    dip=d[after].mean(0)-np.percentile(d[mid],25,axis=0)
    w=h.w[after,i].mean(0)*np.minimum(1.,3/H)
    return rise,dip,w,float(np.max(h.attack[mid,i]))

def _sustain(rows,h,model,log):
    def alt():
        return sorted([n for n in rows if n['part']=='A' and h.start<=n['start'] and n['end']<=h.end],key=_order)

    # Reject an onset heard only as the end of another voice. Several
    # harmonics must all be falling, with no direct evidence of an attack.
    for n in alt():
        t=n['start'];m=n['midi'];i=m-32
        if t<h.start+.3 or n['end']-t<.36:continue
        s_release=any(o['part']=='S' and o['midi']==m and abs(o['end']-t)<.16 for o in h.notes)
        prev=h.period(t-.29,t-.08)
        early=h.period(t+.05,t+.26)
        late=h.period(t+.27,min(n['end'],t+.56))
        if not np.any(late):continue
        level=np.array([h.db[ix,i,:3].mean(0) for ix in (prev,early,late)])
        decline=level[0]-level[2]
        if min(level[0]-level[1])<3.8: continue
        if h.attack[h.period(t-.10,t+.13),i].max()>.18:continue
        if n['end']-t<1.45*h.beat:
            if min(decline)<6: continue
            low=np.mean(h.support[late,i])<.34
            if not low and not s_release:continue
            if max(level[2]-level[1])>1.:continue
            _edit(rows,log,'decay without an independent attack',[n],[],
                  falls_db=[_round(k) for k in decline],follows_soprano=s_release)
        elif s_release:
            # A genuine section hand-off may begin after the release. Keep
            # its new entrance if it has an attack and an independent image.
            ix=h.period(t+.18,t+1.25*h.beat)
            mark=h.ts[ix][h.attack[ix,i].argmax()]
            after=h.period(mark+.14,min(mark+.55,n['end']))
            if not np.any(after):continue
            e=float(np.max(h.attack[ix,i]))
            if e<.41 or np.mean(h.db[after,i,0])-level[1,0]<7:continue
            near=[o['start'] for o in h.notes if o['part']=='S' and abs(o['start']-mark)<.13]
            mark=near[0] if near else round(float(mark),2)
            if _classify(h.report(dict(n,start=mark)),model)>.2:
                _edit(rows,log,'upper voice releases before the harmony enters',[n],[dict(n,start=mark)],
                      initial_falls_db=[_round(k) for k in level[0]-level[1]],new_attack=_round(e))

    # A paired change can sound before the matching melody syllable. Test
    # neighboring semitones only when the old pitch collapses at an ensemble
    # change, and reject a harmonic of a lower tone when their tuning agrees.
    for n in alt():
        i=n['midi']-32
        for tick in h.beats:
            if not (n['start']+.40<tick<n['end']-.37 and n['end']-tick<1.45*h.beat):continue
            if sum(o['part'] in ('B','T') and abs(o['start']-tick)<.12 for o in h.notes)<2:continue
            after=h.period(tick+.06,n['end']-.04)
            before=h.period(tick-.38,tick-.08)
            if h.support[after,i].mean()>.22 or h.support[before,i].mean()<.52:continue
            trials=[]
            for j in (i-2,i-1,i+1,i+2):
                if j<0 or j>=len(NOTES):continue
                m=j+32
                probe=dict(n,midi=m,start=round(float(tick),2))
                if any(_concurrent(o,probe) and o['midi']==m for o in rows):continue
                r=h.report(probe)
                if r['support']<.48 or _classify(r,model)<.17:continue
                harm=[k for k in (j-12,j-19,j-24) if k>=0 and h.support[after,k].mean()>.50]
                residual=min((float(np.median(abs(h.tune[after,j]-h.tune[after,k]))) for k in harm),default=1.)
                if residual<.115:continue
                strength=float(h.attack[h.period(tick-.19,tick+.17),j].max())
                if strength>.53:trials.append((r['support'],probe,residual))
            if trials:
                val,new,diff=max(trials,key=lambda x:x[0])
                _edit(rows,log,'inner pitch changes with lower voices',[n],[dict(n,end=new['start']),new],
                      previous_support=_round(h.support[after,i].mean()),new_support=val,
                      harmonic_separation_semitones=_round(diff))
                break

    # Only remove a cut if the lead is the lone source of the apparent
    # rearticulation. A second alto or a lower ensemble attack vetoes a merge.
    for n in alt():
        t=n['start'];m=n['midi']
        if t<h.start+.3 or t>h.end-.3 or n not in rows:continue
        prev=next((o for o in alt() if o['midi']==m and abs(o['end']-t)<.035),None)
        if not prev:continue
        lead=[o for o in rows if o['part']=='S' and abs(o['start']-t)<.125]
        if not lead:continue
        if any(o!=n and o['part'] in ('T','A','B') and abs(o['start']-t)<.12 for o in rows):continue
        rise,dip,w,attack=_rise(h,t,m)
        octave=any(o['midi']==m+12 for o in lead)
        if octave:w=w*(H%2==1)
        # A clear loss of energy during a brief consonant can reveal an
        # onset even when no sustained pitch change occurs.
        if attack>(.34 if octave else .12) or _avg(rise,w)>3.0 or _avg(dip,w)>2.7:continue
        if np.max(h.support[h.period(t-.18,t-.03),m-32])<.42:continue
        _edit(rows,log,'continuous harmony through a lead attack',[prev,n],
              [dict(prev,end=n['end'])],rise_db=_round(_avg(rise,w)),trough_db=_round(_avg(dip,w)),
              harmonic_mask='odd' if octave else 'all',pitch_attack=_round(attack))

    # Locate a real interruption inside an assigned long note. Demand both
    # a trough and reattack in the fundamental and the second harmonic.
    for n in alt():
        i=n['midi']-32
        if n['end']-n['start']<2.4*h.beat:continue
        for v in h.beats:
            if not n['start']+1.25*h.beat<v<n['end']-.35:continue
            pre=h.period(v-.38,v-.07)
            if h.support[pre,i].mean()>.29:continue
            rise,dip,w,att=_rise(h,v,n['midi'])
            if min(rise[:2])<9 or att<.58:continue
            if h.support[h.period(v+.08,min(v+.52,n['end'])),i].mean()<.53:continue
            options=[o['start'] for o in h.notes if o['part'] in ('T','B') and
                     max(n['start']+.28,v-2.5*h.beat)<o['start']<v-.5*h.beat]
            if not options:continue
            u=max(options)
            if np.mean(h.db[h.period(u-.4,u-.05),i,0])-np.mean(h.db[pre,i,0])<8:continue
            _edit(rows,log,'two partials stop and re-enter with the accompaniment',[n],
                  [dict(n,end=u),dict(n,start=round(float(v),2))],
                  rises_db=[_round(k) for k in rise[:2]],support_in_gap=_round(h.support[pre,i].mean()))
            break


def _divisi(rows,h,model,log):
    """An exploratory lower-branch continuation. Do not move a single
    uncertain tenor. Require consecutive steps coupled to a moving upper
    branch, stereo consistency, and independent lower-pitch attacks.
    """
    seq=sorted([n for n in rows if n['part']=='A' and n['start']>=h.start and n['end']<=h.end],key=_order)
    tenors=[n for n in rows if n['part']=='T' and n['start']>=h.start and n['end']<=h.end]
    options=[]
    for lo in seq:
        for hi in seq:
            if hi['midi']<=lo['midi'] or not _concurrent(lo,hi,.24):continue
            if abs(hi['end']-lo['end'])>.5*h.beat:continue
            lower=lo['midi']
            upper=hi
            path=[]
            while True:
                nxt=[n for n in seq if abs(n['start']-upper['end'])<.24*h.beat
                     and 0<abs(n['midi']-upper['midi'])<=4 and n['midi']>lower+1]
                if len(nxt)!=1:break
                nxt=nxt[0]
                shift=nxt['midi']-upper['midi']
                t=nxt['start']
                choices=[]
                for src in tenors:
                    if any(existing[1]==src for existing in path):continue
                    m=src['midi']
                    if src['start']>t+h.beat or src['end']<t+.30:continue
                    if (m-lower)*shift<=0 or abs((m-lower)-shift)>1:continue
                    if m>=nxt['midi']-2 or abs(m-lower)>4:continue
                    if any(o['midi']==m and _concurrent(nxt,o,.20) for o in seq):continue
                    probe=dict(nxt,midi=m)
                    obs=h.report(probe)
                    projection=_classify(obs,model)
                    # Look at the movement of the two low partials. A
                    # matching high partial alone could be the upper branch.
                    i=m-32
                    pre=h.period(t-.40,t-.12)
                    post=h.period(t+.09,min(nxt['end'],t+.48))
                    ix=h.period(t-.28,t+.14)
                    if not np.any(pre) or not np.any(post):continue
                    gain=h.db[post,i,:2].mean(0)-h.db[pre,i,:2].mean(0)
                    attack=float(h.attack[ix,i].max())
                    later=h.period(t+.12,nxt['end']-.02)
                    after=float(np.mean(h.support[later,i]))
                    before=float(np.min(h.support[pre,i]))
                    if projection<.35 or after<.31:continue
                    # An adjacent step can be legato. Do not assume a
                    # synchronized attack. Keep its own timing only when
                    # the two semitone saliences exchange dominance.
                    crossover=False
                    if attack<.36:
                        if not path or abs(m-lower)>1 or projection<.62:continue
                        if not t<=src['start']<nxt['end']-.22:continue
                        old=lower-32
                        late=h.period(src['start']+.04,nxt['end']-.05)
                        if not np.any(late):continue
                        if np.mean(h.support[pre,old]-h.support[pre,i])<.28:continue
                        if np.mean(h.support[late,i]-h.support[late,old])<.28:continue
                        if before>.22 or after<.44:continue
                        probe['start']=src['start']
                        crossover=True
                    if abs(src['start']-t)>.44*h.beat and before>.4:continue
                    detail=dict(stereo=_round(projection),before=_round(before),after=_round(after),
                                two_partial_gains=[_round(k) for k in gain],attack=_round(attack),
                                legato_crossover=crossover)
                    choices.append((attack+projection+after-.18*abs(shift-(m-lower)),src,probe,detail))
                if not choices:break
                item=max(choices,key=lambda k:k[0])
                path.append(item)
                upper=nxt
                lower=item[2]['midi']
            if len(path)>=2 and sum(p[3]['attack']>=.36 for p in path)>=2:options.append((lo,path))

    for lo,path in options:
        if lo not in rows or any(o not in rows for _,o,_,_ in path):continue
        removals=[];additions=[]
        if lo['end']>path[0][2]['start']:
            removals.append(lo)
            additions.append(dict(lo,end=path[0][2]['start']))
        for ix,(_,source,candidate,info) in enumerate(path):
            if ix+1<len(path):candidate=dict(candidate,end=path[ix+1][2]['start'])
            removals.append(source)
            additions.append(candidate)
            # Retain an earlier distinct tone on the original part; if two
            # sections already share that pitch, stop at the shared entry.
            if source['start']<candidate['start']-.45*h.beat:
                overlaps=[z['start'] for z in seq if z['midi']==source['midi'] and
                          source['start']<=z['start'] and z['end']<=candidate['start'] and
                          _concurrent(source,z)]
                stop=min(overlaps) if overlaps else candidate['start']
                if stop-source['start']>.26:additions.append(dict(source,end=stop))
            if source['end']>candidate['end']+.45*h.beat:
                additions.append(dict(source,start=candidate['end']))
        _edit(rows,log,'paired lower line follows consecutive upper steps',removals,additions,
              diagnostics=[entry[3] for entry in path])


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,help='Folder with the audio, feature arrays, and repetition trace')
    cli.add_argument('source',type=Path,help='Transcribed notes JSON')
    cli.add_argument('output',type=Path,help='New notes JSON, with sibling _trace.json')
    cli.add_argument('--mode',choices=('crossing','sustain','divisi'),default='crossing')
    args=cli.parse_args()
    original=_load(args.source)
    result,diagnostics=infer(original,args.folder,args.mode)
    assert undo(result,diagnostics)==sorted(original,key=_order)
    if args.source.resolve()==args.output.resolve():
        cli.error('Use a separate output path to retain the source notes')
    args.output.write_text(json.dumps(result),encoding='utf-8')
    trace=args.output.with_name(args.output.stem+'_trace.json')
    trace.write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
