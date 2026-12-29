"""Blind voice leading and residual-fundamental recovery for choral recordings.

Run with no arguments alongside choir.wav, blind.json and combined_v4input.json.
Writes voice_g.json with one event per SATB label. Distinct pitches can overlap
within a section. Unisons carried over from the initial transcription and pure
octave doublings are ambiguous in a mixed recording. All pitch changes and
additional events must have measured local fundamental support in the waveform.
"""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import wavfile
from scipy.fft import rfft
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, binary_closing

ROOT=Path(__file__).parent
PARTS='SATB'
HOP=.04
NKEY=96
def smooth(a,n):return gaussian_filter1d(a,n,axis=0,mode='nearest')
def clip(x):return np.clip(x,0,1)
def load(name):return json.loads((ROOT/(name+'.json')).read_text(encoding='utf-8-sig'))
def hz(m):return 440*2**((m-69)/12)
def spans(a):
    return np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2)
def interval(n):
    a,b=[int(np.ceil(n[key]/HOP-1e-6)) for key in ['start','end']]
    return slice(max(0,a),max(1,a+1,b))
def spectrum():
    rate,x=wavfile.read(ROOT/'choir.wav')
    x=x.astype('f')
    if x.ndim==1:x=x[:,None]
    x=resample_poly(x,6000,rate,axis=0)
    x/=np.max(abs(x))+1e-8
    z=np.lib.stride_tricks.sliding_window_view(np.pad(x,((960,960),(0,0))),1920,axis=0)[::240]
    power=np.empty((len(z),2049),'f')
    stereo=np.empty_like(power)
    for i in range(0,len(z),256):
        sl=slice(i,i+256)
        amp=abs(rfft(z[sl]*np.hanning(1920).astype('f'),4096,axis=-1,workers=2))
        power[sl]=np.sqrt((amp**2).mean(1))
        stereo[sl]=np.log((amp[:,0]+.0001)/(amp[:,-1]+.0001))
    return power,stereo

def observe(power,stereo):
    """Each local maximum may support one fundamental and several partials."""
    step=6000/4096
    mx=power.max(axis=1)
    y=power[:,1:-1]
    r,k=np.where((y>power[:,:-2])&(y>=power[:,2:])&(y>np.maximum(.009*mx[:,None],.0005*mx.max())))
    k+=1
    left,mid,right=np.log(power[r[:,None],k[:,None]+np.arange(-1,2)]+1e-8).T
    delta=.5*(left-right)/np.minimum(-.001,left+right-2*mid)
    freq=(k+delta)*step
    mm=69+12*np.log2(freq/440)
    amp=power[r,k]
    ratio=amp/(mx[r]+.001*mx.max()+1e-8)
    # A circular pitch-class residual avoids a sharp discontinuity at +/-50 cents.
    sel=(freq>73)&(freq<1150)&(ratio>.09)
    def local(z):
        return smooth(np.bincount(r[sel],z[sel]*ratio[sel]**1.2,minlength=len(mx)),70)
    sine,cosine=local(np.sin(mm*2*np.pi)),local(np.cos(mm*2*np.pi))
    phase=np.arctan2(sine,cosine)/(2*np.pi)
    lock=np.hypot(sine,cosine)
    good=lock>max(.001,.025*np.max(lock))
    tuning=np.zeros(len(mx))
    # Unwrap each phrase independently across silences.
    for a,b in spans(good):
        track=np.unwrap(phase[a:b]*2*np.pi)/(2*np.pi)
        tuning[a:b]=track-np.round(np.median(track))
    side=np.maximum(5,np.round(.052*k)).astype(int)
    around=(k[:,None]+np.rint(side[:,None]*np.array([-1.4,-1,-.7,.7,1,1.4]))).astype(int)
    bg=np.median(power[r[:,None],np.clip(around,0,power.shape[1]-1)],axis=1)
    contrast=20*np.log10((amp+.0001)/(bg+.0001))
    db=20*np.log10(ratio+1e-8)
    quality=clip((contrast-3)/14)*clip((db+36)/21)
    shape=(len(mx),NKEY)
    base=np.zeros(shape);extra=np.zeros(shape);pan=np.zeros(shape)
    for h in range(1,7):
        pitch=mm-12*np.log2(h)-tuning[r]
        m=np.rint(pitch).astype(int)
        err=abs(pitch-m)
        rel=quality*np.exp(-.5*(err/.39)**2)
        ok=(m>=32)&(m<NKEY)
        ij=r[ok],m[ok]
        value=np.zeros(shape)
        np.maximum.at(value,ij,rel[ok])
        if h==1:
            base=value
            ix=np.flatnonzero(ok)[rel[ok]==value[ij]]
            pan[r[ix],m[ix]]=stereo[r[ix],k[ix]]
        else:
            extra+=value/np.sqrt(h)
    sal=base*(.68+.32*clip(extra/.85))
    return sal,extra,pan,tuning

def grid(notes,N):
    V=np.zeros((N,4),int)
    for n in notes:V[interval(n),PARTS.index(n['part'])]=n['midi']
    return V

def prepare(initial,blind,sal,extra,pan):
    N=len(sal)
    orig=grid(initial,N)
    count=np.array([len(set(row)-{0}) for row in orig])
    dense=smooth((count>=2).astype(float),24)>.38
    support=np.zeros_like(sal)
    for n in blind:
        if not 32<=n['midi']<NKEY:continue
        ix=interval(n),n['midi']
        support[ix]=np.maximum(support[ix],n['note_score']/100)
    s=smooth(sal,1.7)
    anchors=[]
    for raw in initial:
        n=dict(raw)
        i=interval(n)
        m=n['midi']
        if i.start>=N or n['end']<=n['start'] or not 32<=m<NKEY:continue
        active=bool(np.mean(dense[i])>.5)
        # Allow neighboring semitones only if the WAV has independent ridges at the
        # tuning-corrected fundamental. A nominal pitch alone cannot add a note.
        if 32<m<NKEY-1:
            evidence=s[i,m-1:m+2].mean(0)
            alt=int(evidence.argmax())
            # For quieter fundamentals corroborate the neighboring pitch with
            # its upper partials. Never shift on harmonic evidence alone.
            high=extra[i,m-1:m+2].mean(0)
            lead=evidence[alt]-evidence[1]
            confirmed=(active and evidence[1]<.17 and evidence[alt]>.11
                       and lead>.035 and lead+.17*(high[alt]-high[1])>.12)
            if confirmed or (evidence[alt]>.26 and lead>(.16 if active else .27)):
                n['midi']+=alt-1
        m=n['midi']
        if not np.any(sal[i,m]>.03):continue
        strength=float(s[i,m].mean())
        keep=float(support[i,m].mean())
        n.update(original=raw['midi'],active=active,level=strength,base=True,
                 score=1.7+3*strength+.75*keep if active else 5)
        anchors.append(n)
    D=np.zeros_like(s,dtype=bool)
    for n in anchors:D[interval(n),n['midi']]=True
    # Estimate harmonic masking using the contemporaneous fundamental, including
    # sustained lower voices whose individual starts were missed by the tracker.
    parent=np.zeros_like(s)
    for offset in [12,19,24,28,31,34]:
        parent[:,offset:]=np.maximum(parent[:,offset:],np.maximum(
            clip((s[:,:-offset]-.17)/.29),.9*D[:,:-offset]))
    # Marginalize chord identity instead of forcing a hard chord. This is
    # a weak tie-breaker only, so passing tones and non-tertian chords remain possible.
    chroma=np.zeros((N,12))
    for m in range(NKEY):
        chroma[:,m%12]=np.maximum(chroma[:,m%12],D[:,m]*(.4+.6*s[:,m]))
    chords=[(0,4,7),(0,3,7),(0,3,6),(0,4,8),(0,5,7),(0,4,7,10),(0,3,7,10)]
    mat=np.array([[(j-i)%12 in row for j in range(12)] for row in chords for i in range(12)],float)
    weight=np.exp(3*(smooth(chroma,2)@mat.T-.4*mat.sum(1)))
    compatible=weight@mat/weight.sum(1)[:,None]
    near=maximum_filter1d(D,size=3,axis=1)
    onset=np.array(sorted({x['start'] for x in anchors}))
    ending=np.array(sorted({x['end'] for x in anchors}))
    def snap(t,edges,rad):
        if not len(edges):return t
        k=edges[np.argmin(abs(edges-t))]
        return float(k if abs(k-t)<rad else t)
    supplements=[]
    for m in range(36,83):
        # Permit drifted tracker matches on the immediately adjacent semitones.
        tracked=np.maximum(support[:,m],.77*support[:,m-1:m+2].max(1))
        available=dense&~near[:,m]
        # Only grow from a sustained fundamental. Shared harmonics alone are weak.
        quality=s[:,m]-.41*parent[:,m]+.13*tracked
        for a,b in spans(binary_closing((quality>.315)&available,iterations=3)&available):
            if b-a<7:continue
            sl=slice(a,b)
            level=float(s[sl,m].mean())
            claim=float(parent[sl,m].mean())
            track=float(tracked[sl].mean())
            length=(b-a)*HOP
            add=float(np.minimum(1,extra[sl,m]).mean())
            if level<.375 or claim>.62 or (level<.45 and track<.16):continue
            if track<.06 and (add<.17 or length<.4 or level<.47):continue
            if m>72 and track<.22:continue
            if m>66 and track<.07 and claim>.2:continue
            if m>62 and claim>.26 and track<.2:continue
            # Do not turn a small tail of a previously accepted note into a new one.
            close=D[max(a-4,0):min(b+4,N),m].any()
            if close and length<.42:continue
            t=snap(round(float(a*HOP),3),onset,.125)
            e=snap(round(float(b*HOP),3),ending,.125)
            if e-t<.26:continue
            v=4.6*(level-.45)+1.65*track+.75*add+min(length,1.3)*.88-1.45*claim-.56
            v+=.82*(compatible[sl,m%12].mean()-.36)
            supplements.append(dict(start=t,end=e,midi=m,part=None,active=True,
                                    base=False,score=v,level=level,original=None))
    notes=sorted(anchors+supplements,key=lambda x:(x['start'],not x['base'],-x['midi']))
    center=np.array([70.,64.,57.,49.])
    pan0=np.zeros(4)
    for j,q in enumerate(PARTS):
        loud=[n for n in anchors if n['active'] and n['part']==q and n['level']>.5]
        if len(loud)>=8:
            center[j]=.5*(center[j]+np.median([n['midi'] for n in loud]))
            pan0[j]=np.median([np.average(pan[interval(n),n['midi']],weights=.01+sal[interval(n),n['midi']]) for n in loud])
    for n in notes:
        sl=interval(n)
        m=n['midi']
        n['pan']=float(np.average(pan[sl,m],weights=.01+sal[sl,m]))
    print('events',len(anchors),'dense',sum(n['active'] for n in anchors),
          'adjacent corrections',sum(n['original']!=n['midi'] for n in anchors),
          'residual candidates',len(supplements),'centers',center,'pan',pan0.round(2))
    return notes,center,pan0

def assign(notes,center,pan0,width=160):
    """Beam search over two seats per section, with phrase-length forgetting.

    Seats within a section are interchangeable. A second singer costs extra
    while both are active, avoiding a gratuitous split to escape a leap.
    """
    from math import exp
    bounds=[(56,85),(51,78),(44,70),(33,64)]
    beam={(-1,)*8:(0.,None)}
    for i,n in enumerate(notes):
        t,e,m=n['start'],n['end'],n['midi']
        q0=n['part']
        # Merge histories whose relevant notes ended before the phrase.
        compact={}
        for state,best in beam.items():
            state=tuple(k if k>=0 and notes[k]['end']>t-1.8 else -1 for k in state)
            if state not in compact or best[0]>compact[state][0]:compact[state]=best
        beam=compact
        nxt=dict(beam)
        options=[]
        for q,(lo,hi) in enumerate(bounds):
            if not n['active'] and PARTS[q]!=q0:continue
            if not lo<=m<=hi and PARTS[q]!=q0:continue
            cost=.0125*(m-center[q])**2+.17*min(2.,abs(n['pan']-pan0[q]))
            if q0 and PARTS[q]!=q0:cost+=.56
            if n['active'] and n['level']<.15:cost+=1.7
            if not n['active']:cost*=.15
            options.append((q,float(n['score']-cost)))
        for state,(value,path) in beam.items():
            live=[(j//2,notes[k]) for j,k in enumerate(state) if k>=0 and notes[k]['end']>t+.001]
            for q,prior in options:
                score=value+prior
                for p,prev in live:
                    dur=min(e,prev['end'])-t
                    weight=min(1.,dur/.19)
                    leap=abs(m-prev['midi'])
                    if not leap:
                        if p==q or not (prev['base'] and n['base'] and prev['part']!=q0):
                            score=-1e20;break
                        if n['active']:score-=.75
                    if p==q:
                        if dur>=.14:
                            score-=.94+.06*max(0,leap-6)
                    if p!=q and (p-q)*(prev['midi']-m)>0:
                        score-=weight*(2+.23*leap)
                    # Resolving suspensions may make a second for a short time.
                    if leap==1:score-=weight*2.05
                    elif leap%12 in (1,11):score-=weight*.23
                    elif leap%12 in (3,4,7,8,9):score+=weight*.075
                    if abs(prev['start']-t)<.09:score+=.045
                if score<-1e10:continue
                best_slot=-1;move=-1e20
                for seat in (2*q,2*q+1):
                    k=state[seat]
                    if k<0:
                        bonus=0 if seat==2*q else -.13
                    else:
                        a=notes[k]
                        gap=t-a['end']
                        if gap < -min(.135,.27*(a['end']-a['start'])):continue
                        step=abs(m-a['midi'])
                        bonus=exp(-max(0.,gap)/.8)*(.78-.11*step-.094*max(0,step-5))
                        if gap<0:bonus+=gap*3.8
                        if gap<.08 and step<=3:bonus+=.16
                    if bonus>move:best_slot=seat;move=bonus
                if best_slot<0:continue
                # Keep a new line in the same voice through sequential attacks.
                total=score+move
                updated=state[:best_slot]+(i,)+state[best_slot+1:]
                if total>nxt.get(updated,(-1e30,None))[0]:
                    nxt[updated]=(total,(i,best_slot,path))
        beam=dict(sorted(nxt.items(),key=lambda kv:kv[1][0],reverse=True)[:width])
    _,path=max(beam.values(),key=lambda p:p[0])
    chosen=[]
    while path:
        i,seat,path=path
        chosen.append((notes[i],seat))
    return chosen[::-1]

def render(chosen):
    out=[];previous={}
    for n,seat in chosen:
        q=PARTS[seat//2]
        x={k:n[k] for k in ('start','end','midi')}
        x['part']=q
        if seat in previous:previous[seat]['end']=min(x['start'],previous[seat]['end'])
        # Snap tiny independent release overlaps to the next attack. Longer
        # simultaneously supported pitches in one section are genuine candidates
        # for divisi, so they are retained.
        sibling=previous.get(seat^1)
        if sibling and 0<sibling['end']-x['start']<.14 and x['start']-sibling['start']>.15:
            sibling['end']=x['start']
        previous[seat]=x
        out.append(x)
    return out

def run():
    initial,blind=load('combined_v4input'),load('blind')
    sal,extra,pan,tune=observe(*spectrum())
    print('tuning cents',np.round(np.percentile(tune,[5,50,95])*100,1))
    ns,c,p=prepare(initial,blind,sal,extra,pan)
    chosen=assign(ns,c,p)
    print('retained',sum(n['base'] for n,j in chosen),'reassigned',sum(n['base'] and n['part']!=PARTS[j//2] for n,j in chosen),
          'residual',Counter(PARTS[j//2] for n,j in chosen if not n['base']))
    # A release can move when another line starts. Discard any event whose
    # entire acoustic support vanished when its release was clipped.
    out=[x for x in render(chosen) if np.any(sal[interval(x),x['midi']]>.03)]
    for q in PARTS:
        used=np.zeros_like(sal,dtype=bool)
        for x in out:
            if x['part']!=q:continue
            ix=interval(x),x['midi']
            assert not used[ix].any(),x
            used[ix]=True
    assert all(x['end']>x['start'] and type(x['midi'])==int and x['part'] in PARTS for x in out)
    print('output',len(out),Counter(x['part'] for x in out))
    (ROOT/'voice_g.json').write_text(json.dumps(out,indent=1),encoding='utf-8')

if __name__=='__main__':run()
