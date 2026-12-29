"""Dense-note proposals from spectral evidence and contour tracking.
No score or song-specific parameters. Timing units are seconds."""
import itertools,math
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, maximum_filter1d as mx
from scipy.signal import find_peaks
from resolve import W,read,write,clip,smooth,spans,segment,overlap,DT
from pitch_model import PITCH
parts='SATB'
def clean(n):return {k:n[k] for k in ('part','midi','start','end')}
def choose():
    original=read('combined_v4input')
    a=np.load(W/'evidence.npz')
    score,peak,raw,contrast,scale,level=[a[k] for k in ('evidence','peak','raw','contrast','scale','level')]
    voice=raw*.32+peak*.48+contrast*.2
    strength=.61*score+.32*voice+.07*scale
    N=len(level)
    times=np.arange(N)*DT
    activity=np.zeros_like(raw)
    for n in original:activity[segment(n),n['midi']-32]=1
    # Multiple distinct pitches are stronger evidence of an active chord than unison singers.
    dense=smooth((activity.sum(1)>=2)*1.,1.55)>.43
    cf=smooth(contrast,.09)
    # A transient broad lobe spilling into a neighbor has little independent support.
    anchors=[]; changed=0
    for n in original:
        x=dict(n);sl=segment(n);m=n['midi']-32
        if m<=0 or m>=len(PITCH)-1 or sl.start>=N:continue
        target=score[sl,m-1:m+2]
        q=(.47*target+.36*voice[sl,m-1:m+2]+.17*scale[sl,m-1:m+2]).mean(0)
        edge=np.max(q)-q[1]
        if edge>(.16 if dense[sl].mean()>.5 else .32) and np.max(q)>.48:
            c=np.argmax(q)
            if np.mean(peak[sl,m-1+c])>.17:
                m+=int(c)-1
                x['midi']=m+32;changed+=1
        e=strength[sl,m]
        x.update(cert=float(e.mean()),energy=float(peak[sl,m].mean()),prior=n['part'],origin='base',source=n['midi'])
        # Substantial tuning correction can expose a second copy of a single note.
        if dense[sl].mean()>.55:
            if e.max()<.33 and x['energy']<.19:continue
            if x['cert']<.43 and n['end']-n['start']<.26:continue
        anchors.append(x)
    # Consolidate same-line, adjacent detections that arose from semitone wobble.
    pre=[]
    for p in parts:
        prev=None
        for x in [n for n in anchors if n['part']==p]:
            if prev and prev['midi']==x['midi'] and (x['start']-prev['end']<=.135) and (x['source']!=prev['source'] or x['start']<prev['end']-.03):
                l=round(prev['end']/DT);r=round(x['start']/DT)
                v=peak[max(0,min(l,r)-6):max(r,l)+7,x['midi']-32]
                if len(v)>7 and (np.min(v[3:-3])>min(v[:3].mean(),v[-3:].mean())-.22 or x['start']<prev['end']-.03):
                    prev['end']=max(prev['end'],x['end'])
                    prev['cert']=max(prev['cert'],x['cert'])
                    continue
            pre.append(x);prev=x
    anchors=sorted(pre,key=lambda n:n['start'])
    # Raw detection support prior. Events may be a semitone off before tuning compensation.
    supp=np.zeros_like(activity)
    for n in read('blind'):
        m=n['midi']-32;sl=segment(n)
        for j in range(max(0,m-1),min(len(PITCH),m+2)):
            supp[sl,j]=np.maximum(supp[sl,j],n['note_score']/100*(1 if j==m else .73))
    activity.fill(0)
    for n in anchors:activity[segment(n),n['midi']-32]=1
    strength=smooth(strength,.075)
    # Upper tone coincident with a lower voice's harmonic needs stronger support.
    parent=np.zeros_like(strength)
    for i,s in [(12,1),(19,1),(24,1),(28,.7),(31,.8)]:
        parent[:,i:]=np.maximum(parent[:,i:],s*np.maximum(activity[:,:-i]*.82,clip((strength[:,:-i]-.42)*2.6)))
    occupied=mx(activity,3,axis=1)
    atten=clip((mx(strength,3,axis=1)-strength)*1.8)
    likelihood=strength+.1*supp-.1*atten-.13*parent
    out=[];bridges=[]
    for m in range(2,len(PITCH)-2):
        midi=m+32
        avail=dense&(activity[:,m]==0)
        q=likelihood[:,m]
        on=(q>.515)&(peak[:,m]>.065)&(level>1)
        loose=(q>.39)&(level>1)
        # Hysteresis, followed by gap closure around short consonants.
        reg=np.zeros(N,bool)
        for i,j in spans(loose):
            if on[i:j].sum()>=3:reg[i:j]=True
        for i,j in spans(~reg):
            if i>0 and j<N and j-i<=4:reg[i:j]=True
        for i,j in spans(reg&avail):
            if j-i<6:continue
            ids=np.flatnonzero((q[i:j]>.475)&(peak[i:j,m]>.08))
            if len(ids)<5:continue
            a=i+ids[0];b=i+ids[-1]+1
            sl=slice(a,b)
            if np.mean(occupied[sl,m])>.42:continue
            length=(b-a)*DT
            prior=float(supp[sl,m].mean());s=float(scale[sl,m].mean())
            tone=float(peak[sl,m].mean())
            low=midi<54
            covered=float(parent[sl,m].mean())
            cert=float(q[sl].mean())
            high=float(np.quantile(strength[sl,m],.8))
            periodic=float(raw[sl,m].mean())
            near=float(cf[sl,m].mean())
            if length<.24 or cert<.495 or high<.57 or tone<.11:continue
            if prior<.065 and (periodic<.48 or near<.34 or length<.35):continue
            if covered>.64 and (periodic<.48 or tone<.33):continue
            # Reject isolated ghost pitches in a chord, not genuine chromatic notes.
            quality=cert+.06*min(1.,length)+.07*prior+.065*periodic+.025*s-.10*max(0,covered-.4)
            x=dict(start=round(a*DT,3),end=round(b*DT,3),midi=midi,cert=quality,energy=tone,prior=None,origin='neural',source=midi)
            # Attach to a nearby anchor when the center never drops or attacks.
            same=[n for n in anchors if n['midi']==midi and (abs(n['start']-x['end'])<=.19 or abs(x['start']-n['end'])<=.19)]
            if same:
                if length<.5 or quality<.73:continue
                anchor=min(same,key=lambda n:min(abs(n['start']-x['end']),abs(x['start']-n['end'])))
                connection=round((x['start'] if x['start']>=anchor['end']-.01 else x['end'])/DT)
                v=peak[max(0,connection-6):connection+7,m]
                if len(v)>7 and np.min(v[3:-3])>min(v[:3].mean(),v[-3:].mean())-.17:
                    bridges.append((anchor,x));continue
            out.append(x)
    # Merge further independent support into sustained notes when no attack is present.
    for anchor,x in bridges:
        if x['cert']<.745:continue
        if any(n is not anchor and (n['part']==anchor['part'] or n['midi']==x['midi']) and overlap(x,n)>.15 for n in anchors):continue
        anchor['start']=min(anchor['start'],x['start'])
        anchor['end']=max(anchor['end'],x['end'])
    # Don't add two different notes for one spectral maximum.
    extra=[]
    for n in sorted(out,key=lambda k:-k['cert']):
        if any(abs(q['midi']-n['midi'])<=1 and overlap(q,n)>.15 for q in extra):continue
        extra.append(n)
    print('corrections',changed,'anchors',len(anchors),'new',len(extra))
    return anchors,extra
