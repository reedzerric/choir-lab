"""Find sung repetitions inside an imitative convergence using only sound.

Match vowel changes *across entrances*, in local pulse units. Anchor the
initial articulations to the exposed pitch pair in the same recording.
Test for renewed energy on a sustained continuation of the same pitch.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks
from resolve import W,read,write
from harmony import load

def learn(notes,tail,template,z,mode):
    beat=tail['beat'];q=tail['target'];p=tail['incoming']
    recurring=tail['events']; t=tail['end'];size=len(recurring)
    if len(template)<3 or size<5 or beat<=.1 or q<32 or q>84:return [],{}
    # Find a compatible incoming interval from a sparse phrase in this wave.
    spans=[(u,v,w) for u,v,w in zip(template,template[1:],template[2:]) if
        v['midi']==q and u['midi']==p and v['end']-v['start']>=2.4*beat]
    if not spans:return [],{}
    u,v,w=spans[0]
    references={n['start'] for n in notes if n['part']==v['part'] and n['midi']==q and
                n['start']>=v['start']+.4*beat and n['start']<v['end']-.25*beat}
    if not references:return [],{}
    from_beg=np.array(sorted(references))-v['start']
    ticks=z['beats']
    j=np.argmin(abs(ticks-v['start']))
    bpm=np.median(np.diff(ticks[max(0,j-4):j+12]))
    repeat=np.round(from_beg/bpm*2)/2
    limit=(v['end']-v['start'])/bpm
    intervals=[]
    for part in set(e['part'] for e in recurring):
        a=[n['end'] for n in recurring if n['part']==part]
        if len(a)>1:intervals.extend(np.diff(a))
    if not intervals:return [],{}
    maxlen=round(np.median(intervals)/beat)
    cycle=np.median(intervals)/max(maxlen,1)
    if maxlen<4 or maxlen>16 or not .64*beat<cycle<1.4*beat:return [],{}
    times=np.arange(-.42,maxlen-.68,.04)
    hz=np.array([n['end'] for n in recurring])
    ix=np.rint((hz[:,None]+times[None,:]*cycle)/.04).astype(int).clip(0,len(z['power'])-1)
    db=20*np.log10(z['power'][:,q-32]+1.e-4)
    contour=gf(db,.93,axis=0)[ix,1:6]
    contour-=np.median(contour,axis=1,keepdims=True)
    center=gf(np.mean(np.clip(contour,-16,16),axis=(0,2)),2.)
    troughs,props=find_peaks(-center,prominence=.72,distance=round(.66/.04))
    detected=[(round(float(times[i]),2),round(float(d),2)) for i,d in zip(troughs,props['prominences'])]
    if not any(d>1.6 and any(abs(a-b)<.64 for b in repeat) for a,d in detected):return [],{}
    cuts=list(repeat)
    # A renewed vowel peak after the exposed line has left the pitch.
    if mode=='trough':
        renewed=[(a,d) for a,d in detected if a>repeat[-1]+.55 and abs(a-limit)<1.1 and d>=1.15]
        if renewed:cuts.append(round(max(renewed,key=lambda u:u[1])[0]))
    elif mode=='step':
        renewed=[(a,d) for a,d in detected if a>repeat[-1]+.55 and abs(a-limit)<1.1 and d>=1.15]
        if renewed:cuts.append(round(min(repeat[-1]*2,repeat[-1]+np.median(np.diff(np.r_[0,repeat])))))
    elif mode=='slow':
        leads=[(a,d) for a,d in detected if abs(a-repeat[0])<1.25 and d>1.25]
        if leads:
            first=max(leads,key=lambda x:x[1])[0]
            advance=round(first)-repeat[0]
            cuts=[c+advance for c in cuts]
        last=[(a,d) for a,d in detected if a>cuts[-1]+.55 and abs(a-limit)<1. and d>=1.15]
        if last:cuts.append(round(max(last,key=lambda x:x[1])[0]))
    elif mode=='dilate':
        cuts=[c*2 for c in cuts]+[round(.72*maxlen)]
    elif mode=='spectral':
        cuts=[round(a) for a,d in detected if d>2 and a<maxlen-1.25 and a>.5]
    cuts=sorted(set(float(k) for k in cuts if .5<=k<maxlen-1.1))
    return cuts,dict(source=float(v['start']),beat=float(cycle),template=repeat.tolist(),span=float(limit),dips=detected,splits=cuts)
def articulate(notes,z,tails,template,mode='trough',clock='local'):
    out=list(notes);trace=[]
    for tail in tails:
        offsets,diagnostic=learn(notes,tail,template,z,mode)
        if not offsets:continue
        trace.append(diagnostic)
        q=tail['target'];period=diagnostic['beat'];pulses=z['beats']
        for e in tail['events']:
            match=next((n for n in out if n['part']==e['part'] and n['midi']==q and
                         abs(n['start']-e['end'])<period*.33 and n['end']-n['start']>2*period),None)
            if not match:continue
            if clock=='pulse':
                i=int(np.argmin(abs(pulses-e['end'])))
                dates=np.interp(i+np.array(offsets),np.arange(len(pulses)),pulses)
            else:dates=e['end']+period*np.array(offsets)
            cuts=[match['start']]+[round(float(d),3) for d in dates if match['start']+.35*period<d<match['end']-.45*period]+[match['end']]
            out.remove(match)
            out.extend(dict(match,start=a,end=b) for a,b in zip(cuts,cuts[1:]) if b>a)
    return sorted(out,key=lambda n:n['start']),trace
if __name__=='__main__':
    notes=read('contour_sound_s');z=load()
    tails=read('chorus_r_trace').get('tails',[])
    tpl=read('upper_i_trace')['template']
    for mode in ('short','trough','step','slow','dilate','spectral'):
        out,report=articulate(notes,z,tails,tpl,mode)
        print(mode,len(out),report)
        write('sy_'+mode,out)
