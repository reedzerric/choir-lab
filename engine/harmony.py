"""Joint acoustic pitch and voice grouping on an audio-derived pulse grid.
Sustained upper lines from melody tracking are soft constraints. Each interval
admits competing ordered sets of low notes. A dynamic program joins them.
"""
from resolve import read,write,W,smooth,spans,overlap,segment,DT,clip
from pitch_model import PITCH
from fusion import weld,join,syllables
import numpy as np,itertools,math
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mx
def load():
    data={}
    for name in ('evidence','clarity','pulse_data'):
        with np.load(W/(name+'.npz')) as f:
            for key in f.files:data[key]=f[key]
    return data
def occupancy(ns,ticks,parts=['B','T','A','S2','S']):
    out=np.zeros((len(ticks)-1,len(parts),len(PITCH)))
    for n in ns:
        if n['part'] not in parts or not 32<=n['midi']<=84:continue
        length=np.maximum(0,np.minimum(n['end'],ticks[1:])-np.maximum(n['start'],ticks[:-1]))
        out[:,parts.index(n['part']),n['midi']-32]+=length/np.diff(ticks)
    return clip(out)
def examine(z,notes):
    ticks=z['beats'];starts=ticks[:-1];ends=ticks[1:]
    mid=(starts+ends)*.5
    N=len(starts)
    # Use the middle of the vowel, reserving the early frames for changes.
    ix=np.rint((starts[:,None]+np.linspace(.23,.89,10)*(ends-starts)[:,None])/DT).astype(int).clip(0,len(z['score'])-1)
    col=lambda a:a[ix].mean(1)
    sound=col(z['score'])
    fund=col(z['fundamental'])
    energy=col(z['F'])
    raw=col(z['raw'])
    h=col(z['evidence'])
    tonal=col(z['scale'])
    noise=col(z['snr'])
    prior=occupancy(notes,ticks)
    old=occupancy(read('voice_g'),ticks)
    thin=occupancy(read('spectral_clean'),ticks)
    support=prior.max(axis=1)
    # A pitched stable partial should not be turned off at a weak consonant.
    E=.67*sound+.15*h+.18*raw
    E+=.15*support+.06*old.max(1)+.03*thin.max(1)
    ridge=np.minimum(np.roll(E,1,axis=0),np.roll(E,-1,axis=0))
    E+=.29*clip(ridge-E)
    E-=.03*clip(E-np.maximum(np.roll(E,1,axis=0),np.roll(E,-1,axis=0)))
    # Local number of independently supported components.
    active=(E>.51)&(mx(E,3,axis=1)<=E+.05)
    degree=gf(active.sum(1).astype(float),2.3)
    lowcount=gf(active[:,PITCH<61].sum(1).astype(float),3.8)
    texture=(degree>2.35)&(lowcount>1.3)
    for b,c in spans(~texture):
        if b>0 and c<N and c-b<=4:texture[b:c]=True
    for b,c in spans(texture):
        if c-b<4:texture[b:c]=False
    upper=prior[:,3:].max(axis=1)
    return locals()
def candidates(A,i,focus='BTA'):
    E=A['E'][i].copy()
    low=A['lowcount'][i]
    prior=A['prior'][i];old=A['old'][i]
    keep=prior[:3].max(0)
    upper=A['upper'][i]
    # When a sustained octave is prominent, favor evidence of a distinct
    # low fundamental. A shared upper partial alone offers no extra support.
    harmony=A['tonal'][i]
    raw=A['raw'][i]
    fund=A['fund'][i];power=A['energy'][i]
    E-=.38*upper
    E-=.24*(1-harmony)**2
    E-=.42*clip((.16-raw)/.16)*clip((.42-fund)/.42)
    E-=.20*clip((.17-raw)/.17)*(PITCH>=51)
    E-=.11*clip((.31-fund)/.31)*(PITCH<51)
    # Fixed assignments are avoided at the tenor/alto and bass/tenor boundaries.
    cutoff=.47-.022*clip(low-2)
    value=(E-cutoff)*3.0
    ids=np.flatnonzero((PITCH>=35)&(PITCH<=73)&(E>.285)&((upper<.56)|(keep>.53)))
    if len(ids)>9:ids=np.sort(ids[np.argsort(value[ids])[-9:]])
    maximum=2 if A['degree'][i]>5.3 else 1
    opts=[]
    # Within each possible selection, ordered cuts define sections.
    for size in range(min(len(ids),4+maximum)+1):
        for picks in itertools.combinations(ids,size):
            notes=tuple(m+32 for m in picks)
            pair=sum(.57 if b-a==1 else .13 if b-a==2 else .0 for a,b in zip(notes,notes[1:]))
            weight=sum(value[m] for m in picks)-pair
            for b in range(max(size-2-maximum,0),min(2,size)+1):
                for t in range(max(0,size-b-maximum),min(2,size-b)+1):
                    labels=(0,)*b+(1,)*t+(2,)*(size-b-t)
                    groups=(notes[:b],notes[b:b+t],notes[b+t:])
                    sc=weight
                    if not b:sc-=.4*min(1,low/2)
                    if not t:sc-=.3*min(1,low/2)
                    if size-b-t==0:sc-=.1
                    if size-b-t==2:sc-=.85
                    if b==2:sc-=.15
                    if t==2:sc-=.12
                    broken=False
                    for k,(g,m) in enumerate(zip(labels,picks)):
                        pitch=m+32
                        lower,core,high=[(34,47,60),(47,57.3,69),(54,64.2,75)][g]
                        if not lower<=pitch<=high:broken=True;break
                        sc+=.23*prior[g,m]+.08*old[g,m]-.009*(pitch-core)**2
                        if g==0 and pitch>=55:sc-=.18*(pitch-54)
                        if g==2 and pitch<60:sc-=.10*(60-pitch)
                    if broken:continue
                    if b==2:
                        d=notes[1]-notes[0];sc-=max(0,4-d)*.13+.08*max(0,d-12)
                    if t==2:
                        d=notes[b+1]-notes[b];sc-=max(0,2-d)*.08+.09*max(0,d-7)
                    opts.append((sc,groups))
    return sorted(opts,reverse=True)[:48]
from functools import lru_cache
@lru_cache(16384)
def voice_motion(x,y):
    if x==y:return 0.
    a,b=len(x),len(y)
    if a>b:return voice_motion(y,x)
    if not a:return .45+.14*(b-1)
    def leap(a,b):
        if a==b:return 0.
        return .14+min(.45,abs(a-b)*.054)+.035*max(0,abs(a-b)-7)
    if a==b:return sum(leap(i,j) for i,j in zip(x,y))
    return min(leap(x[0],j) for j in y)+.33
def walk(A,weight=1.15):
    ticks=A['ticks'];z=A['z']
    paths={}
    for left,right in spans(A['texture']):
        past=[(0.,((),(),()),None)]
        for i in range(left,right):
            options=candidates(A,i)
            cur=[]
            for gain,chord in options:
                edges=[]
                for val,prev,trace in past:
                    cost=voice_motion(prev[0],chord[0])+voice_motion(prev[1],chord[1])+voice_motion(prev[2],chord[2])
                    edges.append(val-cost*weight)
                j=int(np.argmax(edges))
                cur.append((gain+edges[j],chord,(chord,past[j][2])))
            past=sorted(cur,key=lambda t:-t[0])[:32]
        end=past[0][2]
        for i in reversed(range(left,right)):
            paths[i]=end[0];end=end[1]
    return paths
def notes_from_paths(source,A,paths):
    upper=[n for n in source if n['part'] in ('S','S2')]
    rest=[dict(n) for n in source if n['part'] in 'ATB']
    fields=A['ticks'];boundaries=[]
    for a,b in spans(A['texture']):
        l=fields[a];r=fields[b]
        boundaries.append((float(l),float(r)))
        rest=[n for n in rest if n['start']>=r or n['end']<=l]+[
            dict(n,start=float(max(n['start'],r))) if n['end']>r else dict(n,end=float(min(n['end'],l))) for n in rest
            if n['start']<r and n['end']>l and (n['end']>r+.18 or n['start']<l-.18)]
    added=[]
    for i,chord in sorted(paths.items()):
        for part,notes in zip('BTA',chord):
            for m in notes:added.append(dict(start=float(fields[i]),end=float(fields[i+1]),part=part,midi=int(m)))
    return sorted(upper+rest+weld(added,.05),key=lambda x:x['start']),boundaries
def generate(z,source):
    A=examine(z,source);trace=walk(A)
    notes,regions=notes_from_paths(source,A,trace)
    print('Chordal spans',regions,'core notes',len(notes))
    write('harmonic_spans',regions)
    write('harmonic_runs',notes)
    out=syllables(notes,read('attacks_k'))
    print(len(out))
    write('harmonic',out)
if __name__=='__main__':generate(load(),read('integrated'))
