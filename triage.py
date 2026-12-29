"""Rank listening checks after inference, without access to any reference score.
Scores describe disagreement among audio passes, not independent votes.
"""
import numpy as np
from pathlib import Path
import json,csv

def pack(events):
    return {k:np.array([n[k] for n in events]) for k in ('part','midi','start','end')}
def support(main,other):
    """One competing event can confirm at most one note within the same part."""
    q=pack(other);t=pack(main)
    n=len(main)
    s=np.zeros((n,4),'f')
    for m in np.unique(t['midi']):
        a=np.flatnonzero(t['midi']==m);b=np.flatnonzero(q['midi']==m)
        if not len(b):continue
        def pair(k):return t[k][a,None],q[k][None,b]
        x,y=pair('start');z,h=pair('end');l,r=pair('part')
        span=z-x;dur=h-y
        shared=np.maximum(0.,np.minimum(z,h)-np.maximum(x,y))
        jt=shared/(span+dur-shared+1.e-6)
        lag=abs(x-y)
        near=np.exp(-.5*(lag/np.clip(.42*span,.106,.277))**2)
        hit=(.6*near+.40*jt**.55)*np.minimum(1.,near+3.*shared/np.minimum(span,dur))
        pairs=list(zip(*np.where((l==r)&(hit>.01))))
        pairs.sort(key=lambda ij:-hit[ij])
        used=set()
        for j,k in pairs:
            if k in used or s[a[j],0]:continue
            s[a[j],0]=hit[j,k];s[a[j],1]=near[j,k];s[a[j],2]=jt[j,k]
            used.add(k)
        s[a,3]=np.max((l!=r)*hit,axis=1)
    return s
def reduce_passes(data,main):
    # Similar versions can differ only in timing. Give those a single vote.
    keep=[];signals=[];coeff=[]
    identity=lambda row:(row['part'],row['midi'],round(row['start']*5),round(row['end']*5))
    core=set(map(identity,main))
    for key,arr in reversed(list(data.items())):
        if arr==main or len(arr)<.39*len(main) or len(arr)>2.30*len(main):continue
        s=set(map(identity,arr))
        if len(s^core)<.13*len(main) or any(len(s^q)<.155*len(main) for q in keep):continue
        vals=support(main,arr)
        rate=float(vals[:,0].sum()*2/(len(main)+len(arr)))
        if rate<.20:continue
        keep.append(s);signals.append(vals)
        coeff.append((rate*(1.05-rate*.55))**1.8)
        if len(keep)>=10:break
    if not signals:return None
    median=max(.001,float(np.median(coeff)))
    return np.average(np.array(signals),0,weights=np.minimum(coeff,median*2.5))
def rank(data,main,rows,voice=None):
    if not len(main):return []
    assert len(main)==len(rows)
    A=reduce_passes(data,main)
    out=[]
    # A split staff makes a single pitch ambiguous even when several
    # alternative algorithms agree. Use a sweep, avoiding an N x N matrix.
    split=np.zeros(len(main),bool);density=np.zeros(len(main),int)
    present=[]
    for i in sorted(range(len(main)),key=lambda k: main[k]['start']):
        n=main[i];present=[j for j in present if main[j]['end']>n['start']]
        active=[]
        for j in present:
            other=main[j]
            overlap=min(n['end'],other['end'])-n['start']
            if overlap>.4*min(n['end']-n['start'],other['end']-other['start']):
                active.append(j)
                if n['part']==other['part'] and n['midi']!=other['midi']:split[i]=split[j]=True
        for j in active+[i]:density[j]=max(density[j],len(active)+1)
        present.append(i)
    for i,(n,r) in enumerate(zip(main,rows)):
        e=float(r['pitch_support']);on=float(r['attack_support'])
        risk=int(r['review_priority'])/100
        flags=r['flags'].split(', ') if r['flags'] else []
        nextrow=dict(r)
        if A is not None:
            sound,start,cover,rival=[float(z) for z in A[i]]
            doubt=.63*(1-sound)+.12*(1-start)+.11*(1-cover)+.14*max(0,rival-sound)
            risk=.28*risk+.72*doubt
            if sound<.36:flags.append('disputed detection')
            if rival>max(.42,sound+.12):flags.append('alternate staff')
            elif sound>.54 and cover<.41:flags.append('uncertain length')
            nextrow['audio_agreement']=round(sound,4)
            nextrow['other_part_support']=round(rival,4)
        else:
            nextrow['audio_agreement']=nextrow['other_part_support']=''
        if voice and i<len(voice) and voice[i].get('available'):
            v=voice[i]
            if v['part']==n['part'] and v['midi']==n['midi']:
                risk=.83*risk+.17*(.34*(1-v['voice_support'])+.40*max(0.,min(1.,.57-1.4*v['margin']))+.26*v['instrument'])
        if split[i]:
            flags.append('split staff')
            risk+=.24+.11*(1-on)
        elif density[i]>=5 and n['part']!='V':
            risk+=.036
        nextrow['review_priority']=int(np.clip(round(100*risk),0,100))
        nextrow['flags']=', '.join(flags)
        out.append(nextrow)
    return out
def generate(folder,data,chosen,rows):
    folder=Path(folder)
    info=json.loads((folder/'decisions.json').read_bytes()) if (folder/'decisions.json').exists() else {}
    ranked=rank(data,data[chosen],rows,info.get('accompaniment_model',{}).get('notes'))
    if ranked:
        with (folder/'review.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(ranked[0]))
            w.writeheader();w.writerows(ranked)
    return ranked
