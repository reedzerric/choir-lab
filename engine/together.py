"""Infer a shared syllable rhythm for accompanied, simultaneous phrases.
Use the strongest measured low attacks, never the letters of the text.
"""
import numpy as np
from collections import Counter
from resolve import W,read,write,clip,overlap
from harmony import load
def windows(entries):
    for j,s in enumerate(entries):
        if s['delay_seconds']>0:continue
        if j+1<len(entries):yield s['start'],entries[j+1]['start']
def loc(t):
    return int(round(t/.04))
def cooperate(notes,entries,ticks,z,route='shared'):
    out=notes.copy();trace=[]
    for a,b in windows(entries):
        tempo=np.median(np.diff(ticks))
        k=tempo*.33
        edges=ticks[(ticks>=a-k)&(ticks<=b-k)]
        for t in edges:
            dom=[n for n in notes if n['part'] in ('B','T') and abs(n['start']-t)<=k]
            current=[n for n in notes if n['part'] in ('B','T') and n['start']<=t+k and n['end']>t+k]
            count=len(dom)
            if count<2 or count<.54*len(current):continue
            both=len(set(n['part'] for n in dom))>1
            if not both:continue
            reattacked=sum(any(v['part']==q['part'] and v['midi']==q['midi'] and abs(v['end']-t)<k for v in notes) for q in dom)
            if route=='repeat' and reattacked<2:continue
            if route=='unanimous' and count<3:continue
            if route=='pure' and not count==len(current):continue
            time=float(np.median([n['start'] for n in dom]))
            if not a<=time<b:continue
            q=loc(time)
            for n in list(out):
                if n['part']!='A' or not n['start']+tempo*.56<time<n['end']-tempo*.54:continue
                p=n['midi']-32
                amp=z['power'][max(0,q-9):q+10,p,:5]
                if len(amp)<15:continue
                db=20*np.log10(amp+1.e-4)
                pre=db[:5].mean(0)
                post=db[-5:].mean(0)
                delta=np.mean(np.abs(pre-post))
                dip=np.mean(np.minimum(pre,post)-np.percentile(db[5:-5],18,axis=0))
                attack=z['attack'][q-3:q+4,p].max()
                seen=float(z['score'][q-5:q+6,p].mean())
                if route=='voice' and not (delta>4.5 or attack>.45 or dip>1.0):continue
                if route=='same' and not (reattacked>=2 or delta>4.5 or attack>.45 or dip>1.0):continue
                if route=='soft' and not (reattacked>=count*.7 or delta>3.8 or dip>-.15):continue
                if seen<.24:continue
                if 'low' in route and any(m['part']=='A' and m['start']<t<m['end'] and m['midi']<n['midi'] for m in out):continue
                out.remove(n);out.extend([dict(n,end=time),dict(n,start=time)])
                trace.append(dict(time=time,midi=n['midi'],motion=count,repeat=reattacked,contrast=round(float(delta),3),change=round(float(dip),3)))
    return sorted(out,key=lambda n:n['start']),trace
if __name__=='__main__':
    import middle_w
    z=load();entry=read('upper_i_trace')['repetitions'];ticks=z['beats']
    for label,inp in [('div','legato_natural_full'),('lo','legato_elastic_strict')]:
        notes,d=middle_w.infer(read(inp),W,'divisi');write(label+'_base',notes)
        for kind in ('shared','same','pure','voice','low','soft','repeat','unanimous'):
            out,trace=cooperate(notes,entry,ticks,z,kind)
            write(label+'_'+kind,out)
            if kind=='shared' and label=='div':print(' '.join('%2d@%.2f %s/%s'%(r['midi'],r['time'],r['repeat'],r['motion']) for r in trace))
