import json,itertools,math
from pathlib import Path
root=Path(__file__).parent
notes=json.loads((root/'pulse_v1.json').read_text())
notes.sort(key=lambda n:n['start'])
parts='SATB'
# Smooth local texture with a switching cost. Octave-related tracks
# receive less weight as evidence of independent melodic activity.
def texture():
    beam=[(0,[])]
    for t in range(int(max(n['end'] for n in notes)*5)+1):
        pitches=[n['midi'] for n in notes if n['start']<=t/5<n['end']]
        if not pitches: costs=[0]*3
        else:
            hi,lo=max(pitches),min(pitches)
            density=len(pitches)
            costs=[min(5,max(0,58-lo)*.75)+max(0,density-2)*2,
                   min(4,max(0,hi-64)*.55)+max(0,density-2)*2,
                   max(0,3-density)*.62 if density>1 else .13]
            if density==2 and hi-lo==12: costs[1]*=.4
            if density==1 and hi>=64: costs[1]+=.25
            if density==2 and lo>=56 and hi>=64: costs[1]+=.55
        beam=[min((c+cost+(9 if path and path[-1]!=k else 0),path+[k]) for c,path in beam) for k,cost in enumerate(costs)]
    return min(beam)[1]
mode=texture()
print([(i/5,k) for i,k in enumerate(mode) if not i or mode[i-1]!=k])
# Assign whole notes jointly. A shared note can occupy adjacent voices.
ranges=[(59,70,81),(53,64,73),(47,59,68),(36,50,61)]
def assign():
    empty=(-1,)*4
    beam={empty:(0,[])}
    for j,n in enumerate(notes):
        t,p,e=n['start'],n['midi'],n['end']
        dur=e-t
        k=mode[min(len(mode)-1,round((t+e)*2.5))]
        expected=([0,1],[2,3],[0,1,2,3])[k]
        options=[]
        for group in [(a,) for a in range(4)]+[(a,a+1) for a in range(3)]:
            base=0
            for a in group:
                low,mid,high=ranges[a]
                base+=(.013*(p-mid)**2+.25*max(0,low-p,p-high)**2)*min(dur,2)
                if a not in expected:base+=3*min(dur,1.4)
                if parts[a]!=n['part']:base+=.28
            if len(group)>1:
                base+=.52+dur*(.38 if k==2 else .06)
                if not all(a in expected for a in group):continue
            options.append((group,base))
        new={}
        for state,(old,path) in beam.items():
            active=[(a,notes[q]['midi']) for a,q in enumerate(state) if q>=0 and notes[q]['end']>t+.001]
            for group,base in options:
                if any(a in group for a,m in active):continue
                cost=old+base
                ns=list(state)
                for a in group:
                    for b,m in active:
                        if (a-b)*(p-m)>0:cost+=4+.5*abs(p-m)
                    q=state[a]
                    if q>=0:
                        prev=notes[q]
                        gap=t-prev['end']
                        step=abs(p-prev['midi'])
                        cost+=math.exp(-gap/1.4)*(.15*step+.14*max(0,step-4)-1.45)
                    ns[a]=j
                for a in expected:
                    if a not in group and not any(a==b for b,m in active):
                        cost+=min(dur,1.5)*(.27 if k==2 else 1.28)
                ns=tuple(ns)
                if ns not in new or cost<new[ns][0]:new[ns]=(cost,path+[group])
        beam=dict(sorted(new.items(),key=lambda x:x[1][0])[:180])
        assert beam,j
    return min(beam.values())[1]
path=assign()
out=[dict(start=n['start'],end=n['end'],midi=n['midi'],part=parts[a]) for n,g in zip(notes,path) for a in g]
for a in parts:
    line=[n for n in out if n['part']==a]
    assert all(n['end']<=m['start']+.001 for n,m in zip(line,line[1:]))
    print(a,len(line),round(sum(n['end']-n['start'] for n in line),1))
print(len(out),'events',sum(n['part'] not in [parts[a] for a in g] for n,g in zip(notes,path)),'reassigned')
(root/'identity_a.json').write_text(json.dumps(out,indent=2))
