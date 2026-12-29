"""Select upper and lower estimates, marking simultaneous voice hypotheses."""
from pathlib import Path
import json,numpy as np
from resolve import read,write,W,overlap,segment
def bytime(x):return x['start']
def join(upper,lower):
    out=[dict(n) for n in upper if n['part'] in ('S','S2','A')]
    out.extend(dict(n) for n in lower if n['part'] in ('T','B'))
    out.sort(key=bytime)
    return out
def weld(notes,gap=.08):
    runs=[]
    for n in sorted(notes,key=lambda n:(n['part'],n['midi'],n['start'])):
        if runs and runs[-1]['part']==n['part'] and runs[-1]['midi']==n['midi'] and n['start']<=runs[-1]['end']+gap:
            runs[-1]['end']=max(runs[-1]['end'],n['end'])
        else:runs.append(dict(n))
    return sorted(runs,key=bytime)
def syllables(notes,markers):
    result=[]
    for n in weld(notes):
        cuts=[x['start'] for x in markers if n['start']+.31<x['start']<n['end']-.31 and x['midi']==n['midi'] and x['part']==n['part']]
        l=n['start']
        for j in sorted(set(cuts+[n['end']])):
            result.append(dict(n,start=l,end=j));l=j
    return sorted(result,key=bytime)
if __name__=='__main__':
    a=join(read('upper_i'),read('octave_j'))
    write('integrated',a)
    write('merged',syllables(a,read('attacks_k')))
