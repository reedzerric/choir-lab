"""Combine compatible proposals, based only on measured acoustic evidence."""
import numpy as np
from resolve import W,read,write
from fusion import join
from reprise_n import refine
from harmony import load
from backing import model,apply
from parallel import estimate
from echo_vowels import articulate
from echo_chords import synchronous
from lateral_u import infer
from choir_paths import process
from tonality import guard
from voicing import passes

def repair(base):
    return refine(base,read('upper_i_trace')['template'],read('attacks_k'),np.load(W/'pulse.npy'),True)

def compatible(base,edits):
    out=list(base)
    for edit in edits:
        if all(n in out for n in edit['removed']):
            merged=sorted([n for n in out if n not in edit['removed']]+edit['added'],key=lambda n:n['start'])
            if all(not any(m is not n and m['part']==n['part'] and m['midi']==n['midi'] and m['start']<n['end'] and n['start']<m['end'] for m in merged) for n in edit['added']):out=merged
    return out

def perform():
    low=read('tenor_m')
    base=repair(join(read('upper_i'),low))
    echo=repair(join(read('imitator_l'),low))
    write('phrase_tracking',base)
    write('echoes',echo)
    z=load()
    G=model(echo,z)
    chords=apply(echo,G,'sound')
    write('chord_changes',chords)
    write('backing_sound',chords)
    conservative=repair(compatible(read('chorus_r'),read('spatial_q_trace')['edits']))
    write('restored_s',conservative)
    g=model(conservative,z)
    motion,lines=estimate(apply(conservative,g,'sound'),z,'joint','distinct')
    write('contour_sound_s',motion)
    tails=read('chorus_r_trace').get('tails',[])
    tpl=read('upper_i_trace')['template']
    repeated,repeats=articulate(motion,z,tails,tpl,'slow')
    write('sy_slow',repeated)
    joint=repeated
    rhythm=[]
    for tail in tails:
        joint,info=synchronous(joint,z,tail,tpl,g,'pairs')
        rhythm.append(info)
    write('rhy_pairs',joint)
    if read('upper_i_trace')['repetitions']:
        fork,branch=infer(joint)
    else:fork,branch=joint,{'phrases':[]}
    write('fork',fork)
    out,diagnostics=process(fork,motion,z,tails,tpl,g)
    decision=diagnostics['route']
    write('decisions',dict(**diagnostics,lower_chords=rhythm))
    out,diagnostics['voices']=passes(out,tails,tpl,z,diagnostics)
    out,diagnostics['acoustic_gate']=guard(out,W/'choir.wav',z)
    write('refined',out)
    write('decisions',dict(**diagnostics,cycle_pulses=int(g['k']),periodicity=float(g['strength']),
                           repeating_vowels=repeats,lower_chords=rhythm,forks=branch,other_lines=lines))
    print('Pulse group length',g['k'],'strength',g['strength'],'mode',decision['mode'],'events',len(out))
if __name__=='__main__':perform()
