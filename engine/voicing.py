"""Additional music-aware hypotheses. All decisions upstream of the freeze
depend on the current waveform, its pulse hypotheses and local acoustic features.
"""
import numpy as np
from resolve import read,write,W
import canon_z,baritone_aa,coupled_z,decay,resync,counter_ac
import pulse_v as pt
import clock_ar

def timed(notes,z):
    if not notes or len(z['beats'])<4:return notes,{}
    ctx=resync.describe(notes,W,z['beats'],z,frac=.55)
    positions,fit=resync.costs(ctx,(0,1,0,0),off=23)
    ticks=resync.tempo(positions,fit,ctx['h'],.66,elastic=.06)
    result=resync.polish(notes,ctx,ticks,True)
    report=pt._report(notes,result,ctx['o'],ticks,'rendered harmony')
    report.update(phase_ms=round(1000*ctx['phase'],1),pulse_times_s=[round(float(t),4) for t in ticks])
    return result,report

def passes(original,tails,tpl,z,diag):
    write('timing',original)
    if not diag.get('timing'):
        for key in ('inner','held','attacked','single_clock'):write(key,original)
        return original,{}
    notes=read('legato')
    changes={}
    n,changes['canon']=canon_z.infer(notes,W)
    n,changes['lower']=baritone_aa.infer(n,W,shared=False)
    n,changes['cadence']=decay.relax(n,z,tails,tpl,1.65,duet=True)
    write('inner',n)
    held=n
    if tails:
        held,_=coupled_z.infer(n,W,seam=True,chords=True,syllables=False,octave=True,seam_syllables=True)
    held,_=timed(held,z)
    write('held',held)
    n,changes['inner_movement']=counter_ac.infer(n,W)
    if tails:
        n,changes['joint']=coupled_z.infer(n,W,seam=True,chords=True,syllables=False,octave=True,
                                          seam_repeats='consensus',repeats=True)
    write('attacked',n)
    spectral,changes['timing']=timed(n,z)
    write('single_clock',spectral)
    vocal,changes['vocal_clock']=clock_ar.adjust(n,W,'arc')
    # Two independent acoustic landmarks on the same ordered notes.
    # Convex combination preserves all ordering and shared staff boundaries.
    if any((a['midi'],a['part'])!=(b['midi'],b['part']) for a,b in zip(spectral,vocal)) or len(vocal)!=len(spectral):
        raise ValueError('Timing solver changed note identities')
    out=[{**a,**{k:round((a[k]+b[k])*.5,5) for k in ('start','end')}} for a,b in zip(spectral,vocal)]
    return out,changes
