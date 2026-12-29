"""Waveform-only routing for metrically accompanied ensembles and soloists.
No recording names, score readers, lyric files, or reference clocks are used.
"""
import numpy as np
from resolve import W,read,write
from pathlib import Path
# Global settings. No parameter depends on a recording's filename or clock.
STEREO={"rhythm":{"start":0.7,"link":0.125,"individual":0.22,"attack":0.41},"phrases":{"strength":0.05,"individual":0.07,"acoustic":0.37,"direction":0.27},"blend":{"weight":0.45,"trust":0.11,"part":0.17,"tempo":0.4},"chord":{"motion":1.72,"threshold":0.39,"rigidity":0.113,"unison":0.09,"share_bias":0.04}}
WIDE={"rhythm":{"start":0.61,"attack":0.22,"link":0.12},"phrases":{"strength":0.07,"individual":0,"acoustic":0.25,"direction":0.15}}
MONO={"blend":{"weight":0.52,"part":0.11,"tempo":0.27,"source":0.33},"rhythm":{"start":0.67,"individual":0.12,"link":0.14,"attack":0.33},"chord":{"motion":1.59,"complete":0.32,"threshold":0.35,"unison":0.07},"phrases":{"strength":0.15,"individual":0.09,"offset":0.32},"features":{"clock":0.23,"prior":0.21,"noise":0.19,"gate":0.27,"mixture":0.38,"window":0}}

EXTENDED={"chord":{"motion":1.25,"threshold":0.366,"rigidity":0.055,"unison":0.061,"share_bias":0.04,"inertia":0.54},"rhythm":{"start":0.68,"link":0.12,"individual":0.22,"attack":0.33},"blend":{"weight":0.45,"trust":0.11,"part":0.17,"tempo":0.4},"phrases":{"strength":0.05,"individual":0.07,"acoustic":0.37,"direction":0.27}}
OPTIONS={"blend":0.61,"gate":0.57,"span":4,"tail":0.83,"flow":0.5,"caution":0.35,"echo":{"voice":0.51,"pitch":0.44,"shared":0.55,"reject":0.16,"guard":0.32},"renew":0.092,"attention":0.23,"guide":0.028,"coherence":0.1,"pairs":{"distinct":0.3,"change":0.33,"gate":0.06,"several":0.115,"cascade":0.13,"space":0.13,"calm":0.08,"joined":0.06}}

def extended(raw,pulse,net,solo,level):
    import decoder,phrases,scansion
    d,g=decoder.join(raw,pulse,net,**EXTENDED['blend'])
    d,g=phrases.apply(d,raw,g,net,level,pulse,**EXTENDED['phrases'])
    lead=decoder.leader(solo,d['grid'])
    choir,cut,r=scansion.estimate(raw,level,net,solo,d,g,lead,decoder,EXTENDED,**OPTIONS)
    main=decoder.join_notes(choir,cut,d['grid'])
    return sorted(main+solo,key=lambda n:n['start']),dict(summary=dict(choir=len(main),solo=len(solo)),
        lead=lead.tolist(),choir=choir.tolist(),grid=np.round(d['grid'],5).tolist(),choir_split=np.round(r,3).tolist())

def single_channel(folder,notes,src,report):
    import pulse_ag
    if src['rigidity']<.49:
        return notes,dict(**report,reason='weak evidence of steady accompaniment'),{}
    pulse=pulse_ag.analyze(folder,source=src)
    confidence=float(np.median(pulse['lock'])) if len(pulse['lock']) else 0.
    drum=float(np.mean(pulse['drum']>.50)) if len(pulse['slot']) else 0.
    report['pulse_lock']=round(confidence,5)
    report['percussive_fraction']=round(drum,5)
    if confidence<.37 or drum<.055 or len(pulse['slot'])<24:
        return notes,dict(**report,reason='insufficient independent metrical evidence in mono'),{}
    import chamber,phrasing,collapsed,solomono_au
    model=chamber_on_pitch_grid(folder)
    solo,detail=solomono_au.infer(folder,pulse=pulse,chamber=model)
    net=phrasing.analyze(folder,pulse)
    with np.load(folder/'evidence.npz') as a,np.load(folder/'clarity.npz') as b:
        cur={n:a[n] for n in ('raw','evidence','scale')}
        tone={n:b[n] for n in ('score','attack')}
    inputs=(pulse,model,cur,tone,net)
    choir,_=collapsed.infer(*inputs,solo=False,**MONO)
    out,seq=collapsed.infer(*inputs,solo=solo,**MONO)
    report.update(applied=True,reason='mono mix, stable accompaniment and metrical transients',
                  vocal_grid=seq,solo=detail)
    return out,report,dict(pre_mix=notes,mono_unison=choir)

def chamber_on_pitch_grid(folder):
    """Match both accompaniment routes to the centered pitch frame grid.

    The pitch STFT includes a final centered frame on an exact hop boundary.
    The classifier uses half-open chunks. Repeat only the last classifier
    frame in that case. A discrepancy larger than one frame is a real error.
    """
    import chamber, latent_aj
    with np.load(Path(folder)/'evidence.npz', allow_pickle=False) as evidence:
        frames = len(evidence['shift'])
    return latent_aj._model(chamber.analyze(folder), frames)

def run(folder,notes,info):
    if info['route']['mode']=='separated' or info.get('timing'):
        return notes,dict(applied=False,reason='isolated sonorities or coherent independent imitation'),{}
    import sources_ad
    src=sources_ad.analyze(folder)
    report=dict(applied=False,rigidity=round(float(src['rigidity']),5),
        stationarity=round(float(src['profile']),5),width=round(float(src['stereo']),5))
    if src['profile']<.45:
        return notes,dict(**report,reason='weak stationary accompaniment'),{}
    if src['stereo']<.035:
        return single_channel(folder,notes,src,report)
    import pulse_ag,voices_ae,rhythms_af
    import chamber,latent_aj,transposition_ai,syllable
    inputs=voices_ae.prepare(folder,source=src)
    bank,events,q=[inputs[k] for k in ('bank','events','dictionary')]
    pulse=pulse_ag.analyze(folder,source=src,voice=bank,dictionary=q,rhythm=events)
    lock=float(np.median(pulse['lock'])) if len(pulse['lock']) else 0.
    report['pulse_lock']=round(lock,5)
    if lock<.31 or len(pulse['slot'])<24:
        return notes,dict(**report,reason='weak or insufficient metrical evidence'),{}
    report['applied']=True
    report['reason']='stereo voice field, stable accompaniment and measured pulse'
    alt={}
    alt['pre_mix']=notes
    base=read('integrated')
    raw,desc=voices_ae.infer(base,folder,pulse=pulse,**inputs)
    alt['backing']=raw
    timed,trace=rhythms_af.infer(raw,folder,mode='balanced',rhythm=events)
    alt['articulation']=timed
    model=chamber_on_pitch_grid(folder)
    pools=latent_aj.prepare(folder,**inputs,chamber=model,pulse=pulse)
    obs=latent_aj.observe(**pools)
    measured,desc=latent_aj.infer(base,folder,**pools,observed=obs)
    alt['separated']=measured
    repeat=transposition_ai.analyze(folder,source=src,voice=bank,dictionary=q,pulse=pulse)
    d,g=syllable.evidence(bank,src,pulse,q,model,obs,repeat)
    lead,choir=syllable.vocal_lines(d,g,pulse)
    alt['attacks_dense'],_=syllable.assemble(lead,choir,d,pulse)
    old,seq=syllable.assemble(lead,choir,d,pulse,cut=.67,couple=.09)
    alt['pulse_only']=old
    import phrasing,decoder,solo_ao,streams
    solo,direct=solo_ao.infer(folder,pulse=pulse)
    alt['contours']=sorted([n for n in old if n['part']!='V']+solo,key=lambda n:n['start'])
    net,symmetric=phrasing.paired(folder,pulse)
    level=streams.analyze(folder,pulse['grid'])
    alt['grid_recall'],_=decoder.decode(d,g,net,pulse,solo,level=level,**WIDE)
    alt['early44'],_=decoder.decode(d,g,net,pulse,solo,level=level,**STEREO)
    initial,seq=extended(d,g,symmetric,solo,level)
    alt['intervals']=initial
    import timing_ax
    out,report['phase_adjustment']=timing_ax.adjust(initial,folder,'diction')
    report['solo']=direct
    report['vocal_grid']=seq
    report['recurring_sections']=np.round(repeat['paths'],5).tolist()
    report['texture']=desc
    report['notes']=voices_ae.notes_evidence(out,pulse=pulse,**inputs)
    return out,report,alt
def main():
    info=read('decisions');old=read('refined')
    output,report,alt=run(W,old,info)
    info['accompaniment_model']=report
    if alt:
        for name,n in alt.items():write(name,n)
        write('refined',output)
        write('layers',list(alt))
    write('decisions',info)
    print('Accompaniment evidence:',report['reason'],'final events:',len(output),flush=True)
if __name__=='__main__':main()
