"""Local, score-independent review bundle. Inputs are already frozen."""
from pathlib import Path
import html,sys,json,shutil,hashlib,os
import numpy as np
ROOT=Path(__file__).resolve().parent
def pack(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
def pulse_map(folder):
    """Keep only waveform-derived timing landmarks. The browser fits the notation."""
    folder=Path(folder)
    def read(name):
        try:
            return json.loads((folder/name).read_text(encoding='utf-8'))
        except (OSError, UnicodeError, ValueError):
            return None
    def field(obj,*keys):
        for key in keys:
            if not isinstance(obj,dict):return None
            obj=obj.get(key)
        return obj
    decisions=read('decisions.json')
    candidates=[('vocal grid',4,field(decisions,'accompaniment_model','vocal_grid','grid')),
                ('refined pulse',1,field(decisions,'voices','timing','pulse_times_s')),
                ('pulse',1,read('pulse.json'))]
    for label,steps,array in candidates:
        if not isinstance(array,list) or len(array)<2:continue
        try:
            p=np.asarray(array,dtype=float)
        except (ValueError,TypeError,OverflowError):
            continue
        if p.ndim!=1 or not np.all(np.isfinite(p)):continue
        gaps=np.diff(p)
        if np.min(gaps)<=0 or not .15<np.median(gaps)*steps<4:continue
        return dict(label=label,steps=steps,times=p.tolist())
    return None

def compose_player(dest,meta,prediction,review,features):
    """One offline page, including notation and a copy of the timing map."""
    view=(ROOT/'player.html').read_text(encoding='utf-8')
    view=view.replace('/*AUDIT_UI*/',(ROOT/'audit.js').read_text(encoding='utf-8'),1)
    # Escape all JSON at the script boundary, including the original filename.
    payload='const data='+pack(dict(meta=meta,prediction=prediction,review=review,
                                   features=features,pulse=pulse_map(dest)))+';'
    return view.replace('/*CHOIR_DATA*/',payload)

def render(dest,root,manifest,prediction):
    from focus import focus
    from measure import generate
    print('Creating review player and section filters...',flush=True)
    root=Path(root);dest=Path(dest)
    src=root/('original.wav' if manifest.get('channel_order')=='RL' else 'choir.wav')
    recommended=manifest['recommended']
    if hashlib.sha256((dest/'predictions.json').read_bytes()).hexdigest()!=manifest['predictions_sha256']:
        raise RuntimeError('Predictions have changed since analysis.')
    rows=prediction[recommended]
    shutil.copyfile(src,dest/'Source.wav')
    with np.load(root/'evidence.npz') as data:drift=data['shift']
    mix=focus(src,rows,drift,dest/'focus')
    review=generate(root,dest,rows)
    import triage
    review=triage.generate(dest,prediction,recommended,review)
    features=json.loads((dest/'features.json').read_text())
    meta=dict(duration=manifest['audio']['duration'],title=manifest['recording'],sourcehash=manifest['input_sha256'][:14],
              digest=manifest['predictions_sha256'][:16],recommended=recommended,
              descriptions=manifest.get('methods',{}),sections=mix['sections'])
    view=compose_player(dest,meta,prediction,review,features)
    (dest/'Review.html').write_text(view,encoding='utf-8')
if __name__=='__main__':
    d=Path(sys.argv[1])
    render(d,d/'cache',json.loads((d/'manifest.json').read_text(encoding='utf-8')),json.loads((d/'predictions.json').read_text(encoding='utf-8')))
