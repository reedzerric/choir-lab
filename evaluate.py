"""Score a frozen run against independent performance-time labels supplied after inference.

Reference CSV columns: part,midi,start,end in seconds, one row per section attack.
Pitch-only is a separate diagnostic. It still counts two simultaneous equal
pitches written in different sections as two reference events.
"""
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from verify import inspect,require,sha
PARTS=('S','S2','A','T','B','V')

def load_reference(path,duration):
    result=[]
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        require(set(('part','midi','start','end'))<=set(reader.fieldnames or []),'Need CSV columns part,midi,start,end')
        for i,row in enumerate(reader,2):
            v=row['part'].strip();m=int(row['midi']);a=float(row['start']);b=float(row['end'])
            require(v in PARTS and 0<=m<=127 and math.isfinite(a+b) and 0<=a<b<=duration+.001,f'Bad reference row {i}')
            result.append(dict(part=v,midi=m,start=a,end=b))
    require(bool(result),'No reference events')
    require(len(set((r['part'],r['midi'],r['start']) for r in result))==len(result),'Duplicate attacks in the same section. Use one row per distinct section and pitch.')
    return result

def match(ref,pred,part=True,strict=True):
    groups=defaultdict(lambda:[[],[]])
    for k,rows in enumerate([ref,pred]):
        for i,n in enumerate(rows):
            groups[(n['midi'],n['part'] if part else None)][k].append(i)
    pairs=[]
    for a,b in groups.values():
        if not a or not b:continue
        def times(rows,ids):return np.array([[rows[j]['start'],rows[j]['end']] for j in ids])
        r=times(ref,a)[:,None];s=times(pred,b)[None]
        intersection=np.minimum(r[:,:,1],s[:,:,1])-np.maximum(r[:,:,0],s[:,:,0])
        delta=np.abs(r[:,:,0]-s[:,:,0])
        if strict:
            good=(delta<=.1000001)&(intersection>=(r[:,:,1]-r[:,:,0])*.5-1e-8)
        else:good=(delta<=.0500001)&(np.abs(r[:,:,1]-s[:,:,1])<=np.maximum(.05,.2*(r[:,:,1]-r[:,:,0]))+1e-7)
        # First maximize cardinality. Tie-break using onset difference.
        cost=np.where(good,-1.+delta/(1+len(a)),0.)
        ai,bi=linear_sum_assignment(cost)
        pairs.extend((a[i],b[j]) for i,j in zip(ai,bi) if good[i,j])
    return sorted(pairs)

def scores(n,m,hits):
    return dict(reference=n,detected=m,correct=hits,missed=n-hits,false_positive=m-hits,
                precision=round(100*hits/m,3) if m else None,recall=round(100*hits/n,3) if n else None,
                F1=round(200*hits/(n+m),3) if n+m else None)
def evaluate(ref,notes):
    matched=match(ref,notes)
    count=Counter(ref[i]['part'] for i,j in matched)
    a=Counter(r['part'] for r in ref);b=Counter(r['part'] for r in notes)
    times=np.array([(r['start']+r['end'])*.5 for r in ref])
    dense=np.zeros(len(ref),int)
    for m in sorted(set(r['midi'] for r in ref)):
        held=np.zeros(len(ref),bool)
        for n in ref:
            if n['midi']==m:held|=(times>=n['start'])&(times<n['end'])
        dense+=held
    dense=dense>=4
    data=dict(strict=scores(len(ref),len(notes),len(matched)),
              strict_by_part={p:scores(a[p],b[p],count[p]) for p in PARTS},
              strict_pitch_only=scores(len(ref),len(notes),len(match(ref,notes,False))),
              attack_and_release=scores(len(ref),len(notes),len(match(ref,notes,True,False))),
              dense_correct=sum(1 for i,j in matched if dense[i]),dense_reference=int(sum(dense)))
    return data,matched
def evaluate_folder(folder,reference):
    manifest,predictions=inspect(folder)
    ref=load_reference(reference,manifest['audio']['duration'])
    result=dict(reference_sha256=sha(reference),predictions_sha256=manifest['predictions_sha256'],
        strict='Same staff and pitch, onset within 100 ms, overlap at least half the reference note. One-to-one assignment.',
        attack_and_release='Same staff and pitch. Onset within 50 ms. Release within 50 ms or 20% of the reference length, whichever is larger.',
        dense='Four or more different written pitches at the reference midpoint.',
        methods={})
    comparison = {"reference": ref, "methods": {}}
    for name,notes in predictions.items():
        info,pairs=evaluate(ref,notes)
        result['methods'][name]=info
        comparison['methods'][name] = dict(pairs=pairs, **info['strict'])
        print(name,'strict F1',info['strict']['F1'],'dense',info['dense_correct'],'/',info['dense_reference'])
        if name==manifest['recommended']:
            found=dict(pairs);marked=set(found.values())
            with (folder/'audit_notes.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f)
                w.writerow(['status','reference_row','detection_row','part','midi','reference_start','reference_end','detected_start','detected_end'])
                for i,n in enumerate(ref):
                    j=found.get(i);h=notes[j] if j is not None else {}
                    w.writerow(['matched' if h else 'missed',i+2,j+2 if h else '',n['part'],n['midi'],n['start'],n['end'],h.get('start',''),h.get('end','')])
                for j,h in enumerate(notes):
                    if j not in marked:w.writerow(['false_positive','',j+2,h['part'],h['midi'],'','',h['start'],h['end']])
    (folder/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    page = folder / 'Review.html'
    if page.is_file():
        from render import pack
        html = page.read_text(encoding='utf-8')
        if '/*CHOIR_AUDIT*/' in html and manifest['predictions_sha256'][:16] in html:
            payload = 'data.audit=' + pack(comparison) + ';'
            html = html.replace('/*CHOIR_AUDIT*/', payload, 1)
            (folder / 'Compare.html').write_text(html, encoding='utf-8')
            print('Interactive comparison', folder / 'Compare.html')
        else:
            print('Saved audit files. The existing review page does not support this comparison.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('reference',type=Path)
    a=p.parse_args()
    try:evaluate_folder(a.run,a.reference)
    except (ValueError,KeyError,FileNotFoundError) as e:raise SystemExit('Scoring stopped. '+str(e))