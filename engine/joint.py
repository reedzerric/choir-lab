"""Blind cross-pass: arranger revisits the union of two audio analyses."""
from arranger import arrange
import json,numpy as np
from pathlib import Path
w=Path(__file__).parent
def read(name):return json.loads((w/(name+'.json')).read_text())
a=read('attacks');b=read('reconnect');original=read('blind')
def overlap(x,y):return max(0,min(x['end'],y['end'])-max(x['start'],y['start']))
pool=[]
for idx,x in enumerate(a+b):
 length=x['end']-x['start']
 evidence=[(n,overlap(n,x)) for n in original if n['midi']==x['midi'] and overlap(n,x)]
 other=b if idx<len(a) else a
 fraction=min(1,sum(overlap(n,x) for n in other if n['midi']==x['midi'])/length)
 def avg(key,default):
  return sum((n[key] if n[key]!=None else default)*d for n,d in evidence)/sum(d for n,d in evidence) if evidence else default
 weights={p:.55*avg(p,25)+45*(p==x['part']) for p in 'SATB'}
 note={**x,**weights,'part_score':max(weights.values()),'keep':True,'independence':avg('independence',65),'path':idx,'pitch_score':avg('pitch_score',83),'note_score':avg('note_score',59)+14*fraction+(6 if idx<len(a) else -9)}
 # A sustained alternative must not overwhelm a series of independent attacks.
 if idx>=len(a) and fraction>.6:continue
 pool.append(note)
out=arrange(pool)
(w/'joint.json').write_text(json.dumps(out))
print(len(pool),len(out))
