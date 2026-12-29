import json
from pathlib import Path
w=Path(__file__).parent
load=lambda name:json.loads((w/(name+'.json')).read_text())
base=load('combine_v3')
all_notes=load('repeats_d')+[n for n in load('dense_e') if n not in base]
(w/'combined.json').write_text(json.dumps(sorted(all_notes,key=lambda n:n['start'])))
