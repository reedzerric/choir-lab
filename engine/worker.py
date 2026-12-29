"""Run the waveform stages with one interpreter inside the isolated run directory."""
from pathlib import Path
import sys,json,time,runpy,gc
p=Path(__file__).parent
def main(stages):
    for i,stage in enumerate(stages):
        start=time.time()
        print(f'-- {i+1}/{len(stages)} {stage} --',flush=True)
        runpy.run_path(str(p/(stage+'.py')),run_name='__main__')
        if stage=='combined':
            notes=json.loads((p/'combined.json').read_text())
            out=[{k:n[k] for k in ('part','midi','start','end')} for n in notes]
            (p/'combined_v4input.json').write_text(json.dumps(out,separators=(',',':')))
        gc.collect()
        seconds=round(time.time()-start,3)
        print('@elapsed '+stage+' '+str(seconds),flush=True)
if __name__=='__main__':main(sys.argv[1:])
