"""Process the recordings in one directory into independent, immutable-by-default runs."""
from pathlib import Path
import argparse,sys,csv
import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',type=Path,help='Folder of local media, no subdirectories')
    p.add_argument('results',type=Path,help='New output folder')
    p.add_argument('--no-view',action='store_true',help='Inference and diagnostics only')
    p.add_argument('--cache',action='store_true')
    a=p.parse_args()
    files=sorted((f for f in a.recordings.iterdir() if f.is_file() and f.suffix.lower() in run.TYPES),key=lambda f:(f.name.casefold(),f.name))
    if not len(files):p.error('No supported recordings in that directory.')
    a.results.mkdir(parents=True,exist_ok=False)
    failed=0
    with (a.results/'index.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(['run','recording','status','events','frozen_sha256','error'])
        for i,f in enumerate(files,1):
            here=a.results/f'run_{i:03d}'
            try:
                m=run.run(f,here,a.cache,not a.no_view)
                row=['ok',m['events'][m['recommended']],m['predictions_sha256'],'']
            except Exception as e:
                failed+=1
                row=['failed','','',str(e)]
                print('Failed',f.name,e,file=sys.stderr)
            safe=f.name if f.name[:1] not in '=+-@' else "'"+f.name
            w.writerow([here.name,safe,*row]);stream.flush()
    print(len(files)-failed,'finished,',failed,'failed, see',a.results/'index.csv')
    if failed:raise SystemExit(1)
if __name__=='__main__':main()