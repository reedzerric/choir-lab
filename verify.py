"""Check a saved run against its freeze, this engine, or a second analysis."""
from pathlib import Path
import argparse,csv,hashlib,json,math

def sha(path):
    with Path(path).open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def require(ok,reason):
    if not ok:raise ValueError(reason)

def inspect(folder,code=False,media=None):
    folder=Path(folder)
    m=read(folder/'manifest.json')
    require(m['predictions_sha256']==sha(folder/'predictions.json'),'Predictions changed after the freeze')
    p=read(folder/'predictions.json')
    require(m['recommended'] in p,'Missing recommended pass')
    require(list(p)==list(m['events'])==list(m['methods']),'Run labels or order changed')
    for name,notes in p.items():
        require(len(notes)==m['events'][name],name+' event count differs')
        for i,n in enumerate(notes,1):
            a,b=n['start'],n['end']
            require(math.isfinite(a+b) and 0<=a<b<=m['audio']['duration']+.00001 and
                    n['part'] in ('S','S2','A','T','B','V') and isinstance(n['midi'],int) and 0<=n['midi']<=127,
                    f'{name} row {i} is invalid')
        if name==m['recommended']:
            with (folder/'refined.csv').open(encoding='utf-8-sig',newline='') as f:
                rows=[dict(part=q['part'],midi=int(q['midi']),start=float(q['start']),end=float(q['end'])) for q in csv.DictReader(f)]
            require(rows==notes,'refined.csv differs from the frozen recommendation')
    if (folder/'Source.wav').exists():require(sha(folder/'Source.wav')==m['analysis_wav_sha256'],'Source audio changed')
    if (folder/'cache'/'choir.wav').is_file() and 'canonical_wav_sha256' in m:
        require(sha(folder/'cache'/'choir.wav')==m['canonical_wav_sha256'],'Analysis microphone order or audio changed')
    if media is not None:require(sha(media)==m['input_sha256'],'Different source recording')
    if code:
        root=Path(__file__).resolve().parent
        for label,expected in m['code'].items():
            require(Path(label).name==label,'Bad filename in manifest')
            path=root/label if label=='run.py' else root/'engine'/label
            require(sha(path)==expected,'Different analysis file: '+label)
    for f,h in m.get('exports',{}).items():
        require(Path(f).name==f and sha(folder/f)==h,'Different export: '+f)
    return m,p

def compare(folder,second,code=True,source=None):
    m,p=inspect(folder,code,source)
    print('Valid frozen run',m['predictions_sha256'])
    print(m['recommended'],m['events'][m['recommended']],'events')
    if second:
        n,q=inspect(second,code)
        require(n['analysis_wav_sha256']==m['analysis_wav_sha256'],'The decoded waveforms differ')
        require(n['code']==m['code'],'Analysis files differ')
        require(m['predictions_sha256']==n['predictions_sha256'],'Frozen outputs differ for the same waveform')
        print('Identical decoded waveform, engine files and predictions for every pass.')
        if m.get('exports') and n.get('exports'):
            require(m['exports']==n['exports'],'CSV, pulse or decision exports differ')
            print('Identical per-pass CSV files and diagnostic traces.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('second',nargs='?',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--skip-code',action='store_true',help='Check an archived freeze without requiring the current engine version')
    a=p.parse_args()
    try:compare(a.run,a.second,not a.skip_code,a.source)
    except (KeyError,ValueError,TypeError,OSError) as e:raise SystemExit('Verification failed. '+str(e))
