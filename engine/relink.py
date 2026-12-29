"""Audio-only postprocessing. Input time units are seconds."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d

base=Path(__file__).parent
notes=[n for n in json.loads((base/'blind.json').read_text()) if n['keep']]
rate,w=wavfile.read(base/'choir.wav')
audio=resample_poly(w.mean(axis=1).astype('f'),12000,rate)
frames=np.lib.stride_tricks.sliding_window_view(np.pad(audio,720),1440)[::240]
spec=np.empty((len(frames),850),'f')
for i in range(0,len(frames),256):
    spec[i:i+256]=np.abs(np.fft.rfft(frames[i:i+256]*np.hanning(1440).astype('f'),4096)[:,:850])
def bands(m):
    hz=440*2**((m-69)/12)
    return np.stack([spec[:,round((f-max(5,.022*f))*4096/12000):round((f+max(5,.022*f))*4096/12000)+1].max(1)
                     for f in np.arange(1,8)*hz if f<2350],axis=1)
power={m:gaussian_filter1d(bands(m),1,axis=0) for m in range(34,87)}
def idx(t):return round(50*t)
def split(a,b):
    gap=b['start']-a['end']
    if gap<-.08:return False
    if gap>.34:return True
    v=power[a['midi']]
    l,r=idx(a['end']),idx(b['start'])
    pre=np.median(v[max(0,l-9):l-2],axis=0)+1
    post=np.median(v[r+2:r+9],axis=0)+1
    level=np.sqrt(pre*post)
    weight=level**.65
    trajectory=np.average(v[max(0,l-3):r+4]/level,axis=1,weights=weight)
    dip=trajectory.min()
    change=1-np.dot(pre,post)/np.linalg.norm(pre)/np.linalg.norm(post)
    return dip<.38 or (dip<.62 and change>.19) or (gap>.12 and dip<.67) or (gap>.22 and dip<.88)
joined=[]
for n in sorted(notes,key=lambda n:(n['midi'],n['start'])):
    if joined and joined[-1]['midi']==n['midi'] and not split(joined[-1],n):
        a=joined[-1]
        for k in ['note_score','pitch_score',*'SATB']:
            a[k]=(a[k]*a['weight']+n[k]*(n['end']-n['start']))/(a['weight']+n['end']-n['start'])
        a['weight']+=n['end']-n['start']
        a['end']=max(a['end'],n['end'])
        a['part']=max('SATB',key=a.get)
    else:joined.append(dict(n,weight=n['end']-n['start']))
def duration(a):return a['end']-a['start']
def overlap(a,b):return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
def merit(a):
    m=a['midi']
    sl=slice(idx(a['start'])+1,idx(a['end'])-1)
    h=min(3,power[m+1].shape[1])
    other=np.maximum(power[m-1][sl,:h],power[m+1][sl,:h])
    contrast=np.median(np.log((power[m][sl,:h]+1)/(other+1)))
    return .65*a['note_score']+.35*a['pitch_score']+np.clip(contrast*10,-10,10)+np.clip(10*np.log(duration(a)/.4),-12,9)
accepted=[]
why=Counter()
for n in sorted(joined,key=merit,reverse=True):
    score=merit(n)
    close=sum(overlap(a,n) for a in accepted if abs(a['midi']-n['midi'])==1)/duration(n)
    crowd=sum(overlap(a,n) for a in accepted if a['part']==n['part'])/duration(n)
    if close>.5 and score<78:why['neighbor']+=1
    elif score<43:why['weak']+=1
    elif score<54 and crowd>.55:why['conflict']+=1
    elif duration(n)<.19 and score<58:why['short']+=1
    else:accepted.append(n)
out=[{k:n[k] for k in ['start','end','midi','part']} for n in sorted(accepted,key=lambda n:n['start'])]
assert all(n['start']<n['end'] and n['part'] in 'SATB' and type(n['midi'])==int for n in out)
(base/'reconnect.json').write_text(json.dumps(out,indent=1))
print(len(notes),len(joined),why,len(out),Counter(a['part'] for a in out),sum(map(duration,out)))
