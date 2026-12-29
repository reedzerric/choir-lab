"""Time- and pitch-resolved diagnostic features. Never used as correction labels."""
import json,csv
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from pathlib import Path
FREQ=25
def acoustic(root):
    root=Path(root)
    with np.load(root/'clarity.npz') as data:
        amp,raw,pan,tune,att,level=[data[k].astype('f') for k in ('power','score','pan','tune','attack','F')]
    if (root/'original.wav').is_file():pan=-pan  # restore actual right minus left balance
    with np.load(root/'evidence.npz') as q:
        drift=q['shift']
        presence=q['raw']
    N=amp.shape[0]
    # Centroid of the first nine harmonic bands, in multiples of the fundamental.
    # Timbre is a scalar projection of the pitch-normalized spectral envelope.
    # Neither measurement is a unique voice identity.
    energy=amp**1.46
    center=np.sum(energy*np.arange(1,10),2)/(np.sum(energy,2)+1.e-9)
    gain=amp.sum(2)
    rel=amp/(gain[:,:,None]+.0001)
    env=np.log1p(32*rel)
    accepted=(raw>.57)&(presence>.34)&(level>.055)
    sample=env[accepted]
    if len(sample)>20:
        mean=sample.mean(0)
        values,vecs=np.linalg.eigh(np.cov(sample.T))
        component=vecs[:,-1];component*=np.sign(component[np.argmax(abs(component))]) or 1.
        projection=(env-mean)@component
        lim=np.percentile(projection[accepted],[2,98])
        timbre=(projection-lim[0])/max(.08,lim[1]-lim[0])
    else:timbre=np.zeros_like(center)
    # Estimate periodic frequency variation, excluding slow drift and nearby
    # different notes. Need enough ongoing direct energy and several cycles.
    support=uniform_filter1d(accepted.astype('f'),21,axis=0)
    fluct=tune-gaussian_filter1d(tune,2.6,axis=0)
    win=np.hanning(25).astype('f')
    parts=np.lib.stride_tricks.sliding_window_view(np.pad(fluct,((12,12),(0,0))),25,axis=0)
    spec=np.abs(np.fft.rfft(parts*win,n=64,axis=2))
    f=np.fft.rfftfreq(64,1/FREQ)
    h=(f>3.)&(f<9.)
    strong=spec[:,:,h].max(2)
    strength=strong/(np.mean(spec[:,:,f>1.7],axis=2)+.0001)
    rate=f[h][spec[:,:,h].argmax(2)]
    vibrato=np.where((support>.70)&(strength>2.)&(strong>.24),rate,0.)
    present=(raw>.23)&(level>.009)
    grid=np.stack([np.where(present,np.clip(timbre,0,1),-1.),np.where(present,np.clip(center,1.,9.),0.),
                   np.where(present,np.clip(pan,-1,1),-2.),vibrato,raw,att,level],2)
    return grid,drift

def describe(notes,grid,drift):
    events=[]
    N=len(grid)
    for i,n in enumerate(notes):
        v,m,a,b=(n[k] for k in ['part','midi','start','end'])
        a0=int(np.clip(round(a*FREQ),0,N-1));b0=min(N,max(a0+1,round(b*FREQ)))
        s=slice(a0,b0);X=grid[s,int(np.clip(m-32,0,52))]
        l,r=min(b,a+.16),max(a,b-.08)
        attack=float(grid[max(0,a0-3):a0+4,int(np.clip(m-32,0,52)),5].max())
        evidence=float(np.mean(X[:,4]))
        def valid(j,t):
            u=X[:,j][X[:,j]>t]
            if len(u):return round(float(np.median(u)),3)
            return None
        timbre,centroid,pan,vib=valid(0,-.5),valid(1,.5),valid(2,-1.5),valid(3,1.)
        delta=float(np.mean(drift[s]))
        overlap=[r for r in notes if r is not n and min(r['end'],b)-max(r['start'],a)>.27*(b-a)]
        sharing=any(r['midi']==m and r['part']!=v for r in overlap)
        octave=any(r['midi']==m-12 for r in overlap)
        # This ranks audit priority. It is not a probability of correctness.
        flags=[]
        if evidence<.38:flags.append('weak pitch')
        if sharing:flags.append('shared pitch')
        if octave:flags.append('upper octave')
        if b-a<.24:flags.append('brief')
        if attack<.17:flags.append('soft onset')
        review=min(100,round(53*(1-evidence)+12*(1-attack)+21*sharing+11*octave+14*(b-a<.24)))
        events.append(dict(id=i+1,part=v,midi=m,start=a,end=b,
            pitch_support=round(evidence,3),attack_support=round(attack,3),timbre=timbre,
            harmonic_centroid=centroid,stereo_balance=pan,vibrato_candidate_hz=vib,tuning_cents=round(100*delta,1),
            review_priority=review,flags=', '.join(flags)))
    return events

def generate(root,dest,prediction):
    grid,drift=acoustic(root)
    folder=Path(dest)
    rows=describe(prediction,grid,drift)
    fields=('id','part','midi','start','end','pitch_support','attack_support','timbre','harmonic_centroid','stereo_balance','vibrato_candidate_hz','tuning_cents','review_priority','flags')
    with (folder/'review.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # Sparse, 80 ms acoustic samples from the recording. No staff labels.
    keep=grid[::2]
    frames=[]
    for layer in keep:
        pitches={}
        for i in np.flatnonzero(layer[:,0]>=0):
            c,d,p,v=layer[i,:4]
            pitches[str(int(i+32))]=[round(float(c*100)),round(float(d*100)),round(float(p*100)),round(float(v*100))]
        frames.append(pitches)
    (folder/'features.json').write_text(json.dumps(dict(step=.08,frames=frames),separators=(',',':')))
    return rows
if __name__=='__main__':
    import sys
    d=Path(sys.argv[1]);src=d/'cache'
    if len(sys.argv)>2:src=Path(sys.argv[2])
    data=json.loads((d/'predictions.json').read_text())
    print('Features',len(generate(src,d,list(data.values())[-1])))