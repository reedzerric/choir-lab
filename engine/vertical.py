"""Audio-only analysis of isolated sustained sonorities.

A second decoder specifically for music separated by substantial rests. It
declines connected legato material. Low harmonic peaks are considered first.
An octave needs its own partial train or spatial evidence, a loud second
harmonic on its own is not enough. Numbers in flags are not probabilities.
"""
import itertools,math
import numpy as np
from scipy.signal import resample_poly,find_peaks
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,binary_closing
from scipy.io import wavfile
from resolve import read,write,W,spans
D=.01
def bouts(rate,x):
    hop=round(rate*D)
    a=x[:len(x)//hop*hop].reshape(-1,hop,x.shape[1])
    level=np.sqrt(np.mean(a*a,axis=(1,2)))
    y=gaussian_filter1d(level,.8)
    ref=np.percentile(y,87)+1e-7
    near=maximum_filter1d(y,119)
    high=np.maximum(near*.10,ref*.022)
    mask=binary_closing(y>high,structure=np.ones(16),border_value=1)&(y>1.e-8)
    out=[]
    for a,b in spans(mask):
        if b-a<24:continue
        peak=np.quantile(y[a:b],.78)
        # Remove a diffuse tail by finding the last strong release edge.
        lo=max(a+15,b-45);idx=np.arange(lo,min(len(y)-4,b+2))
        if len(idx):
            falling=y[idx-4]-y[idx+3]
            last=idx[falling>.31*peak]
            if len(last):
                j=last[-1]
                if 0<b-j<36 and np.mean(y[j+3:b+3])<.24*peak:
                    b=min(b,j+3)
        out.append((max(0,int(a)-1)*D,min(int(b),len(y))*D))
    return out
def spectrum(x,rate,a,b):
    # Stable central slots avoid attributing the tail of one chord to the next.
    wlen=min(.50,max(.21,(b-a)*.67))
    width=2*round(wlen*rate/2)
    starts=np.arange(round(a*rate),max(round(a*rate)+1,round(b*rate)-width+1),round(rate*.086))
    win=np.hanning(width)
    Y=np.pad(x,((0,width),(0,0)))[starts[:,None]+np.arange(width)]
    size=32768
    Z=rfft(Y*win[None,:,None],n=size,axis=1)
    power=np.abs(Z)**2
    P=np.sqrt(power.sum(2))
    y=np.sqrt((P**2).mean(axis=0))
    N=np.max(y)
    peaks=find_peaks(y,height=N*.0045,distance=3,prominence=N*.0025)[0]
    freq=peaks*rate/size
    keep=(freq>56)&(freq<=5500)
    peaks=peaks[keep];freq=freq[keep];gain=y[peaks]/max(1.e-6,N)
    pan=np.log((power[:,peaks,0].mean(0)+1e-8)/(power[:,peaks,1].mean(0)+1e-8))*4.343
    midi=69+12*np.log2(freq/440)
    est=(gain**1.6)*(freq<1300)
    shift=np.angle(np.sum(est*np.exp(midi*2j*np.pi)))/(2*np.pi)
    return freq,gain,pan,midi,shift,P,N,size
def partials(p,freq,gain,pan,cents=.22):
    H=np.arange(1,18)
    target=H*440*2**((p-69)/12)
    delta=12*np.log2(freq[None,:]/target[:,None])
    cost=gain*np.exp(-.5*(delta/cents)**2)*(np.abs(delta)<.40)
    ids=cost.argmax(1)
    return cost.max(1),pan[ids],ids
def detect(x,sr,a,b,verbose=False):
    freq,gain,pan,midi,shift,P,N,size=spectrum(x,sr,a,b)
    if len(freq)==0:return [],dict(count=0)
    # Peak fitting is restricted to a plausible vocal register.
    idx=np.flatnonzero((gain>.017)&(midi>31.3)&(midi<85.8)&(np.abs(midi-shift-np.rint(midi-shift))<.44))
    unique=[]
    for i in idx[np.argsort(-gain[idx])]:
        m=round(float(midi[i]-shift))
        if m in [j[0] for j in unique] or not 32<=m<=84:continue
        if gain[i]<.13*np.max(gain[np.abs(freq-freq[i])<10]):continue
        if gain[i]<.033:continue
        unique.append((m,int(i)))
    pool=[];trace=[];owners=set()
    for m,i in sorted(unique):
        h,p,k=partials(midi[i],freq,gain,pan)
        owned=[q in owners for q in k]
        available=(h>.008)&~np.array(owned)
        parents=[]
        for n in pool:
            p0=n['peak']
            ratio=freq[i]/freq[p0];h0=round(ratio)
            if 2<=h0<=10 and abs(np.log2(ratio/h0)*12)<.35:
                parents.append((n,h0))
        # Distinct trains of upper partials can identify a true octave even in mono.
        count=int((h[1:10]>.011).sum())
        fresh=int(available[:12].sum())
        odd=int((h[2:10:2]>.01).sum())
        support=min(1.,(count+.35*odd)/4)
        flags=[]
        if not parents:
            keep=bool(fresh>=3 and count>=2 or h[0]>.12 and count>=2 or h[0]>.07 and odd>=1 and count>=1)
            if h[0]<.055 and (fresh<5 or count<4):keep=False
            if count<3 and h[0]<.13:keep=False
        else:
            n0,order=parents[0]
            lower=n0['h']
            low_pan=n0['pan'];odds=lower[2:10:2]
            # Compare the even vs odd rolloff of the lower source and whether
            # several upper partials extend beyond the lower source's rolloff.
            baseline=max(.009,np.mean(odds))
            ratio=(np.mean(h[1:5])+.002)/(baseline+.002)
            spaced=np.count_nonzero(h[5:10]>.012)
            pan_diff=np.sqrt(np.average(np.minimum(16,abs(p[:6]-low_pan[0]))**2,weights=h[:6]**2+.00001))
            excess=(ratio>1.55)+(ratio>2.4)*.6
            keep=bool(order==2 and count>=4 and ((spaced>=2 and ratio>1.) or
                (pan_diff>1.35 and spaced>=1 and ratio>1.0) or (ratio>2.6 and spaced>=1)))
            if order>=3 and count>=6 and spaced>=2 and ratio>.76 and (h[0]>.21 or ratio>1.3) and (fresh>=2 or spaced>=4):keep=True
            if order==2 and spaced<3 and ratio<1.8:keep=False
            flags=['harmonic candidate',order,round(float(ratio),2),int(spaced),round(float(pan_diff),1)]
        if verbose and (keep or h[0]>.065):print(m,round(float(h[0]),2),fresh,count,np.round(h[1:10],2),flags,keep)
        if not keep:continue
        owners.update(int(q) for q,amp in zip(k,h) if amp>.0055)
        pool.append(dict(midi=m,peak=i,h=h,pan=p,k=k,flags=flags))
    notes=[]
    # Measure releases and delayed entries by matched high-resolution
    # harmonic amplitudes. Do not use the full analysis window as note length.
    fps=100;hop=sr//fps;width=round(sr*.18)//2*2
    centers=np.arange(round(a*sr),round(b*sr),hop)
    frames=np.pad(x,((width//2,width//2),(0,0)))[centers[:,None]+np.arange(width)-1+1]
    Z=np.abs(rfft(frames*np.hanning(width)[None,:,None],axis=1,n=4096))**2
    Z=np.sqrt(Z.sum(2))
    for n in pool:
        m=n['midi'];freq0=freq[n['peak']]
        # Prefer partials that no other detected source can explain.
        H=1+np.arange(8);probe=freq0*H
        free=np.ones(len(H),bool)
        for c in pool:
            if c is n:continue
            f=freq[c['peak']]
            free&=np.abs(probe-np.maximum(1,np.rint(probe/f))*f)>np.maximum(9.,probe*.012)
        if not free.any():free[:1]=True
        jj=np.rint(probe*4096/sr).astype(int)
        valid=(jj<Z.shape[1]-5)&free&(n['h'][:8]>.008)
        u,v=a,b
        if valid.sum():
            band=Z[:,jj[valid]]
            levels=band/(np.percentile(band,80,axis=0)+1.e-7)
            strength=np.median(levels,axis=1)
            fire=np.flatnonzero(strength>.26)
            if len(fire) and fire[0]>.12*fps:u=a+fire[0]/fps
            if len(fire) and fire[-1]<len(strength)-.16*fps:v=a+(fire[-1]+1)/fps
        if v-u<.17:continue
        notes.append(dict(midi=int(m),start=round(float(u),3),end=round(float(v),3)))
        trace.append(dict(midi=int(m),energy=round(float(n['h'][0]),3),pan_dB=round(float(n['pan'][0]),2),flags=n['flags']))
    return notes,dict(tuning_cents=round(float(shift*100),2),candidates=trace)
def group(parts):
    # Assign an ordered set to adjacent registers while respecting divisi.
    n=len(parts)
    if n==0:return []
    if n>8:return []
    best=1e10;assignment=None
    centers=[43.5,53.5,61.,66.,71.]
    for labels in itertools.combinations_with_replacement(range(5),n):
        if 3 in labels and 4 not in labels or labels.count(4)>1 or labels.count(3)>1 or max(labels.count(k) for k in range(3))>2:continue
        score=.033*sum((note['midi']-centers[j])**2 for j,note in zip(labels,parts))
        score+=1.85*sum(j not in labels for j in [0,1,2,4])
        score+=.28*(3 in labels)
        for i in range(1,n):
            delta=parts[i]['midi']-parts[i-1]['midi']
            if labels[i-1]==labels[i]:score+=.32+.018*delta**2
            if delta<=2 and labels[i]-labels[i-1]>=1:score+=.35
            if delta>=9 and labels[i]-labels[i-1]<1:score+=.45
        if score<best:best=score;assignment=labels
    if assignment is None:return []
    return [dict(e,part=['B','T','A','S2','S'][k]) for k,e in zip(assignment,parts)]
def separated(path,verbose=False):
    rate,x=wavfile.read(path)
    if x.ndim==1:x=np.repeat(x[:,None],2,axis=1)
    sr=12000
    # Quiet gaps must be real, long enough to delimit separate sustained events.
    x=resample_poly(x.astype('f'),sr,rate,axis=0)
    x/=max(np.max(np.abs(x)),1.e-9)
    isles=bouts(sr,x)
    out=[];audit=[]
    if len(isles)<2 or np.quantile([b-a for a,b in isles],.8)>4.5 or sum(b-a for a,b in isles)<len(x)/sr*.21:
        return None,dict(mode='connected',islands=len(isles))
    for a,b in isles:
        if verbose:print('segment',round(a,2),round(b,2))
        notes,info=detect(x,sr,a,b,verbose)
        if not notes or len(notes)>8:return None,dict(mode='unstable harmonic content')
        resolved=group(notes)
        audit.append(dict(start=round(a,3),end=round(b,3),**info))
        out+=resolved
    # A missing inner section can share the neighboring pitch in a texture
    # otherwise characterized by continuous four-part sonorities.
    multiple=sum(len(d.get('candidates',[]))>=4 for d in audit)
    if multiple>=.5*len(audit):
        for d in audit:
            if len(d['candidates'])!=3:continue
            cluster=sorted([n for n in out if n['start']>=d['start']-.01 and n['end']<=d['end']+.01],key=lambda x:x['midi'])
            if len(cluster)!=3:continue
            lo,mid,hi=cluster
            labels=set(n['part'] for n in cluster)
            if labels>={'B','S'} and 56<=mid['midi']<=63 and mid['part'] in ('A','T'):
                out.append(dict(mid,part='A' if mid['part']=='T' else 'T'))
                d['uncertain']='Possible unison inferred from adjacent section ranges'
    return sorted(out,key=lambda n:n['start']),dict(mode='detached chords',windows=audit)
if __name__=='__main__':
    notes,info=separated(W/'choir.wav')
    write('vertical',notes)
    write('vertical_trace',info)
    print(info['mode'],len(notes or []))
