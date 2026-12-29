"""Render harmonic-band listening aids from the supplied audio and frozen notes.

Masks compete at overlapping partials. Unisons are deliberately divided between
claiming parts. These are sections of a filtered mixture, not isolated singers.
"""
import json,math,sys
from pathlib import Path
import numpy as np
from scipy.fft import rfft,irfft
from scipy.signal import resample_poly
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
STAFF=['S','S2','A','T','B']
def focus(audio,notes,shift,dest,mono=True,rate=24000):
    staff=STAFF+(['V'] if any(n['part']=='V' for n in notes) else [])
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    orig,x=wavfile.read(audio,mmap=True)
    if x.ndim==1:x=x[:,None]
    if mono:x=x.mean(axis=1,keepdims=True,dtype=np.float32)
    x=resample_poly(x.astype('f'),rate,orig,axis=0)
    hop=round(rate*.04);n=hop*6
    t=np.arange(0,len(x)+1,hop)/rate
    tuning=np.interp(t,np.arange(len(shift))*.04,shift)
    cube=np.zeros((len(t),len(staff),128),'f')
    for n0 in notes:
        v=staff.index(n0['part']);m=n0['midi']
        a,b=np.searchsorted(t,[n0['start']-.008,n0['end']+.008])
        cube[max(0,a):min(len(t),max(b,a+1)),v,m]=1
    cube=gaussian_filter1d(cube,.81,axis=0)
    cube[cube<.024]=0
    N=len(x)
    padding=n//2
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,((padding,padding+hop),(0,0))),n,axis=0)[::hop][:len(t)]
    win=np.hanning(n).astype('f')
    win/=np.sqrt((win**2).sum()/hop)
    freq=np.arange(n//2+1)*(rate/n)
    centres=440*2**((np.arange(128)-69)/12)
    H=np.arange(1,21)
    signal=np.zeros((len(staff),N+n+hop,x.shape[1]),'f')
    spill=np.zeros(len(staff));amount=np.zeros(len(staff));err=[];residual=0.;energy=0.
    for a in range(0,len(t),80):
        b=min(len(t),a+80);L=b-a
        spec=rfft(frames[a:b]*win,axis=-1,workers=2)
        mask=np.zeros((L,len(staff),len(freq)),dtype='f')
        i,v,m=np.nonzero(cube[a:b])
        if not len(i):continue
        # Pool only nearby bins. Avoid over-amplifying distant partials.
        for j in H:
            h=centres[m]*2**(tuning[a+i]/12)*j
            valid=h<min(rate*.48,9200)
            if not valid.any():break
            h=h[valid];ii=i[valid];vv=v[valid];mm=m[valid]
            sigma=np.hypot(.0175*h,3.8)
            span=round(np.max(sigma)*3*n/rate)+1
            k=(np.rint(h*n/rate).astype(int)[:,None]+np.arange(-span,span+1)).clip(0,len(freq)-1)
            local=(freq[k]-h[:,None])/sigma[:,None]
            weight=cube[a+ii,vv,mm]*(j**(-.77))*(1 if j<12 else .79)
            u=np.exp(-.5*local**2)*weight[:,None]
            np.add.at(mask,(ii[:,None],vv[:,None],k),u)
        total=mask.sum(1)
        mask/=total[:,None,:]+.043
        power=np.sum(abs(spec)**2,axis=1)
        collision=mask.sum(1)[:,None,:]-mask
        spill+=(mask**2*power[:,None,:]*(collision>.23)).sum((0,2))
        amount+=(mask**2*power[:,None,:]).sum((0,2))
        energy+=float(power.sum())
        residual+=float(np.sum((1-mask.sum(1))**2*power))
        if np.max(mask.sum(1))>1.00001:raise ValueError('Invalid overlap weights')
        block=irfft(spec[:,None,:,:]*mask[:,:,None,:],axis=-1,workers=2)*win
        for j in range(L):
            start=(a+j)*hop
            signal[:,start:start+n]+=np.swapaxes(block[j],1,2)
    stems=signal[:,padding:padding+N]
    if not np.isfinite(stems).all():raise ValueError('Non-finite output')
    peak=max(.1,float(np.max(abs(stems))))
    gain=min(1.5,29800/peak)
    report=dict(sample_rate=rate,seconds=N/rate,mode='harmonic masks, equal ownership at exact unisons',
                explanation='The shared fraction estimates energy also claimed by another part. It does not measure source separation accuracy.',
                gain=gain,unassigned_power_fraction=residual/max(energy,1.e-9),sections={})
    for i,label in enumerate(staff):
        y=np.rint(gain*stems[i]).astype('i2')
        wavfile.write(dest/(label+'.wav'),rate,y)
        report['sections'][label]=dict(peak=int(np.max(abs(y))),rms=round(float(np.std(y)),3),shared_fraction=round(float(spill[i]/max(amount[i],1.e-8)),4))
    (dest/'mix.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    folder=Path(sys.argv[1]);src=folder/'cache'
    name=sys.argv[2] if len(sys.argv)>2 else json.loads((folder/'manifest.json').read_text())['recommended']
    n=json.loads((folder/'predictions.json').read_text())[name]
    data=focus(src/'choir.wav',n,np.load(src/'evidence.npz')['shift'],folder/'focus')
    print(data['sections'])
