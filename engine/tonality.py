"""Avoid turning sustained broadband noise into sung pitches.

Test *local* pitch activity over a moving, frequency-normalized noise
floor. Do not drop a soft inner voice because its own partials are masked
by a different active singer.
"""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d as avg, maximum_filter1d as mx
from scipy.fft import rfft

def activity(path,z):
    sr,y=wavfile.read(path,mmap=True)
    if y.ndim==1:y=y[:,None]
    B=round(sr*.20);hop=round(sr*.04)
    f=np.fft.rfftfreq(B,1/sr)
    edges=np.searchsorted(f,[53,140,260,440,800,1370,2200,3500])
    n=len(z['raw'])
    ys=np.lib.stride_tricks.sliding_window_view(np.pad(y,((B//2,B//2+hop),(0,0))),B,axis=0)[::hop][:n]
    window=np.hanning(B).astype('f')
    contrast=[]
    for j in range(0,len(ys),80):
        power=np.sum(abs(rfft(ys[j:j+80]*window,axis=2,workers=2))**2,axis=1)
        band=[]
        for a,b in zip(edges,edges[1:]):
            X=power[:,a:b]+.0001
            flat=np.exp(np.mean(np.log(X),axis=1))/np.mean(X,axis=1)
            contrast_db=10*np.log10(np.max(X,axis=1)/np.mean(X,axis=1))
            band.append((flat<.29)&(contrast_db>6.3))
        contrast.append(np.sum(np.stack(band),axis=0))
    narrow=np.concatenate(contrast)
    if len(narrow)<n:narrow=np.pad(narrow,(0,n-len(narrow)))
    # Reject isolated single-frame peaks from a hiss or breath. A nearly pure
    # tone can occupy only one band, and still has high pitch support.
    likelihood=np.max(avg(z['raw'],4,axis=0),axis=1)
    tonal=(narrow>=2)|((narrow>=1)&(likelihood>.43))|(likelihood>.72)
    return (avg(tonal.astype(float),5)>.43)&(z['level']>.21)

def guard(notes,path,z):
    voiced=activity(path,z)
    keep=[];removed=[]
    for n in notes:
        start=max(0,round(n['start']/.04));end=min(len(voiced),round(n['end']/.04))
        hit=voiced[start:end]
        if len(hit) and (hit.mean()>=.20 or hit.sum()>=9):
            keep.append(n)
        else:removed.append(n)
    return keep,dict(tonal_fraction=round(float(voiced.mean()),4),removed=removed)
