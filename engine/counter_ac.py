"""Independent checks on a simultaneous response to an audio-derived phrase.

A chord edge is not by itself a reattack. Test whether the earlier partials
are vanishing while a later pitch already sounds, then use a repeated
chord as evidence for pitches masked by an octave. Neither the current
pitch set nor its recurrence counts as independent acoustic evidence.
"""
from pathlib import Path
import json
import numpy as np
from scipy.io import wavfile
from scipy import signal,fft

def _key(e):
    return e['start'],e['part'],e['midi'],e['end']
def _time(e):
    return e['start'],e['end'],e['midi']
def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def _round(x):
    return round(float(x),4)
def _emit(m,p,a,b):
    return dict(midi=int(m),part=p,start=_round(a),end=_round(b))
def _spans(folder):
    r=sorted(_read(folder/'upper_i_trace.json')['repetitions'],key=lambda n:n['start'])
    return [(n['start'],m['start']) for n,m in zip(r,r[1:]) if
            abs(n['delay_seconds'])<.05 and m['start']>n['start']]
def _intersect(r,a,b):
    return max(0,min(r['end'],b)-max(r['start'],a))
def _near(ns,x,part=None):
    return [v for v in ns if v['start']<=x<v['end'] and (part is None or v['part']==part)]
def _adjacent(ns,n,side,window):
    a,b,m=_time(n)
    x=a if side=='left' else b
    y='end' if side=='left' else 'start'
    return [o for o in ns if o['part']==n['part'] and o!=n and abs(o[y]-x)<window]

def _bank(path,shift,lo,hi,width):
    """Return measured narrow peaks, strength vs the side bands, and direction."""
    sr,x=wavfile.read(path,mmap=True)
    if x.ndim==1:x=np.repeat(x[:,None],2,axis=1)
    rate=8000
    size=2*round(rate*width/2)
    nfft=8192
    pad=round(.8/.04)
    first=max(0,int(lo/.04)-pad)
    last=min(len(shift),int(hi/.04)+pad+1)
    y0=max(0,round(sr*(first*.04-.5*width)))
    y1=min(len(x),round(sr*(last*.04+.5*width)))
    y=signal.resample_poly(x[y0:y1].astype('f'),rate,sr,axis=0)
    y/=max(np.max(abs(y)),1e-8)
    if y0==0:
        y=np.pad(y,((max(0,size//2-round(rate*first*.04)),0),(0,0)))
    y=np.pad(y,((0,max(0,size+round((last-first)*rate*.04)-len(y))),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(y,size,axis=0)[::round(rate*.04)]
    window=np.hanning(size).astype('f')
    pitch=np.arange(32,85)
    data=np.zeros((last-first,len(pitch),5),'f')
    dist=np.linspace(-.50,.50,21)
    side=np.r_[-np.arange(.57,.90,.1),np.arange(.57,.90,.1)]
    for i in range(0,len(data),32):
        j=min(i+32,len(data))
        z=fft.rfft(frames[i:j]*window,nfft,axis=-1)
        z0,z1=abs(z[:,0])**2,abs(z[:,1])**2
        power=z0+z1+1e-15
        p=(z1-z0)/power
        index=np.arange(j-i)[:,None,None]
        hz=440*2**((pitch[None,:]+shift[first+i:first+j,None]-69)/12)
        def loc(offset):
            return np.rint((nfft/rate)*hz[:,:,None]*2**(offset[None,None]/12)).astype(int)
        k=loc(dist)
        y=power[index,k]
        y0=power[index,loc(side)]
        weights=y*np.exp(-.5*(dist/.32)**2)
        top=weights.argmax(-1)
        amp=np.take_along_axis(y,top[...,None],axis=-1)[...,0]
        pan=(p[index,k]*weights).sum(-1)/np.maximum(weights.sum(-1),1e-12)
        med=np.median(y0,axis=-1)
        floor=np.maximum(med,1.e-10)
        data[i:j]=np.stack([10*np.log10(amp),pan,dist[top],
            10*np.log10(amp/floor),amp/(amp+y0.max(-1)+1e-10)],axis=-1)
    # Relative dB removes input gain dependence from gate thresholds.
    data[:,:,0]-=np.percentile(data[:,:,0].max(1),90)
    return data,first

class _Room:
    def __init__(self,notes,folder,a,b,width=.44):
        self.a,self.b=a,b
        ticks=np.load(folder/'pulse.npy')
        self.edges=ticks[(ticks>=a-.1)&(ticks<b)]
        self.dt=np.median(np.diff(self.edges)) if len(self.edges)>=4 else 0
        self.events=[v for v in notes if v['start']>=a-.02 and v['end']<=b+.1 and 32<=v['midi']<=84]
        with np.load(folder/'clarity.npz') as z:
            self.sig={k:z[k] for k in ('power','attack','score','pan')}
        with np.load(folder/'evidence.npz') as z:
            self.sig['raw']=z['raw']
            self.shift=z['shift']
        self.db=20*np.log10(np.maximum(self.sig['power'],1e-5))
        self.bank,self.first=_bank(folder/'choir.wav',self.shift,a,b,width)
        self.cache={}
    def ix(self,a,b):
        i=max(0,round(a/.04));j=max(i+1,round(b/.04))
        return slice(i,j)
    def profile(self,a,b,m):
        key=(_round(a),_round(b),int(m))
        if key in self.cache:return self.cache[key]
        side=min(.17,(b-a)*.20);body=self.ix(a+side,b-.60*side)
        pre=self.ix(a-.52*self.dt,a-.12*self.dt)
        start=self.ix(a+.11*self.dt,min(b,a+.53*self.dt))
        end=self.ix(max(a,b-.50*self.dt),b-.06*self.dt)
        il=self.ix(a-.32*self.dt,a+.27*self.dt)
        i=m-32
        f=self.db[:,i]
        def level(s):return np.median(f[s],axis=0)
        prev,attack,late,core=[level(s) for s in [pre,start,end,body]]
        H=self.bank[max(0,body.start-self.first):max(1,body.stop-self.first),i]
        main=np.median(H,0)
        v=dict(fund=_round(main[0]),pan=_round(np.mean(H[:,1])),tune=_round(main[2]),
               sharp=_round(main[3]),peak=_round(np.mean(H[:,4])),
               before=_round(prev[0]),start=_round(attack[0]),end=_round(late[0]),
               gain=_round(attack[0]-prev[0]),drop=_round(late[0]-attack[0]),
               color_gain=[_round(x) for x in attack[1:5]-prev[1:5]],
               all_gain=[_round(x) for x in core[:5]-prev[:5]],
               raw=_round(np.mean(self.sig['raw'][body,i])),
               support=_round(np.mean(self.sig['score'][body,i])),
               early_support=_round(np.mean(self.sig['score'][start,i])),
               late_support=_round(np.mean(self.sig['score'][end,i])),
               attack=_round(np.max(self.sig['attack'][il,i])))
        self.cache[key]=v
        return v

def _commit(out,trace,why,old,new,**evidence):
    if not all(r in out for r in old):return False
    if any(z['start']>=z['end'] for z in new):return False
    other=[r for r in out if r not in old]
    candidate=other+new
    for e in new:
        a,b,m=_time(e)
        together=[u for u in candidate if u['part']==e['part'] and _intersect(u,a,b)>1e-6]
        if sum(o['midi']==m for o in together)!=1:return False
        if any(len(_near(together,max(a,q['start'])))>2 for q in together):return False
    out[:]=candidate
    trace['edits'].append(dict(kind=why,remove=old,add=new,**evidence))
    return True


def _tails(room,out,trace,trim):
    dt=room.dt
    for n in room.events:
        if n not in out or n['part'] not in ('A','B','T'):continue
        a,b,m=_time(n)
        if b-a>dt*2.7 or b-a<dt*.51:continue
        earlier=[p for p in _adjacent(out,n,'left',.22*dt) if p['midi']==m]
        if not earlier:continue
        old=room.profile(a,b,m)
        if old['attack']>.30 or old['gain']>1.2:continue
        if old['end']-old['before']>-8. or old['late_support']>.48:continue
        nearby=_adjacent(out,n,'right',.25*dt)
        if any(v['midi']==m for v in nearby):continue
        options=[]
        for v in nearby:
            q=v['midi']
            if abs(q-m)>5:continue
            fresh=room.profile(a,b,q)
            if fresh['attack']<.45 or fresh['gain']<5. or fresh['sharp']<2.:continue
            if fresh['end']<old['end']+2. or fresh['support']<.38:continue
            dest=room.profile(*_time(v))
            if fresh['end']<dest['start']-5.0:continue
            if dest['attack']>fresh['attack']+.12:continue
            score=fresh['attack']+.04*fresh['gain']+fresh['support']
            options.append((score,v,fresh))
        if options:
            _,v,fresh=max(options,key=lambda z:z[0])
            _commit(out,trace,'earlier arrival',[n,v],[dict(v,start=a)],outgoing=old,incoming=fresh)
        elif trim and old['support']<.53 and old['gain']<-5.5 and old['late_support']<.45:
            _commit(out,trace,'decaying repeat',[n],[],outgoing=old)

def _vacancy(room,out,trace,octaves,moving):
    dt=room.dt
    lower=sorted([n for n in room.events if n['part'] in ('B','T')],key=_key)
    starts=sorted({n['start'] for n in lower})
    windows=[]
    for t in starts:
        near=[n for n in lower if abs(n['start']-t)<dt*.2]
        if len(near)<2:continue
        group=_near(lower,t+.36*dt)
        bs=sorted(n['midi'] for n in group if n['part']=='B')
        ts=sorted(n['midi'] for n in group if n['part']=='T')
        if len(bs)!=2 or not ts:continue
        u=min(d['end'] for d in group)
        if u<t+.57*dt:continue
        windows.append((t,u,bs,ts))
    for t,u,bs,ts in windows:
        if len(ts)!=1 or len(_near(out,t+.35*dt,'T'))>=2:continue
        peers=[(a,b,l,h) for a,b,l,h in windows if abs(t-a)>1.5*dt and bs==l and len(h)==2]
        candidates=[]
        for a,b,l,h in peers:
            if ts[0] not in h:continue
            m=next(p for p in h if p!=ts[0])
            if m-12 not in bs or abs(m-ts[0])<2:continue
            if any(n['midi']==m and _intersect(n,t,u)>.3*(u-t) for n in out):continue
            base,over=room.profile(t,u,m-12),room.profile(t,u,m)
            strength=over['fund']-base['fund']
            side=abs(over['pan']-base['pan'])
            gain=over['gain']
            trace['octaves'].append(dict(start=t,end=u,child=m,elder=m-12,peer=a,low=base,high=over))
            if strength<8. or side<.34 or gain<8. or over['attack']<.5:continue
            if over['sharp']<4. or over['peak']<.68 or over['support']<.25:continue
            candidates.append((strength+10*side,m,a,base,over))
        if not candidates:continue
        _,m,peer,base,over=max(candidates,key=lambda z:z[0])
        q=_emit(m,'T',t,u)
        if octaves:_commit(out,trace,'independent octave candidate',[],[q],exemplar=peer,low=base,high=over)
        if not moving:continue
        nxt=next((d for d in windows if abs(d[0]-u)<.12*dt and d[2]==bs and d[3]==ts),None)
        if not nxt:continue
        a,b,l,h=nxt
        then=next((d for d in windows if abs(d[0]-b)<.22*dt and d[2]!=bs and len(d[3])==2),None)
        if not then:continue
        dest=then[3][int(m>ts[0])]
        for p in range(min(m,dest)+1,max(m,dest)):
            if abs(m-p)>2 or abs(dest-p)>2:continue
            if any(n['midi']==p and _intersect(n,a,b)>.2*(b-a) for n in out):continue
            current=room.profile(a,b,p)
            old=room.profile(t,u,p)
            trace['passing'].append(dict(start=a,midi=p,current=current,old=old))
            if current['raw']<.65 or current['support']<.65 or current['raw']-old['raw']<.36:continue
            if current['attack']<.29 or current['sharp']<.55:continue
            if current['peak']<.45 and (current['peak']<.22 or np.median(current['color_gain'])<6.):continue
            if abs(current['tune'])>.19:continue
            _commit(out,trace,'interpolating independent step',[],[_emit(p,'T',a,b)],incoming=current,previous=old,destination=dest)

def infer(notes,folder,*,trim=True,octaves=True,moving=True,width=.44):
    folder=Path(folder)
    out=sorted([dict(n) for n in notes],key=_key)
    trace=dict(method='Relative pitch arrival, continuing partials and recurrence',edits=[],octaves=[],passing=[],windows=[])
    for a,b in _spans(folder):
        if b-a<3.:continue
        room=_Room(out,folder,a,b,width)
        if room.dt<=.12 or len(room.edges)<8:continue
        trace['windows'].append([a,b])
        _tails(room,out,trace,trim)
        _vacancy(room,out,trace,octaves,moving)
    return sorted(out,key=_key),trace

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    d=base/'v4'/'temp'
    n=_read(d/'chain0.json')
    out,trace=infer(n,d)
    for k,data in [('counter_ac',out),('counter_ac_trace',trace)]:
        (base/(k+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
    for e in trace['edits']:
        print(e['kind'],e['remove'],e['add'])
    for e in trace['octaves']:
        lo=e['low'];hi=e['high']
        print('pair',e['start'],e['child'],e['peer'],round(hi['fund']-lo['fund'],1),round(hi['pan']-lo['pan'],2),hi['gain'],hi['attack'],hi['support'],hi['sharp'])
    for e in trace['passing']:print('passing',e['midi'],e['current'])
