"""Listening pass. Compare the currently estimated stack back to the recording
and infer a shared pulse through quiet or obscured attacks. No reference input.
"""
from pathlib import Path
from scipy.ndimage import gaussian_filter1d as gf,maximum_filter1d as mf
import pulse_v as pt
from arrival import pickup,location
from resolve import W,read,write,clip
import numpy as np

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),.00001)

def describe(notes,folder,beats,z,frac=.55):
    mids=np.unique([n['midi'] for n in notes])
    power,duration=pt._comb(folder,mids)
    o=pt._observations(notes,folder,beats,(power,duration))
    ticks=pt._track(o['field'],beats)
    if len(ticks)<3:ticks=beats
    attacks=pickup(notes,folder,o,beats,[frac],(power,duration))[0]
    t0,loud=pt._align(notes,o,ticks,'metric')
    anchor,word,phase=location(notes,t0,loud,*attacks,beats)
    diff=anchor-t0
    seq=np.argsort(t0)
    baseline=ticks+np.interp(ticks,t0[seq],diff[seq])
    h=np.gradient(ticks)
    # A proposed chord on each short pulse, with reduced importance for
    # very brief dissonances and for held pitches close to a boundary.
    ncols=53
    H=np.zeros((len(ticks),ncols))
    strength=np.zeros_like(H)
    for k,r in enumerate(notes):
        p=r['midi']-32
        ix=np.minimum(ticks+h,r['end'])-np.maximum(ticks,r['start'])
        H[:,p]=np.maximum(H[:,p],clip((ix/h-.30)/.43))
        i=int(np.argmin(abs(ticks-o['times'][k])))
        strength[i,p]=max(strength[i,p],o['strength'][k])
    # Separately test decoded f0 support, a loose harmonic rendering,
    # and the observed harmonic mixtures pooled within predicted vowels.
    w=H.max(1)
    avg=np.mean(z['F'],0)
    spectra=unit(gf(np.maximum(0,z['F']-.021)**.56,.78,axis=0))
    tones=unit(gf(np.maximum(0,.42*z['raw']+.58*z['score']-.11)**.83,.72,axis=0))
    band=np.arange(ncols)
    harm=np.zeros((ncols,ncols))
    for order,wt in zip(range(1,7),(1.,.56,.31,.25,.14,.13)):
        idx=band+round(12*np.log2(order))
        harm[band[idx<ncols],idx[idx<ncols]]=wt
    prior=unit(np.minimum(1,H@harm))
    # Observe local pitch mixtures near estimated vowel centers.
    centers=((ticks+diff.mean()+.48*h)[:,None]+.04*np.arange(-2,3))/.04
    local=unit(spectra[np.rint(centers).astype(int).clip(0,len(spectra)-1)].mean(1))
    env=gf(np.log(.01+power).mean(axis=2),3.5,axis=0)
    env=clip((env-mf(env,93,axis=0)+1.6)/1.55)
    env=unit(env)
    count=np.sum(strength,1)
    clarity=np.maximum(0.,np.minimum(1,count))
    return dict(o=o,ticks=ticks,h=h,baseline=baseline,q=loud,word=word,phase=phase,anchors=anchor,
                times=t0,H=H,entries=clarity,fields=[(unit(H),tones,.04),(prior,spectra,.04),
                                                     (local*w[:,None],spectra,.04),(unit(H[:,mids-32]),env,.01)])

def costs(data,weights,off=28):
    h=data['h']
    bas=data['baseline']
    pos=bas[:,None]+.01*np.arange(-off,off+1)[None,:]
    change=np.zeros_like(pos)
    for (expected,obs,dt),w in zip(data['fields'],weights):
        if not w:continue
        # Boundary cost is an integral of the difference between
        # the neighboring stacks. Only a short region can change hands.
        step=expected-np.roll(expected,1,0)
        ix=(pos/dt).clip(0,len(obs)-1.05)
        idx=ix.astype('i')
        frac=ix-idx
        a=np.sum(step[:,None]*(obs[idx]*(1-frac[:,:,None])+obs[idx+1]*frac[:,:,None]),2)
        # Cost minimum is where the two adjacent emission scores intersect.
        integral=-np.cumsum(a,axis=1)+.5*a
        integral-=integral.mean(1,keepdims=True)
        change+=w*integral
    return pos,change
def tempo(pos,change,h,k=1.,elastic=.058,spread=.24,delta=.19):
    # DP displacement of each beat around the initial pulse. Track the
    # second difference in clock rate so legato passages remain regular.
    n,m=pos.shape;off=m//2
    dx=np.arange(-off,off+1)
    prior= -.5*(dx[None,:]*.01/(h[:,None]*delta+.002))**2
    movement=np.diff(pos[:,off],prepend=pos[0,off]-h[0])
    duration=np.median(movement)
    d=np.arange(int(-.22*duration*100),int(.22*duration*100)+1)
    diff=d[None,:]-d[:,None]
    prev=np.arange(m)[:,None]-d[None,:]
    ok=(prev>=0)&(prev<m)
    prev=prev.clip(0,m-1)
    scores=(k*change+prior)
    V=scores[0][:,None]-.5*(d[None,:]/5.)**2
    path=[None]
    for i in range(1,n):
        v=movement[i]+d*.01
        smooth=np.minimum(5.,.5*((movement[i]-movement[i-1]-diff*.01)/(elastic*h[i]))**2)
        past=V[prev]-smooth
        sel=np.argmax(past,axis=-1)
        V=np.take_along_axis(past,sel[:,:,None],axis=-1)[...,0]
        V+=scores[i,:,None]-.5*((v[None,:]-h[i])/(spread*h[i]))**2
        V[~ok]=-1e10
        path.append(sel)
    j,r=np.unravel_index(np.argmax(V),V.shape)
    p=[]
    for i in reversed(range(n)):
        p.append(pos[i,j])
        if i>0:j,r=prev[j,r],path[i][j,r]
    return np.array(p[::-1])

def polish(notes,ctx,clock,hard=False,whole=True,post=.0):
    o=ctx['o'];ticks=ctx['ticks']
    clock=clock+post
    ix0=np.stack([[n['start'],n['end']] for n in notes])
    sub=np.interp(ix0,ticks,np.arange(len(ticks)))
    ids=np.rint(sub).astype('i')
    offset=sub-ids
    near=clip((.48-np.abs(offset))/.135)
    dest=ctx['word']*(1-near[:,0])+clock[ids[:,0]]*near[:,0]
    if not hard:
        dest=ctx['word']+.87*(dest-ctx['word'])
    ret=pt._project(notes,dest,ctx['q'],o,clock)
    if whole:
        ends=clock[ids[:,1]]
        # In a continuing ensemble, release holds at the neighboring
        # chord change. Never extend into another note of the same pitch.
        for part in set(n['part'] for n in ret):
            m=[i for i,n in enumerate(notes) if n['part']==part]
            knots=np.unique(ix0[m])
            starts=set(ix0[m,0])
            local=np.array([next(ret[i]['start' if ix0[i,0]==t else 'end'] for i in m if t in ix0[i]) for t in knots])
            for j,t in enumerate(knots):
                if t in starts:continue
                i=next(i for i in m if ix0[i,1]==t)
                f=near[i,1]
                # Preserve a separately voiced release at phrase breaks.
                next_i=np.min(ix0[m,0][ix0[m,0]>t],initial=np.inf)
                if next_i-t>ctx['h'][ids[i,1]]*2:f*=.36
                left=local[j-1]+min(.14,.39*(t-knots[j-1])) if j>0 else 0.
                right=local[j+1]-min(.14,.39*(knots[j+1]-t)) if j+1<len(knots) else o['duration']
                local[j]=round(float(np.clip(local[j]+f*(ends[i]-local[j]),left,right)),5)
            for i in m:
                ret[i]['end']=float(local[np.searchsorted(knots,ix0[i,1])])
    return ret
def trials(notes,z):
    c=describe(notes,W,z['beats'],z)
    for name,w in [('tones',(1,0,0,0)),('spectra',(0,1,0,0)),('observed',(0,0,1,0)),('joint',(.42,.39,.19,0)),('vowel',(.28,.20,.37,.15))]:
        pos,E=costs(c,w,off=23)
        for k,s in [(.26,.045),(.66,.06),(1.1,.05)]:
            t=tempo(pos,E,c['h'],k,elastic=s)
            r=polish(notes,c,t,True)
            ans=name+str(round(k*100))
            if not all(n['end']>n['start'] for n in r):print('invalid',ans);continue
            write('from_'+ans,r)
            print(ans,np.round(np.percentile(t-c['baseline'],[10,50,90]),2))
if __name__=='__main__':
    from harmony import load
    trials(read('chain0'),load())
