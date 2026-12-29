"""Long vowel accompaniment under an independently imitative upper phrase.
Choose harmonic boundaries using pooled, per-register pitch change. Competing
short states need independent low partials on both sides of the boundary.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from cantus_t import chord_states,steps,gather,load
from backing import splice
from resolve import W,read,write,clip,spans

def constraints(g,segments):
    t=g['t'];k=g['k']
    ranks=g['strength']
    for r in segments:
        if not r.get('detected') or not r.get('following_offset_beats'):continue
        a=r['phrase_start'];cap=r.get('tail',{})
        upper=cap.get('starts',{})
        b=min(upper.values()) if upper else max((n['end'] for n in r.get('line',[]) if n),default=a)
        if b-a<8*r['pulse_seconds']:continue
        j=max(0,int(np.searchsorted(t,a-.12)))
        u=int(np.argmin(abs(t-b)))
        pre=[v for v in np.flatnonzero(g['phase']==0) if j<=v<=j+k]
        low=g['m']<g['center'][1]+1.05*g['width'][1]
        present=g['strength'][:,low]*(1-g['upper'][:,low])
        change=np.abs(clip((present-.2)/.55)-np.roll(clip((present-.2)/.55),1,0)).sum(1)
        score=.51*change+.49*g['move']
        if pre:j=max(pre,key=lambda k:score[k]-.18*(t[k]-a))
        after=[v for v in np.flatnonzero(g['phase']==0) if abs(v-u)<k]
        if after:u=min(after,key=lambda k:abs(t[k]-b))
        if np.mean(g['dense'][j:u])<.6 or not j+k*3<u:continue
        yield j,u,score
def legato_cuts(g,a,b,x,mode):
    k=g['k']
    phases=g['phase']
    prior=np.asarray([i for i in range(a,b) if i==a or phases[i]==0])
    if mode=='regular':return [*prior,b]
    if mode=='strong':
        return [i for i in range(a,b) if i==a or phases[i]==0 and x[i]>.86 or x[i]>2.84]+[b]
    pulse=[a]
    for idx in prior[1:]:
        ids=[j for j in range(idx-1,idx+2) if j>pulse[-1] and j<b]
        if not ids:continue
        j=max(ids,key=lambda y:x[y]-.34*abs(y-idx))
        if x[j]>.71:
            pulse.append(j)
    # Off-cycle variation must be supported away from the strongest turn.
    if mode in ('elastic','free'):
        for j in range(a+1,b):
            if min(abs(np.array(pulse)-j))>=2 and x[j]>1.75 and x[j]>=max(x[j-1],x[j+1]):
                pulse.append(j)
    pulse.append(b)
    return sorted(pulse)
def decode_span(g,cuts,threshold=.44,weight=1.,alternate=0.):
    seq=[(0.,(),(),None)]
    inputs=['strength','raw','x','v','upper','repeated']
    for a,b in zip(cuts,cuts[1:]):
        if b<=a:continue
        selected={}
        for k in inputs:
            core=g[k][a:b]
            selected[k]=np.array([np.average(core,axis=0,weights=(.83+np.sin(np.linspace(0,np.pi,b-a))))])
        cut={**g,**selected}
        s=chord_states(cut,0,threshold)
        move=clip(g['move'][a]/2.0)
        penalty=weight*(1.16-.51*move)
        nxt=[]
        for value,bs,ts in s:
            value+=.13*(len(bs)==2)+alternate*((len(ts)==2)+(len(bs)==2))
            # Avoid very close bass slots unless both tones are extremely clear.
            if len(bs)>1 and max(bs)-min(bs)<3:value-=.72
            vals=[q-penalty*(.52*((bs,ts)!=(v,u))+1.7*(steps(v,bs)+steps(u,ts))) for q,v,u,path in seq]
            j=np.argmax(vals)
            nxt.append((float(vals[j]+value*np.sqrt(b-a)),bs,ts,((a,b,bs,ts),seq[j][-1])))
        seq=sorted(nxt,key=lambda q:-q[0])[:20]
    ans=[];hist=seq[0][3]
    while hist:
        block,hist=hist
        ans.append(block)
    return list(reversed(ans))
def events(g,chords,attack='motion'):
    t=g['t'];m=g['m'];pending={};notes=[]
    for a,b,B,T in chords:
        now={(p,int(m[j])) for p,js in zip('BT',(B,T)) for j in js}
        old=set(pending)
        moved=len(now-old)+len(old-now)
        separate=moved>=2 and g['move'][a]>1.25
        if attack=='free':separate=False
        if attack=='full':separate=moved>=1
        if attack=='chord':separate=moved>=3 or moved>=2 and g['phase'][a]==0
        if attack=='strict':separate=moved>=4 and g['move'][a]>2.4
        live={}
        for p,pitch in sorted(now):
            n=pending.get((p,pitch))
            if not n or separate:
                n=dict(part=p,midi=pitch,start=float(t[a]),end=float(t[b]));notes.append(n)
            else:n['end']=float(t[b])
            live[p,pitch]=n
        pending=live
    return notes
def revise(notes,g,entries,mode='natural',attack='motion',threshold=.44,weight=1.,alternate=0.,kind='both'):
    if g is None:return notes,[]
    new=notes;trace=[]
    for a,b,x in constraints(g,entries):
        cuts=legato_cuts(g,a,b,x,mode)
        cand=decode_span(g,cuts,threshold,weight,alternate)
        lines=events(g,cand,attack)
        lo,hi=float(g['t'][a]),float(g['t'][b])
        # Retain the actual within-part onset if the same pitch straddles
        # a window boundary with no new attack inferred there.
        parts=('B','T') if kind=='both' else (kind,)
        new=splice(new,lines,lo,hi,parts)
        trace.append(dict(start=lo,end=hi,cycles=len(cuts)-1,mode=mode,attacks=attack))
    return new,trace
if __name__=='__main__':
    g=gather(*load(W))
    entries=read('imitator_l_trace')['entries']
    n=read('flow_equal')
    for mode in ('regular','natural','elastic','strong'):
        for att in ('motion','free','full','chord','strict'):
            out,trace=revise(n,g,entries,mode,att)
            write('legato_'+mode+'_'+att,out)
            if att=='motion':print(mode,len(out),trace)
