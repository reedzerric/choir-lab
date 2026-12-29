"""Path search for 4 sections with up to 2 concurrent notes per section.
A separate pass assigns upper divisi by continuity and relative pitch.
These are section trajectories, not individual singer embeddings."""
from pathlib import Path
import numpy as np,itertools,json,math
from resolve import W,read,write,segment,overlap,smooth,spans,DT
from polyphony import choose,parts,clean
centers=[69.7,63.8,56.8,48.4]
limits=[(57,84),(51,77),(43,69),(32,65)]
def reroute(events, width=115, flexibility=1., divisi=True):
    # Candidate centers are stabilized by the full-recording vocal profile.
    events=sorted(events,key=lambda n:(n['start'],-n['midi']))
    center=[]
    for p,mu in zip(parts,centers):
        subset=[x['midi'] for x in events if x.get('prior')==p]
        center.append(mu*.76+.24*np.median(subset) if len(subset)>=10 else mu)
    records=[(float(x['start']),float(x['end']),int(x['midi']),x.get('prior'),float(x['cert'])) for x in events]
    exp=math.exp
    path={(-1,)*8:(0,None)}
    for j,(t,e,m,base,confidence) in enumerate(records):
        length=e-t
        optional=base==None
        choices=[]
        for p,(lo,hi) in enumerate(limits):
            if (m<lo or m>hi) and parts[p]!=base:continue
            dev=abs(m-center[p])
            prior=(1.12/flexibility if parts[p]==base else 0)
            weight=(confidence-.59)*6+1.15 if optional else 2.5+min(confidence,1)
            weight+=prior-.022*(dev**2)-.34*max(lo-m,0,m-hi)**2
            choices.append((p,weight))
        nxt=path.copy() if optional or confidence<.6 else {}
        for state,(sc,route) in path.items():
            active=[(s//2,records[h][2],min(records[h][1],e)-t) for s,h in enumerate(state) if h>=0 and records[h][1]>t+.025]
            for p,prior in choices:
                best=float('-inf'); seat=None
                for s in (2*p,2*p+1):
                    idx=state[s]
                    if idx<0:
                        affinity=0 if s%2==0 else -.22
                    else:
                        a,b,f,_,_=records[idx]
                        gap=t-b
                        if gap< -min(.13,(b-a)*.27,length*.35):continue
                        leap=abs(m-f)
                        affinity=exp(-max(0.,gap)/1.85)*(.92-.105*leap-.092*max(0,leap-5))+.85*min(0.,gap)
                        if leap<=2 and gap<.21:affinity+=.17
                    if affinity>best:best=affinity;seat=s
                if seat is None:continue
                value=best+prior
                for q,f,dur in active:
                    w=min(1.,dur/.18)
                    if q==p:
                        if m==f: value-=6*w
                        else:value-=(.57+.085*max(0,abs(m-f)-5))*w
                    elif (p-q)*(m-f)>0:
                        value-=(1.35+.32*abs(m-f))*w
                    elif m==f and optional:value-=1.8*w
                    elif abs(m-f)==1 and optional:value-=.8*w
                    elif abs(p-q)>1 and abs(m-f)<=3:value-=.46*w
                v=sc+value
                target=state[:seat]+(j,)+state[seat+1:]
                if v>nxt.get(target,(-1e30,None))[0]:
                    nxt[target]=(v,(j,seat,route))
        if not nxt:nxt=path.copy()
        path=dict(sorted(nxt.items(),key=lambda kv:-kv[1][0])[:width])
    back=max(path.values(),key=lambda t:t[0])[1]
    out=[]
    while back:
        i,s,back=back
        out.append(dict(events[i],seat=s,part=parts[s//2]))
    out.reverse();tails={}
    for a in out:
        prev=tails.get(a['seat'])
        if prev is not None:prev['end']=min(a['start'],prev['end'])
        tails[a['seat']]=a
    out=[n for n in out if n['end']-n['start']>=.095]
    return out
def secondary(ns):
    # Follow a second soprano only if a second high line persists.
    # Use a second staff for clearly split passages, leave ambiguous alto overlaps alone.
    ns=sorted([dict(n) for n in ns],key=lambda n:n['start'])
    highs=[n for n in ns if n['part']=='S']
    if not highs:return ns
    pair={id(n):sum(overlap(n,a) for a in highs if a is not n and a['midi']!=n['midi']) for n in highs}
    # Two-state labeling enforces ordering inside simultaneous high voices.
    state={(-1,-1):(0.,None)}
    for j,n in enumerate(highs):
        a,b=n['start'],n['end']
        candidates={}
        for ids,(cost,path) in state.items():
            for z in (0,1):
                other=highs[ids[1-z]] if ids[1-z]>=0 else None
                prev=highs[ids[z]] if ids[z]>=0 else None
                if prev and prev['end']>a+.04:continue
                penalty=.58*z
                if z and pair[id(n)]<.08:penalty+=.42
                if prev:
                    step=abs(n['midi']-prev['midi'])
                    penalty+=math.exp(-max(0,a-prev['end'])/1.15)*(.22*step-1.05)
                if other and other['end']>a+.03:
                    if (n['midi']-other['midi'])*(1 if z else -1)>0:penalty+=4
                new=ids[:z]+(j,)+ids[z+1:]
                if cost+penalty<candidates.get(new,(1e9,None))[0]:
                    candidates[new]=cost+penalty,(j,z,path)
        if candidates:state=dict(sorted(candidates.items(),key=lambda x:x[1][0])[:20])
    back=min(state.values(),key=lambda x:x[0])[1]
    while back:
        j,z,back=back
        if z:highs[j]['part']='S2'
    return ns
def export(stem,notes):
    out=sorted([clean(n) for n in notes if n['end']>n['start']],key=lambda n:n['start'])
    print(stem,len(out),{p:sum(x['part']==p for x in out) for p in ['S','S2','A','T','B']})
    write(stem,out)
if __name__=='__main__':
    anchors,extra=choose()
    write('spectral_trace',dict(anchors=anchors,extra=extra))
    export('spectral_clean',anchors)
    export('polyphonic',secondary(reroute(anchors+extra)))
