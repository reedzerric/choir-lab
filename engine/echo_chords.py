"""Use coupled consonants to mark lower-voice attacks on an imitative ending.

Find the upper entrance series that most consistently predicts low chord
changes. Only couple the voices if independent changes can be measured.
"""
from collections import defaultdict
import numpy as np
from resolve import read,write
from backing import splice,states,model
from echo_vowels import learn,articulate
from harmony import voice_motion,load
from pitch_model import PITCH
def coherent(notes,z,tail,template,G):
    offsets,diagnostic=learn(notes,tail,template,z,'slow')
    if not offsets:return None
    t=G['t'];cycle=diagnostic['beat']
    p=tail['incoming'];q=tail['target']
    def index(s):return min(len(t)-2,int(np.argmin(abs(t-s))))
    table=[]
    for part in tail['starts']:
        events=[e for e in tail['events'] if e['part']==part]
        if len(events)<2:continue
        post=[];info=[]
        for e in events:
            k=index(e['end'])
            bright=G['moves'][k]
            bass=G['rank'][:,:max(1,p-32)]
            movement=np.maximum(0,bass[k]-bass[max(0,k-1)]).sum()
            coherence=np.sum(np.maximum(0,bass[k]-.36)*G['attack'][k,:bass.shape[1]])
            post.append(bright+.38*movement+.26*coherence)
            info.append((e['start'],e['end'],float(bright),float(movement)))
        table.append((np.quantile(post,.27)+np.mean(post),part,info))
    table.sort(reverse=True)
    if not table or table[0][0]<3.2:return None
    score,part,info=table[0]
    rows=[]
    for j,(u,v,_,_) in enumerate(info):
        end=info[j+1][0] if j+1<len(info) else u+np.median(np.diff([e[0] for e in info]))
        if end>tail['end']:end=tail['end']
        # Prefer the nearest acoustic change to the expected dominant pulse.
        n=len(offsets)
        proposed=[u,v]+[v+d*cycle for d in offsets if v+d*cycle<end-.35*cycle]
        onset=[index(h) for h in proposed[:2]]
        for x0 in proposed[2:]:
            candidates=np.flatnonzero((abs(t[:-1]-x0)<.68*cycle)&(t[:-1]>t[onset[-1]]+.4*cycle))
            if not len(candidates):continue
            value=G['moves'][candidates]*.66+G['ac_cue'][candidates]-.63*((t[candidates]-x0)/cycle)**2
            onset.append(int(candidates[value.argmax()]))
        cuts=onset+[index(end)]
        rows.append([(a,b) for a,b in zip(cuts,cuts[1:]) if b>a])
    return dict(time=t,part=part,score=score,cycle=cycle,rows=rows,table=table,offsets=offsets)
def synchronous(notes,z,tail,template,g,mode='vote'):
    key=coherent(notes,z,tail,template,g)
    if key is None:return notes,{}
    rows=key['rows'];p=tail['incoming']
    t=key['time'];span=max(len(r) for r in rows)
    field=defaultdict(list)
    for row in rows:
        for i,(a,b) in enumerate(row):
            field[i].append(g['rank'][a:b].mean(0))
    mean={i:np.mean(r,axis=0) for i,r in field.items()}
    low=g['rank'].copy()
    low[:,PITCH>=p]*=.40
    for row in rows:
        for j,(a,b) in enumerate(row):
            score=low[a:b].mean(0)
            prop=mean[j].copy()
            prop[PITCH>=p]*=.40
            if mode in ('vote','light','held','pairs','clock'):
                w=.32 if mode in ('vote','clock') else .15
                low[a:b]=(score*(1-w)+prop*w)+.053*(prop>.54)
            elif mode=='common':low[a:b]=score*.35+prop*.65+.04*(prop>.56)
            elif mode=='all':low[a:b]=score+.048*(prop>.59)
    # Dynamic program across complete low tuples. A shared gesture
    # changes the same voices together, with a penalty for dropped tones.
    variant={**g,'rank':low}
    path=[(0.,(),(),None)]
    for row in rows:
        for k,(a,b) in enumerate(row):
            now=[]
            for prior,B,T in states(variant,a,b,.37):
                strength=.16 if mode=='light' else .39
                prior-=strength*abs(len(B)-2)+strength*abs(len(T)-2)
                moves=[s-.56*(voice_motion(u,B)+voice_motion(v,T)) for s,u,v,_ in path]
                j=np.argmax(moves)
                now.append((moves[j]+prior*np.sqrt(b-a),B,T,((a,b,B,T,k),path[j][3])))
            path=sorted(now,key=lambda n:-n[0])[:21]
    pairs=[];here=path[0][-1]
    while here:
        nextrow,here=here
        pairs.append(nextrow)
    pairs.reverse()
    if not pairs or np.mean([len(B)+len(T) for a,b,B,T,k in pairs])<2.6:return notes,{}
    new=[]
    for a,b,B,T,k in pairs:
        if (mode=='held' and k==0) or (mode=='pairs' and k==len(key['offsets'])):
            merge=True
        else:merge=False
        for sec,stack in zip('BT',(B,T)):
            for m in stack:
                old=next((r for r in new if r['end']==t[a] and r['midi']==m and r['part']==sec),None)
                if merge and old:
                    old['end']=float(t[b])
                else:new.append(dict(part=sec,midi=int(m),start=float(t[a]),end=float(t[b])))
    lo,hi=float(t[pairs[0][0]]),float(t[pairs[-1][1]])
    output=splice(notes,new,lo,hi)
    return output,dict(section=key['part'],strength=float(key['score']),lo=lo,hi=hi,
                       pattern=[(round(float(t[a]),2),B,T) for a,b,B,T,k in pairs])
if __name__=='__main__':
    z=load();g=model(read('restored_s'),z)
    notes=read('contour_sound_s');tails=read('chorus_r_trace')['tails'];tpl=read('upper_i_trace')['template']
    notes,d=articulate(notes,z,tails,tpl,'slow')
    for tail in tails:
        for mode in ('off','vote','light','held','pairs','common','all'):
            out,diag=synchronous(notes,z,tail,tpl,g,mode)
            print(mode,len(out),diag if mode=='vote' else '')
            write('rhy_'+mode,out)
