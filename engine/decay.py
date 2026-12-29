"""Separate new vowel changes from lingering pitches in a final overlap.
Only run if an independent, last changing low pitch is followed by a
long convergence on a shared pitch. Use a robust peak-to-floor envelope.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import find_peaks
from resolve import read,write,segment,overlap
from echo_vowels import learn

def relax(notes,z,tails,template,level=1.40,duet=False,keep=True):
    out=list(notes);log=[]
    for tail in tails:
        q,p=tail['target'],tail['incoming']
        beat=tail['beat']
        if not 32<=q-12<=72:continue
        offs,info=learn(notes,tail,template,z,'slow')
        for e in tail['events']:
            if 'spatial_alternative' not in e or e['part'] not in ('B','T'):continue
            fresh=[n for n in out if n['part']==e['part'] and n['midi']==q and abs(n['start']-e['end'])<.35*beat]
            if len(fresh)!=1:continue
            last=fresh[0]
            if last['end']-last['start']<5*beat:continue
            head=last['start']
            # A held upper note can be misidentified as a second moving
            # voice. Test the neighboring lower octave before the pickup.
            incoming=sorted((n for n in out if n['part']==e['part'] and n['midi']==p and
                           e['start']-beat<=n['start'] and n['end']<=head+.12 and n['end']>e['start']-.03),key=lambda n:n['start'])
            if not incoming:continue
            edge=incoming[0]['start']
            connected=all(v['end']>=w['start']-.08 for v,w in zip(incoming,incoming[1:]))
            if not connected:continue
            united=dict(incoming[0],end=head)
            if len(incoming)>1:
                out=[n for n in out if n not in incoming]
                out.append(united)
            before=[n for n in out if n['part']==e['part'] and n['midi']==q and
                   n['start']<edge-.36*beat and abs(n['end']-edge)<1.2*beat]
            repl=[]
            for n in before:
                low=next((u for u in out if u['part'] in ('B','T') and u['part']!=e['part'] and u['midi']==q-12 and overlap(n,u)>.48*(n['end']-n['start'])),None)
                if not low:continue
                if float(np.mean(z['score'][segment(n),q-12-32]))<.54:continue
                if any(u['midi']==q-12 and u['part']==e['part'] and overlap(u,n)>.0 for u in out):continue
                change=dict(n,midi=q-12,end=edge)
                out.remove(n)
                if keep:out.append(change)
                repl.append(change)
            share=None
            if duet and repl:
                active=[u for u in out if u['part']=='B' and u['midi']==q-12 and abs(u['end']-edge)<1.12*beat]
                if len(active)==1:
                    # A second section could join the still audible pickup, but the
                    # exact number of singers on its fundamental is unresolved.
                    v=active[0]
                    if v['start']<edge-.5*beat and p<=q and e['tone']>.83 and e['pickup']>.8:
                        out.remove(v)
                        out.append(dict(v,end=edge))
                        share=dict(united,part='B')
                        out.append(share)
            changes=[]
            if offs and level is not None:
                ix=np.arange(round(head/.04),min(round(last['end']/.04),len(z['power'])))
                if len(ix)>20:
                    env=20*np.log10(z['power'][ix,q-32,:6]+.05)
                    v=smooth(env-env[:,:1],max(1.,beat*3.1),axis=0)
                    velocity=smooth(np.sqrt(np.mean(np.gradient(v,axis=0)**2,axis=1)),max(1.,beat*2.5))
                    obs=velocity/np.maximum(.12,np.median(velocity))
                    peaks,_=find_peaks(obs,distance=max(2,round(beat*.65/.04)))
                    limit=max(offs)*info['beat']+beat*.65
                    for i in peaks:
                        t=float(.04*ix[i])
                        if min(abs(t-head-off*info['beat']) for off in offs)>.52*beat:continue
                        if not beat*.65<t-head<limit or last['end']-t<.65*beat or obs[i]<level:continue
                        if changes and t-changes[-1]<.68*beat:continue
                        changes.append(round(t,3))
                    if changes:
                        out.remove(last);ks=[head]+changes+[last['end']]
                        out.extend(dict(last,start=a,end=b) for a,b in zip(ks,ks[1:]))
            log.append(dict(at=head,merged=incoming,octave=repl,shared_pickup=share,transitions=changes))
    out.sort(key=lambda x:x['start'])
    return out,log
if __name__=='__main__':
    from harmony import load
    import canon_z
    from resolve import W
    z=load();n=read('legato')
    n,_=canon_z.infer(n,W)
    tails=read('chorus_r_trace')['tails'];tpl=read('upper_i_trace')['template']
    for t in (None,1.32,1.65,2.0,2.4):
        for duo in (False,True):
            out,r=relax(n,z,tails,tpl,t,duo)
            key=str(round((t or 0)*100))+'_'+str(int(duo))
            print(key,len(out),str(r[0]['transitions']) if r else 'inactive')
            write('end'+key,out)
