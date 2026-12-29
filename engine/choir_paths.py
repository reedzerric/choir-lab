"""Dense-chord, connected and separated passage specialists."""
from resolve import read,write,W
from fusion import join
from stationary import route
from backing import splice
from echo_chords import synchronous
import fluid_y,cantus_t,legato,middle_w,together,pulse_v

def replacement(upper,motion,low,areas):
    combined=motion
    for a,b in areas:
        revised=[dict(n,start=max(a,n['start']),end=min(b,n['end'])) for n in low if n['start']<b and n['end']>a]
        combined=splice(combined,revised,a,b)
    return join(upper,combined)

def finish(notes,z):
    reps=read('upper_i_trace')['repetitions']
    if not reps:return notes,{},[]
    high,branch=middle_w.infer(notes,W,'divisi')
    synchronized,art=together.cooperate(high,reps,z['beats'],z,'voice')
    return synchronized,branch,art

def sequence(connected,z):
    start,decision=route(W/'choir.wav',connected,z)
    if decision['mode']=='separated':
        from voicing_ab import infer
        start,decision['temporal']=infer(start,W,decision)
        write('continuous',connected)
        return start,decision
    if read('upper_i_trace')['repetitions']:
        write('continuous',connected)
        decision['reason']='coherent independent returns of a measured phrase'
        return connected,decision
    general,stats=fluid_y.infer(W)
    write('continuous',general)
    decision['continuity']=stats
    use=stats.get('applicable',False)
    if (stats.get('mean_acoustic_score',0)>.84 and stats.get('moving_fraction',0)>.25 and
        stats.get('connected_fraction',0)>.58 and stats.get('active_s',0)>1.):
        use=True
    if use and general:
        decision['reason']='sustained changing pitch trajectories'
        return general,decision
    return connected,decision

def process(fork,motion,z,tails,tpl,g):
    inputs=cantus_t.load(W)
    low_notes,summary=cantus_t.compute(inputs)
    write('cantus_t',low_notes)
    write('cantus_t_trace',summary)
    areas=summary.get('dense',[])
    combined=replacement(fork,motion,low_notes,areas) if areas else fork
    for tail in tails:
        combined,_=synchronous(combined,z,tail,tpl,g,'pairs')
    write('coupled',combined)
    entries=read('imitator_l_trace')['entries']
    contexts=cantus_t.gather(*inputs) if areas else None
    long,leg=legato.revise(combined,contexts,entries,'natural','full')
    long,roles,extra=finish(long,z)
    wide,_,_=finish(combined,z)
    write('broad',wide)
    write('legato',long)
    out,decision=sequence(long,z)
    timeinfo={}
    if out is long and read('upper_i_trace')['repetitions']:
        out,timeinfo=pulse_v.adjust(out,W,'shared')
    return out,dict(route=decision,accompaniment=leg,middle=roles,participation=extra,timing=timeinfo)
