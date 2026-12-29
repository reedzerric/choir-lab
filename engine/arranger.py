"""Blind SATB selection. All times and pitches derive from supplied detections."""
from collections import Counter
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
PARTS = "BTAS"
LIMITS = [(36,58),(46,67),(53,75),(58,84)]
SCALES = [{(k+d)%12 for d in (0,2,4,5,7,9,11)} for k in range(12)]

def duration(x):
    return x["end"] - x["start"]

def evidence(notes):
    # Vote for local scales with sustained reliable notes. Soft voting admits
    # modal ambiguity, modulation, and occasional chromatic tones.
    weights = [min(1.4,duration(x)) * (x["note_score"]/70)**2 *
               (1 if x["keep"] else .35) for x in notes]
    for i,x in enumerate(notes):
        hist = [0.0]*12
        for j,y in enumerate(notes):
            delta = abs(x["start"]-y["start"])
            if i!=j:
                hist[y["midi"]%12] += weights[j]*(.025 + max(0,1-delta/14))
        votes = [sum(hist[p] for p in s) for s in SCALES]
        probs = [math.exp((v-max(votes))*1.5) for v in votes]
        tonal = sum(p for s,p in zip(SCALES,probs) if x["midi"]%12 in s)/sum(probs)
        ind = x["independence"]
        confidence = ((x["note_score"]-49)/18 + (x["pitch_score"]-78)/45
                      + (.24 if ind is None else (ind-53)/32)
                      + (.20 if x["keep"] else -.80) + 1.65*(tonal-.52))
        length = duration(x)
        base = confidence + .95*math.log(min(length,1.6)/.42)
        yield [(v, base + .58*math.log((x[part]+3)/(x["part_score"]+3)))
               for v,part in enumerate(PARTS)
               if LIMITS[v][0]<=x["midi"]<=LIMITS[v][1]]

def transition(notes, state, x, v):
    score = 0.
    for w,j in enumerate(state):
        if j<0:
            continue
        y = notes[j]
        gap = x["start"]-y["end"]
        leap = abs(x["midi"]-y["midi"])
        if v==w:
            if gap < -min(.245,duration(y)*.43):
                return None
            proximity = max(0.,1-max(0.,gap)/1.7)
            score += proximity*(.55-.16*max(0,leap-2)*(0.65 if v==0 else 1))
            if gap < -.035:
                score += 2.3*gap
            if x["path"]==y["path"] and leap<=5:
                score += .3
        elif gap < -.035:
            if leap==0 or (v-w)*(x["midi"]-y["midi"])<0:
                return None
            overlap = min(-gap,duration(x))
            factor = min(1,overlap/.2)
            # A simultaneous near-unison often reflects a pitch tracking split.
            if leap==1:
                score -= 3.25*factor
            else:
                score += factor*(.05,-.78,-.29,.21,.21,.12,-.30,.17,.17,.17,-.18,-.68)[leap%12]
            if abs(x["start"]-y["start"])<.09:
                score += .13
            if abs(v-w)==1 and leap>12 and w*v:
                score -= .13*(leap-12)
    return score

def arrange(notes, width=128):
    notes = sorted(notes,key=lambda x:(x["start"],x["midi"]))
    # Each state remembers the last detection for each singer. A linked
    # history avoids copying every selection on every beam expansion.
    beam = {(-1,)*4:(0.,None)}
    for i,(x,choices) in enumerate(zip(notes,evidence(notes))):
        nxt = beam.copy()
        for state,(score,history) in beam.items():
            for v,quality in choices:
                bonus = transition(notes,state,x,v)
                if bonus is None:
                    continue
                value = score+quality+bonus
                updated = state[:v]+(i,)+state[v+1:]
                if value>nxt.get(updated,(-math.inf,None))[0]:
                    nxt[updated] = (value,(i,v,history))
        beam = dict(sorted(nxt.items(),key=lambda item:item[1][0],reverse=True)[:width])
    _,node = next(iter(beam.values()))
    selected = []
    while node:
        i,v,node = node
        selected.append((notes[i],PARTS[v]))
    out,prev = [],{}
    for x,p in reversed(selected):
        if p in prev:
            prev[p]["end"] = min(prev[p]["end"],x["start"])
        row = dict(start=x["start"],end=x["end"],midi=x["midi"],part=p)
        out.append(row)
        prev[p] = row
    return out

if __name__=="__main__":
    source = json.loads((ROOT/"blind.json").read_text(encoding="utf-8-sig"))
    out = arrange(source)
    assert all(any(n["start"]==x["start"] and n["midi"]==x["midi"] and
                   n["start"]<n["end"]<=x["end"] for x in source) for n in out)
    for p in PARTS:
        voice = [n for n in out if n["part"]==p]
        assert all(a["end"]<=b["start"] for a,b in zip(voice,voice[1:]))
        print(p,len(voice),round(sum(map(duration,voice)),2),"seconds")
    print(len(out),"of",len(source),"detections")
    (ROOT/"arranger.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
