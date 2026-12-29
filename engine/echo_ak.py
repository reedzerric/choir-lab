"""Resolve a local delay ambiguity in staggered monaural choirs.

Call recover_phase after mono_z.recover_start in upper_i's mono branch.
It changes a detected pair in place only if two opposite duration errors
bracket an independently supported third copy of the same moving phrase.
All arrays describe the current performance.
"""
import numpy as np


def recover_phase(seg, motif, sal, atk, d, fps=25):
    """Return a diagnostic dict if a one-lag phase slip is corrected."""
    gap = int(seg['lag'])
    seq = seg['items']
    checks = seg.get('checks', [])
    if (not gap or len(seq) != len(motif) or len(checks) < 2
            or any(abs(v['delay_seconds']*fps-gap) > .25*gap or
                   v['gain_over_shortest_delay'] < .04 for v in checks)):
        return None
    pitch, start, stop = np.array(seq, dtype=int).T
    if not np.all(start[1:] == stop[:-1]):
        return None
    # Long notes measure tempo more reliably than the noisy boundaries
    # of short vowels. The first and last can be pickups or clipped tails.
    expected = fps*np.array([n['end']-n['start'] for n in motif])
    held = expected > gap
    held[[0,-1]] = False
    if held.sum() < 5:
        return None
    actual = stop-start
    tempo = np.median(actual[held]/expected[held])
    error = (actual - tempo*expected)/gap
    # A late segment makes the preceding hold too long and its own
    # final hold too short. The total duration barely changes.
    edges = np.flatnonzero(held & (abs(error) > .5))
    candidates = []
    for a,b in zip(edges, edges[1:]):
        if (b-a < 5 or not .5 < error[a] < 1.5 or not -1.5 < error[b] < -.5
                or abs(error[a]+error[b]) > .5 or actual[a]-gap < .5*tempo*expected[a]):
            continue
        lo,hi = int(a+1), int(b+1)
        if len(set(pitch[lo:hi])) < 3:
            continue
        # Three copies are possible in the mix. The middle two fit in
        # both solutions. Compare the independent outer copies only.
        if start[lo]-gap < 4 or stop[b]+2*gap+4 >= len(sal):
            continue
        proof = []
        for shift in (-gap, 0, gap, 2*gap):
            lines = []
            for p,t,u in seq[lo:hi]:
                j,x,y = p-32,t+shift,u+shift
                lines.append([sal[x:y,j].mean(),d['evidence'][x:y,j].mean(),
                              d['raw'][x:y,j].mean(),atk[x-4:x+5,j].max()])
            proof.append(lines)
        level, ev, raw, attack = np.array(proof).transpose(2,0,1)
        if (min(level[:3].mean(1)) < .7 or min(ev[:3].mean(1)) < .67
                or np.min(ev[0]) < .36 or level[0].mean()-level[-1].mean() < .15
                or raw[0].mean()-raw[-1].mean() < .15):
            continue
        # Require new attacks along the recovered line, including
        # distinct notes not already played by either original path.
        fresh = []
        for k in range(lo,hi):
            t = start[k]-gap
            occupied = any(np.any((pitch == pitch[k]) & (start+z < t+4)
                                  & (stop+z > t-4)) for z in (0,gap))
            if not occupied and attack[0,k-lo] > .4 and raw[0,k-lo] > .4:
                fresh.append(k)
        if len(fresh) < 3 or fresh[-1]-fresh[0] < .33*(hi-lo):
            continue
        candidates.append(dict(first=lo,stop=hi,independent_attacks=fresh,
                                duration_errors=[round(float(error[z]),3) for z in (a,b)],
                                support=[round(float(v),3) for v in level.mean(1)],
                                raw=[round(float(v),3) for v in raw.mean(1)]))
    if not candidates:
        return None
    times = np.r_[start,stop[-1]]
    for change in candidates:
        times[change['first']:change['stop']] -= gap
    seg['items'] = [(int(p),int(b),int(c)) for p,b,c in zip(pitch,times,times[1:])]
    return dict(tempo_ratio=round(float(tempo),4), delay_seconds=gap/fps, edits=candidates)
