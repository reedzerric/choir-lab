"""Random test frequencies, with and without a lead, percussion and backing."""
import csv
import math
import numpy as np
from scipy import signal
from scipy.io import wavfile

# Public simulation seeds. No recordings or score files are used.
SEEDS = ['282628d893b238e70be38ff52691b290', 'd793e9e4c63963fa58e1026311bd8d6c', '51ac3905df838dc94ad87c296abc1888', '467913a18540ca1a21e2f70824c82300', 'da8a07fc3079d13b4775bbe8be087906', '9aba3eb5b1748067bc8641693b0dc2e1']


ROLES = "BTAS"
# sample frequency, length, channels, register, hold range, repeat incidence,
# adjacent fusion incidence, solo incidence, rough decay time, reflected level,
# keyboard, plucked bass, burst level in dB relative to all choral sources.
DESIGNS = (
    (32000, 21.2, 2,  0, (1.04, 1.73), .08, .05, .00, .78, .16, -17, None, None),
    (24000, 24.9, 1, -3, ( .88, 1.68), .14, .35, .00, 1.1, .22, -15, -13, None),
    (44100, 22.7, 2,  3, ( .74, 1.48), .66, .08, .28, .64, .15, -14, None, -17),
    (32000, 29.4, 2,  0, (1.10, 2.06), .17, .10, .34, 1.6, .29, -10, -13, -16),
    (24000, 23.6, 1,  1, ( .78, 1.48), .36, .73, .00, 1.3, .22, -13, None, -15),
    (44100, 27.5, 2, -1, ( .68, 1.38), .38, .17, .43, 1.3, .27, -10, -11, -13),
)


def pitch_set(rng, register, fusion):
    """Sample simultaneous oscillator banks with ordered, bounded fundamentals."""
    pair = int(rng.integers(3)) if rng.random() < fusion else -1
    separation = int(rng.choice([0, 12])) if pair >= 0 else None
    for _ in range(5000):
        base = int(rng.integers(41, 53)) + register
        gaps = rng.choice([3, 4, 5, 7, 8, 9, 12], size=3,
                          p=[.12, .17, .20, .21, .11, .10, .09])
        if pair >= 0:
            gaps[pair] = separation
        freqs = [base] + [base + int(v) for v in np.cumsum(gaps)]
        limits = ((38, 55), (47, 63), (53, 70), (60, 79))
        if not all(a <= n <= b for n, (a, b) in zip(freqs, limits)):
            continue
        if not 64 + register <= freqs[3] <= 76 + register:
            continue
        close = sum((n - m) % 12 in (1, 11) for i, n in enumerate(freqs) for m in freqs[:i])
        if close and rng.random() > .17:
            continue
        return dict(zip(ROLES, freqs))
    raise ValueError("Unreachable register configuration")


def plan(rng, design, index):
    sr, length, _, shift, span, repeats, fuse, solo, *_ = design
    cells, events = [], []
    t = rng.uniform(.39, .70)
    while t + .59 < length - .8:
        pitches = pitch_set(rng, shift, fuse)
        width = min(rng.uniform(*span), length - .69 - t)
        if rng.random() < solo:
            pitches["V"] = int(rng.choice([n for n in range(57, 77)
                                           if all(abs(p-n) >= 2 for p in pitches.values())]))
        cells.append((t, t+width, pitches))
        t += width + rng.choice([0., rng.uniform(.16, .42)], p=[.85, .15])
    held_through = {}
    for i, (t, u, pitches) in enumerate(cells):
        vowel = int(rng.integers(5))
        drop = str(rng.choice(list(ROLES))) if rng.random() < .27 else ""
        repeat = rng.random() < repeats
        n = min(4, max(2, int((u-t) / rng.uniform(.29, .46)))) if repeat else 1
        for part, midi in pitches.items():
            if part == drop or held_through.get(part, -1) >= i:
                continue
            stop = u
            if (index in (1, 3, 5) and not repeat and i+1 < len(cells)
                    and cells[i+1][0] - u < .08 and part in ROLES and rng.random() < .15):
                later = cells[i+1][2]
                k = ROLES.index(part)
                if ((k == 0 or later[ROLES[k-1]] < midi) and
                        (k == 3 or later[ROLES[k+1]] > midi) and
                        not any(j == i+1 for j in held_through.values())):
                    stop = cells[i+1][1]
                    held_through[part] = i+1
            divisions = n if rng.random() < .70 else 1
            for s in range(divisions):
                a = t + (stop-t)*s/divisions
                b = t + (stop-t)*(s+1)/divisions
                a += rng.uniform(.003, .033) + (rng.uniform(.04, .14) if index == 3 and s == 0 else 0.)
                b -= rng.uniform(.022, .060) if divisions > 1 else rng.uniform(.036, .096)
                if b-a < .16:
                    continue
                # The acoustic target is the nominal interval of pitched excitation.
                onset, offset = round(a*sr)/sr, round(b*sr)/sr
                events.append((dict(part=part, midi=midi, start=onset, end=offset),
                               vowel if s == 0 else int(rng.integers(5))))
    events.sort(key=lambda x: (x[0]["start"], x[0]["part"]))
    return events, cells


def power(x):
    return max(1e-10, np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def smooth_noise(rng, time, spacing):
    grid = np.arange(-.1, time[-1]+spacing+.1, spacing)
    return np.interp(time, grid, rng.standard_normal(len(grid))).astype(np.float32)


def band_noise(rng, size, sr, lo, hi):
    sos = signal.butter(2, [lo, hi], btype="bandpass", output="sos", fs=sr)
    x = signal.sosfilt(sos, rng.standard_normal(size)).astype(np.float32)
    return x / power(x)


def place(bus, offset, wave, pan=0.):
    begin = max(0, offset)
    end = min(len(bus), offset+len(wave))
    if end > begin:
        v = wave[begin-offset:end-offset]
        bus[begin:end, 0] += math.sqrt(1-pan) * v
        bus[begin:end, 1] += math.sqrt(1+pan) * v


def envelope(t, attack, release):
    return (np.sin(1.5707963 * np.minimum(1, t/attack)) ** 2 *
            np.sin(1.5707963 * np.minimum(1, (t[-1]-t)/release)) ** 2)


def voiced(rng, sr, count, note, vowel, tract, cents, brightness, vib):
    t = np.arange(count, dtype=np.float32) / sr
    f0 = 440 * 2. ** ((note-69)/12)
    pitch = (cents + rng.normal(0, 4) + 5*smooth_noise(rng, t, .185) +
             1.7*smooth_noise(rng, t, .014) +
             rng.uniform(-37, 16)*np.exp(-t/.056) +
             rng.uniform(-12, 9)*(t/t[-1]) ** 3 +
             vib * np.minimum(1, t/.23) *
             np.sin(rng.uniform(4.6, 6.2)*2*np.pi*t + rng.uniform(0, 6.28)
                    + .29*smooth_noise(rng, t, .105)))
    phase = np.cumsum(np.exp2(pitch/1200), dtype=np.float64)
    phase = (phase * (2*np.pi*f0/sr) + rng.uniform(0, 6.28)).astype(np.float32)
    k = np.arange(1, min(55, int(8800/f0))+1)
    freq = k*f0
    formants = np.array([(715, 1180, 2490), (382, 2010, 2590),
                         (500, 940, 2450), (329, 2190, 2910),
                         (354, 803, 2290)][vowel])*tract
    formants *= rng.uniform(.965, 1.035, size=3)
    weights = np.ones(len(k)) * .37
    for fc, w, gain in zip([*formants, 3120*tract, 4270*tract],
                           [83, 116, 149, 207, 324], [6.8, 5.4, 4.8, 3.1, 1.45]):
        weights += gain/(1 + ((freq-fc)/(w*tract))**2)
    weights *= np.exp(-freq/7200) / k**brightness
    weights *= rng.uniform(.89, 1.11, len(k))
    weights[0] += .38
    offsets = rng.uniform(-.85, .85, len(k))
    wave = np.zeros(count, dtype=np.float32)
    for h, amp, shift in zip(k, weights, offsets):
        wave += np.float32(amp) * np.sin(phase * float(h) + float(shift))
    wave /= power(wave)
    wave += band_noise(rng, count, sr, 750, 7100) * rng.uniform(.012, .036)
    swell = .98 + .13*np.sin(t * rng.uniform(3, 6) + rng.uniform(0, 6.28))
    return (wave * envelope(t, rng.uniform(.026, .086), rng.uniform(.038, .097)) *
            np.clip(swell + .045*smooth_noise(rng, t, .063), .65, 1.28))


def chorus(rng, sr, events, size, index):
    bus = np.zeros((size, 2), dtype=np.float32)
    members = {}
    for part, tract, pos in zip("BTASV", (.92, .99, 1.10, 1.17, 1.06),
                                (.42, .17, -.18, -.47, 0.)):
        n = 1 if part == "V" else [3, 2, 2, 3, 2, 3][index]
        members[part] = [
            (tract * rng.uniform(.97, 1.04), rng.normal(0, 6),
             rng.uniform(1.00, 1.33) + ([.01, .14, -.11, 0., .04, -.05][index]),
             rng.uniform(8, 22), pos + rng.uniform(-.1, .1), rng.uniform(.91, 1.12))
            for _ in range(n)]
    for event, vowel in events:
        part = event["part"]
        start, end = round(sr*event["start"]), round(sr*event["end"])
        gain = rng.uniform(.74, 1.13) * (1.63 if part == "V" else 1.)
        gain *= .93 + .16*np.sin(start/sr*1.22)
        for tract, cent, brightness, vib, pan, level in members[part]:
            a = start + round(sr*rng.uniform(-.013, .013))
            b = end + round(sr*rng.uniform(-.015, .014))
            wave = voiced(rng, sr, b-a, event["midi"], vowel, tract, cent, brightness, vib)
            place(bus, a, wave * gain * level/math.sqrt(len(members[part])), pan)
        if rng.random() < .6:
            n = round(sr*rng.uniform(.029, .119))
            hiss = band_noise(rng, n, sr, rng.uniform(1050, 3600), 8400)
            place(bus, start-n+round(.007*sr), np.hanning(n)*hiss*rng.uniform(.03, .13),
                  members[part][0][-2])
    return bus


def interfering(rng, sr, size, cells, mode):
    bus = np.zeros((size, 2), dtype=np.float32)
    for a, b, pitches in cells:
        if rng.random() < .15:
            continue
        attacks = 1 + int(mode != "low" and rng.random() < .54) + int(mode == "burst")
        for j in range(attacks):
            offset = round(sr * (a + rng.uniform(-.12, .09) if j == 0 else rng.uniform(a, b)))
            if mode == "burst":
                length = rng.uniform(.055, .39)
                t = np.arange(round(length*sr), dtype=np.float32)/sr
                lo = float(rng.choice([140, 460, 3900]))
                x = band_noise(rng, len(t), sr, lo, 9200) * np.exp(-t/(length*.19))
                if rng.random() < .48:
                    x += 2.2*np.sin(2*np.pi*(58*t+2.8*(1-np.exp(-t/.025))))*np.exp(-t/.066)
                x *= envelope(t, .001, .016)
            else:
                low = mode == "low"
                length = rng.uniform(.48, 1.47) if low else rng.uniform(.78, 2.51)
                t = np.arange(round(length*sr), dtype=np.float32)/sr
                note = (pitches["B"]-12 if low else
                        int(rng.choice([pitches["T"], pitches["A"]+12, rng.integers(46, 80)])))
                f = 440*2.**((note-69)/12)
                x = np.zeros(len(t), dtype=np.float32)
                stretch = rng.uniform(.000075, .00055) * (.15 if low else 1.)
                for k in range(1, 18):
                    h = k*f*math.sqrt(1 + k*k*stretch)
                    if h > 9650:
                        break
                    x += (np.sin(2*np.pi*h*t + rng.uniform(-2, 2)) *
                          np.exp(-t*(1+.23*k)/(.53*length)) * rng.uniform(.7, 1.2)/k**.96)
                x += .16*band_noise(rng, len(t), sr, 310, 6300)*np.exp(-t/.009)
                x *= envelope(t, .004, .052)
            place(bus, offset, x*rng.uniform(.69, 1.22),
                  rng.uniform(-.59, .59) if mode != "low" else .04)
    return bus


def render(seed, design, index, path):
    sr, duration, channels, *_, decay, wetness, keys, low, burst = design
    rng = np.random.default_rng(int(seed, 16))
    count = round(duration*sr)
    events, cells = plan(rng, design, index)
    choir = chorus(rng, sr, events, count, index)
    mix = choir / power(choir)
    for typ, db in [("key", keys), ("low", low), ("burst", burst)]:
        if db is not None:
            mask = interfering(rng, sr, count, cells, typ)
            mix += mask * (10**(db/20)/power(mask))
    wet = np.zeros_like(mix)
    for c in range(2):
        n = round(sr*decay)
        t = np.arange(n, dtype=np.float32)/sr
        impulse = band_noise(rng, n, sr, 113, 4870)*np.exp(-6.91*t/decay)
        impulse[:round(sr*.016)] = 0
        for delay in rng.uniform(.017, .092, 9):
            impulse[round(sr*delay)] += rng.uniform(-12, 12)
        field = mix[:, c]*.67 + mix[:, 1-c]*.33
        wet[:, c] = signal.fftconvolve(field, impulse, mode="full")[:count]
    mix += (wetness*power(mix)/power(wet))*wet
    mix += rng.standard_normal(mix.shape, dtype=np.float32)*.0013
    if channels == 1:
        mix = mix.mean(axis=1)
    mix[-round(.19*sr):] *= np.linspace(1., 0., round(.19*sr)).reshape((-1,) if channels == 1 else (-1,1))
    mix *= .896/np.max(np.abs(mix))
    assert np.isfinite(mix).all() and .035 < power(mix) < .5
    wavfile.write(path, sr, np.rint(mix * 32767).astype("<i2"))
    return [event for event, _ in events]


def generate(folder):
    for i,(seed, design) in enumerate(zip(SEEDS,DESIGNS,strict=True)):
        name = "backing-%02d" % (i+1)
        events = render(seed,design,i,folder/(name+".wav"))
        with (folder/(name+".csv")).open("w",encoding="utf-8",newline="") as output:
            writer = csv.DictWriter(output,fieldnames=["part","midi","start","end"],lineterminator="\n")
            writer.writeheader()
            writer.writerows(events)
        yield name
