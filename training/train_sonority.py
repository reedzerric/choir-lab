"""Regenerate acoustic.npz offline with synthetic spectra and a small MLP.

Run beside sonority_s.py or place this file in the sdev subdirectory. Training
uses PyTorch on one CPU thread, NumPy and SciPy. Inference has no PyTorch
dependency. No user or evaluation audio is used in this training procedure.
"""

from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
import torch.nn as nn

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'engine'))
import sonority_s as s


def draws(rng):
    n_notes = rng.choice(
        [2, 3, 4, 5, 6, 7, 8, 9], p=[0.03, 0.09, 0.18, 0.22, 0.21, 0.15, 0.09, 0.03]
    )
    low = rng.integers(32, 46)
    up = rng.integers(70, 85)
    choices = np.arange(low, up + 1)
    notes = [rng.integers(low, min(low + 10, up - 6))]
    while len(notes) < n_notes:
        m = rng.choice(choices)
        if rng.random() < 0.22:
            m = rng.choice(notes) + rng.choice([12, 12, 19, 24])
            if m > up:
                continue
        if m in notes:
            continue
        notes.append(m)
    return np.array(sorted(notes))


def make(rng):
    ids = draws(rng)
    n = len(ids)
    voices = rng.integers(1, 5)
    nh = rng.integers(8, 27)
    h = np.arange(1, nh + 1)
    df = 1.0
    base = s._hz(ids + rng.normal(scale=0.048, size=n))
    vib = base[:, None] * np.exp2(rng.normal(scale=0.003, size=(n, voices)))
    freqs = vib[:, :, None] * h[None, None, :]
    tone = rng.uniform(0.5, 0.95)
    roll = rng.uniform(5, 18)
    env = np.exp(-h / roll) / h ** (tone + rng.normal(scale=0.1, size=(n, 1)))
    gain = rng.uniform(-5, 2, size=n)
    weak = rng.random(n) < 0.14
    gain[weak] -= rng.uniform(9, 18, size=weak.sum())
    env *= np.power(10.0, gain[:, None] / 20)
    pan = rng.uniform(-0.69, 0.69, size=n)
    if rng.random() < 0.85:
        formant1 = np.exp(
            -0.5 * ((freqs[:, 0] - rng.uniform(330, 850, size=(n, 1))) / rng.uniform(45, 190)) ** 2
        )
        formant2 = np.exp(
            -0.5
            * ((freqs[:, 0] - rng.uniform(1010, 2400, size=(n, 1))) / rng.uniform(80, 380)) ** 2
        )
        formant3 = np.exp(
            -0.5
            * ((freqs[:, 0] - rng.uniform(2300, 3450, size=(n, 1))) / rng.uniform(160, 490)) ** 2
        )
        env *= (
            1
            + rng.uniform(0.45, 3.8, size=(n, 1)) * formant1
            + rng.uniform(0.3, 2.8, size=(n, 1)) * formant2
            + rng.uniform(0.3, 1.7, size=(n, 1)) * formant3
        )
    env *= np.exp(rng.normal(scale=rng.uniform(0.10, 0.37), size=(n, nh)))
    env[rng.random(n) < 0.14, 0] *= rng.uniform(0.12, 0.48)
    amp = (env[:, None, :] * np.exp(rng.normal(scale=0.16, size=(n, voices, nh)))) ** 2
    relwidth = rng.uniform(0.0015, 0.007)
    ww = 0.71 + relwidth * freqs
    j = np.arange(-5, 6)
    spread = np.where(np.abs(j[None, None, None, :]) < 3.5, 1.0, 0.066)
    freqs = np.minimum(
        8190, np.maximum(4, freqs[..., None] + ww[..., None] * 0.46 * j[None, None, None, :])
    )
    amp = amp[..., None] * spread * np.exp(-0.5 * (0.5 * j) ** 2)
    amp[freqs >= 7800] = 0
    pan = np.clip(
        pan[:, None, None] + rng.normal(scale=rng.uniform(0.02, 0.24), size=(n, 1, nh)), -0.93, 0.93
    )
    arr = []
    for side in [-1.0, 1.0]:
        p = np.bincount(
            np.round(freqs).astype(int).ravel(),
            weights=(amp * (1 - side * pan[..., None])).ravel(),
            minlength=8001,
        )[:8001]
        p = gaussian_filter1d(p, 0.73)
        p = p + rng.uniform(0.0000006, 0.00009) * p.max() * rng.random(len(p)) * (
            1 / (1 + np.arange(len(p)) * 0.007)
        )
        arr.append(p)
    yy = np.array(arr).T
    if rng.random() < 0.45:
        yy = yy.mean(axis=-1, keepdims=True)
    return s.Spectrum(0.0, 1.0, df, yy, rng.normal(scale=2.8)), ids


def generate(num=5500):
    rng = np.random.default_rng(1208)
    feats = []
    lab = []
    start = time.time()
    for i in range(num):
        spec, notes = make(rng)
        feat = s._evidence(spec)
        y = np.isin(s._NOTES, notes)
        keep = (feat[:, 0] > 0.01) | (feat[:, 2] > 0.02) | y
        feats.extend(feat[keep].astype(np.float32))
        lab.extend(y[keep])
        if i % 500 == 499:
            print("Done", i + 1, "in", time.time() - start, flush=True)
    return np.array(feats), np.array(lab)


def train():
    torch.set_num_threads(1)
    torch.manual_seed(1834)
    feats, targets = generate()
    X = torch.tensor(feats, dtype=torch.float32)
    y = torch.tensor(targets[:, None], dtype=torch.float32)
    mean = X.mean(0)
    std = X.std(0).clamp_min(0.05)
    X = ((X - mean) / std).clamp(-5, 5)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 18), nn.Tanh(), nn.Linear(18, 8), nn.Tanh(), nn.Linear(8, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for epoch in range(28):
        if epoch == 20:
            opt.param_groups[0]["lr"] = 0.002
        for k in torch.randperm(len(X)).split(448):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(X[k]), y[k])
            loss.backward()
            opt.step()
        if epoch % 5 == 4:
            with torch.no_grad():
                p = net(X) > 0
                print(
                    "epoch",
                    epoch + 1,
                    "fit",
                    float(2 * (y * p).sum() / (y.sum() + p.sum())),
                    flush=True,
                )
    out = {"mean": mean.numpy(), "std": std.numpy()}
    for i, layer in enumerate(net[::2]):
        out["w%d" % i] = layer.weight.detach().numpy().T
        out["b%d" % i] = layer.bias.detach().numpy()
    np.savez(here / "acoustic.npz", **out)


if __name__ == "__main__":
    train()
