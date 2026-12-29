# Model provenance and optional training

Running Choir Lab needs only the included numeric weights, NumPy and SciPy. Training is optional. The training programs synthesize independent spectra and oscillator mixtures with known source events. They do not require the development recordings or printed scores. Aggregate development scores informed method and checkpoint selection.

| Runtime array in `engine/` | Source data | Training code |
|---|---|---|
| `pitch_model.npz`, `wide.npz`, `sustain.npz` | Random collections of harmonic peaks | [train_pitch.py](train_pitch.py), [train_wide.py](train_wide.py), [train_sustain.py](train_sustain.py) |
| `acoustic.npz` | Independent simulated sonorities | [train_sonority.py](train_sonority.py) |
| `voicing_ab.npz` | Synthetic harmonic groups, competing partials and attacks | [synth_ab.py](synth_ab.py), [generate_ab.py](generate_ab.py), [train_ab.py](train_ab.py) |
| `chamber.npz` | Detuning, phase, harmonic and spatial features | [learn](../learn) |
| `phrasing.npz` | Random simultaneous sources on variable pulses | [sequence](../sequence) |

The separate `learn/chamber.npz` is a copy of the distributed acoustic front end for the optional sequence simulator. The training copy of the feature encoder records the training workflow. Inference uses the copies under `engine/`.

## Recreate the accompanied models

Use a **disposable copy of this repository**. Some training scripts write directly to the engine's parameter files. The test environment used CPU PyTorch 2.7.0 in addition to the two pinned inference dependencies. Generated tensors take substantially more space than the distributed weights.

From the repository root in an environment with those training dependencies, run

```sh
python learn/generate.py learn/study 172933 4096 3
python learn/train.py learn/study learn/chamber.npz --epochs 16 --jobs 4 --channels 56
python sequence/simulate.py sequence/blocks 540191 9216 3
python sequence/learn.py sequence/blocks sequence/phrasing.npz --width 56 --epochs 18 --jobs 4
```

Skip the first two commands to use the bundled chamber weights. The distributed temporal classifier used the checkpoint saved at epoch 12. Its first four shards were held aside for training diagnostics. The exporter checks NumPy inference against the trained network. CPU kernels and library versions may change checkpoint values. These instructions document the process. We have not certified a bitwise retrain.

## Smaller experiments

Each spectral trainer can run by itself, for example `python training/train_pitch.py`. The three spectral trainers replace files under `engine/`. The sonority trainer writes `training/acoustic.npz`. To train the harmonic-group model, run

```sh
python training/generate_ab.py training/groups --count 3200 --jobs 2
python training/train_ab.py training/groups training/voicing_ab.npz
```

To evaluate replacement parameters, copy only the intended files to the scratch copy of `engine/` and run [the public benchmark](../docs/findings.md#reproduce-the-public-tests). Keep the original tag and the baseline predictions. Once you use a test result to choose a checkpoint, the test has become part of development.
