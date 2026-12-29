# Contributing to Choir Lab

Start with a small repeatable failure. An isolated octave, a voice crossing or a short gap between repeated syllables makes a particularly useful test. The [findings](docs/findings.md) show where the current system struggles.

## Local checks

Set up Python using the [README](README.md). From the repository root, run

```sh
python -m unittest discover -s test/controls
python demo.py runs/smoke --no-open
python verify.py runs/smoke/analysis --source runs/smoke/signals/dry_stereo.wav
python benchmark.py runs/bench --jobs 2
```

Use a new directory for each run. The command-line tools will refuse to replace a previous analysis. For a UI change, manually try edits in the three views. If you already have Playwright and Chrome, the optional browser check also exercises audio, undo, project import, mobile width and exports.

```sh
python portable.py runs/smoke/analysis --comparison
python test/check_player.py runs/smoke/analysis
```

The optional check was exercised with Python Playwright 1.63.0 and local Chrome. It runs headlessly. The runtime itself has no Playwright dependency.

## What makes a useful change

- State which acoustic behavior the change should fix. Explain a case where the change might hurt.
- Report both the old and new raw counts and strict pitch-and-part F1. Include the weakest part. Keep timing and pitch-only diagnostics separate.
- Avoid special cases based on recording names, hashes, artist, timestamps, score cells or expected test outputs. Keep `run.py` and the engine independent from the labels.
- A recording used for tuning is development data. Preserve an untouched evaluation case and label which results were obtained before inspecting it.
- Keep the browser client offline. Preserve manual edits separately from model outputs. Test that a UI change leaves inference intact.

## Sharing an issue

Include the version or commit, operating system, Python and dependency versions, the failing command with personal paths removed, and the last completed stage. Prefer a generator or a small diagnostic signal you made yourself. For UI bugs include steps to reproduce and the browser version.

**Do not attach a private run directory.** A log may include local paths. A review page may contain original note lists and recording metadata. A standalone player embeds the mix and filtered audio. Never upload credentials, music or scans that you do not have permission to distribute.
