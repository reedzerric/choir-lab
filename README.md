# Choir Lab

Turn a local choir recording into an editable vocal score. Listen to the mix, follow the estimated parts through a crossing in 3D, and fix the notes by ear. Export MusicXML for a notation editor, MIDI for playback, or CSV for analysis.

**[Download the offline demo](https://github.com/reedzerric/choir-lab/releases/download/v4.4.1/Choir-Lab-Demo.html)** · [Source ZIP](https://github.com/reedzerric/choir-lab/archive/refs/tags/v4.4.1.zip) · [Release notes](https://github.com/reedzerric/choir-lab/releases/tag/v4.4.1)

Open the downloaded HTML in a desktop browser. It contains six generated test sounds and the full editor. No Python installation is needed to try it.

**Expect a draft.** Two development recordings scored **70.44%** and **56.58%** strict pitch-and-part F1. The most difficult mistakes are genuine unisons, overlapping harmonics, and deciding which section sang a pitch. The project records the evidence behind each estimate so you can investigate those mistakes.

![Choir Lab showing six generated test chords in a rotatable time, pitch and timbre plot. Staff colors distinguish two soprano lines, alto, tenor and bass.](docs/images/paths.png)

[Findings and failures](docs/findings.md) · [Using the editor](docs/guide.md) · [How it works](docs/architecture.md) · [Training notes](training/README.md) · [Contributing](CONTRIBUTING.md)

## Try it in a few minutes

Download [the source ZIP](https://github.com/reedzerric/choir-lab/archive/refs/heads/main.zip) and extract it, or clone the repository. Open a terminal in the folder containing `run.py`. Use Python 3.11–3.13. The seven small model files are included. Inference uses CPU, NumPy and SciPy. No account, GPU, remote service or model download is required.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

**macOS or Linux**

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo generates 14 seconds of isolated test sounds, analyzes the WAV, freezes the predictions, then opens a local comparison page. Try **Audio pass → Previous**, choose **Differences** and press **Mix → draft → reference**. Compare with **Refined**. At about 2.3 s the tenor has a strong second harmonic. At 4.5 s an independent upper pitch joins the same chord. Can you hear the difference?

If the browser stays closed, open the printed path to `Compare.html`. Use `python demo.py --standalone` to rebuild the one-file demo locally. The switches `--condition wet_mono` and `--no-open` let you test a reverberant mono version or run without a desktop. The demo contains **test signals**. Its score does not estimate accuracy on a real choir.

## Analyze a recording

On Windows, double-click **Start.cmd** and select a file and a parent directory. The chooser requires Tk. For the command line, use the virtual environment's Python. On Windows substitute `.\.venv\Scripts\python.exe` for `python` below.

```sh
python run.py "my choir.wav" runs/take-01
python verify.py runs/take-01 --source "my choir.wav"
```

Open **`runs/take-01/Review.html`**. Keep the folder together. Choose a fresh target for each take. A mono or stereo PCM WAV works directly. MP3, FLAC, MP4 and other supported containers need an existing `ffmpeg` executable on PATH. Use local recordings you have permission to analyze.

- Select **3D paths** and compare timbre, brightness, vibrato, stereo balance or staff. Drag to rotate and scroll to zoom.
- Select **Sheet music** to check the estimated key, meter, pulse and downbeat. Select a notehead to edit it. The pitch grid also supports dragging and resizing.
- In **Note review**, sort by **Review priority**. Loop a passage before trusting a suggested staff. **Save edits** retains your project. **Export MusicXML** writes the current score.
- If you have a separately aligned reference, run `python evaluate.py runs/take-01 reference.csv`. Open **Compare.html** to audition missing and extra notes. [Prepare a reference](docs/guide.md#compare-with-an-independent-reference).

**Keep run folders private.** They can include your original mix, filtered audio, reference labels and edits. The repository includes synthetic test generators and aggregate results. It contains no third-party performances, lyrics, page scans, or song transcriptions.

## What the experiments showed

On the more difficult accompanied example, the first transfer reached **8.64% strict F1**. After development it reached **56.58%**. A separate six-clip synthetic test found **no correct solo assignments in 28 attacks**. A universal 90% claim would be misleading. [Read the score definitions, comparisons, and negative results](docs/findings.md).

```sh
python -m unittest discover -s test/controls
python benchmark.py runs/study --jobs 2
```

The second command builds and analyzes 14 repeatable acoustic tests and writes `scores.json`. It takes several minutes. Try `--jobs 1` on a smaller machine. See [the evaluation protocol](docs/findings.md#reproduce-the-public-tests) for the distinction between these tests and the private case studies.

## License

[MIT](LICENSE) covers the original code, bundled model parameters, test generators and documentation. You keep responsibility for the recordings, scores and other material you bring to the tool.
