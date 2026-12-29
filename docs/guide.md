# A listening and editing workflow

## Start with a WAV

Use an ordinary PCM WAV containing one or two channels. The recording must be at least four seconds long and sampled at 8 kHz or higher. Preserve stereo when possible. A local `ffmpeg` executable is optional for compressed media. The first audio stream is selected. Convert multichannel recordings to the intended mono or stereo mix before analysis.

From the repository root, use the Python interpreter in your virtual environment. For example, after the [Windows setup](../README.md), use `.\.venv\Scripts\python.exe` in place of `python` for each command.

```sh
python run.py "choir rehearsal.wav" runs/rehearsal
```

The target must be new. The engine runs on a CPU and can take a few minutes for a song. Use a short extract first. Save long recordings in separate takes when memory is tight. The output can be several times the size of an uncompressed WAV.

Open `Review.html` inside the generated directory. Opening `player.html` in the source tree directly gives you a template without analysis data.

## Listen before editing

1. Select the **Refined** pass. Play **Recording**, then **Edited notes**. The second option plays simple tones. **Recording + notes** helps reveal misplaced attacks.
2. Choose a four- or eight-second window. Select one part, slow down to 0.75× and enable **Loop window**. The recording remains the mix. **Filtered section** follows frequency bands around the frozen notes of that staff. Its output can include neighboring voices, accompaniment and room bleed.
3. Select **3D paths**. Time runs along X, sounding pitch along Y. Z changes with the selected measurement. Drag the canvas to rotate and scroll to zoom. Try **Staff** before **Timbre**. A singer may change vowels without changing identity. Select **Show previous** for a faint baseline.
4. Select **Note review → Review priority**. Higher numbers mean more reasons to listen. The number is not a probability of error. This queue only contains detected notes. Listen for passages where a whole part is missing too.
5. In **Pitch grid**, drag a note to change pitch and time, or drag its right edge to change the end. Move the cursor inside a note to split it. Use the editor to change the part or enter precise endpoints. Undo and redo work within each pass.

## Turn the draft into notation

Choose **Sheet music**. Check key and meter, then align the first downbeat with the recording. Try half or double tempo when the beat tracker has chosen the wrong pulse. Typing a tempo selects a steady quarter-note rate. The display permits pickups. The inferred settings can be poor on free rhythm and especially on isolated diagnostic sounds.

Select a notehead for editing. Select blank staff space, then choose **Add at cursor**. Compare **Play sheet** with **Edited notes**. The former rounds to a sixteenth-note grid. The latter uses the edited start and end times. Multiple detected pitches on one staff can appear as chords. The score cannot infer all the engraving decisions in a published arrangement.

**Save edits** downloads a project containing the current pass, performance times and notation settings. Reload it using **Load edits** with the same source recording. Browser storage is a convenience. Save a file before moving the run, clearing storage or switching browsers.

| Export | What it retains |
|---|---|
| MusicXML | Current draft on a sixteenth grid, key, meter, clefs, ties and tempo averaged over each measure |
| MIDI | Sounding pitches and performance timing on a fixed time base |
| CSV | Current pitch, staff and performance-time endpoints |
| Project JSON | Current editable notes, selected pass and notation settings |

## Compare with an independent reference

Prepare a UTF-8 CSV independently of the predictions. Give the file a header and one row per section attack. This example shows the same pitch sung by two sections.

```csv
part,midi,start,end
A,60,0.450,1.250
T,60,0.450,1.250
```

Use S, S2, A, T, B, or V for a solo. MIDI integers denote sounding pitch. Start and end are decimal seconds measured from the beginning of the recording, including any leading silence. Merge ties. Keep repeated attacks even when the pitch stays the same. Count a unison once per participating section. Different simultaneous pitches in one section can have separate rows. Exclude the accompaniment.

```sh
python evaluate.py runs/rehearsal my-reference.csv
```

The evaluator checks the prediction hashes before opening the labels. It writes `audit.json` for all passes, `audit_notes.csv` for the recommendation and, when the review was rendered, `Compare.html`. Repeating evaluation replaces these three reports. The aligned labels appear on the same estimated grid as the editable draft. This is a rendering of the CSV. It does not import sheet images or find a performance alignment for you.

Choose **Differences** and use the arrows to move between discrepancies. **Locate** selects the current row. **Mix → draft → reference** plays the same window three ways. Green marks matched notes, gold marks missed labels, red marks extra detections, and blue identifies changes with no frozen score. A wrong pitch or staff normally appears as one missing note and one extra. Use the explicit edit buttons to add a missing attack, remove an extra or adopt matched timing. Undo is available. The metrics describe the original frozen run.

![An early algorithm's red extra notes above the independently generated missing notes in gold, shown on the same grid.](images/differences.png)

## Repeat a run

```sh
python run.py "choir rehearsal.wav" runs/repeat --no-view
python verify.py runs/rehearsal runs/repeat --source "choir rehearsal.wav"
python batch.py local-recordings runs/collection --no-view
```

The verifier checks the source, engine, model, prediction and export hashes. Timestamps and elapsed time in the manifest can vary. Different decoders or numeric libraries may change a borderline estimate. The batch command processes one directory and writes an index of successes and failures.

Use `--no-view` for metrics without playback or filters. Use `--cache` to retain intermediate audio and matrices for debugging. The cache also contains copied worker code and internal serialized objects. Keep it local and never execute another person's cache.

For a portable offline review use `python portable.py runs/rehearsal`. Add `--comparison` to embed the reference too. This creates `Standalone.html` with a copy of the audio and filters. WAV embedding can make the page very large. Only share a standalone file if you have permission to share all of its contents.

## Troubleshooting

- If the viewer has no sound, keep `Source.wav` and the `focus` directory beside the page. Try a current local browser. Select an audio mode and press Play.
- If analysis stops, read the last stage in `analysis.log`. Preserve the log for local inspection. It can contain local paths. Correct the problem and choose a fresh output directory.
- If Tk is unavailable, use the two-argument command line. For MP4 or compressed media without a decoder, supply a PCM WAV instead.
- The Windows launcher uses `.venv` when present. If a virtual environment has a different name, run `launcher.py` with that environment's Python.
