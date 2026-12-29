# How Choir Lab makes a draft

A recording can contain energy at one pitch for several reasons. It may be the fundamental of a new voice, a partial of a lower note, or the tail of a previous sound. Assigning a staff to every spectral peak too early creates spurious upper voices. Choir Lab retains competing pitch and timing estimates before choosing a draft.

## Follow one run

1. **Decode and normalize.** [run.py](../run.py) accepts mono or stereo PCM. It resamples to 48 kHz, normalizes quiet input and duplicates a mono channel. A near-total polarity cancellation triggers a right-channel inversion. For analysis the higher-energy channel comes first. A deterministic tie-break handles equal energy. The review uses the normalized recording in its listening order.
2. **Propose pitches.** [pitch_infer.py](../engine/pitch_infer.py) measures spectra on overlapping windows and estimates tuning. [ownership.py](../engine/ownership.py) looks for competing lower fundamentals. [temporal.py](../engine/temporal.py) tests whether upper and lower components move together. [clarity.py](../engine/clarity.py) collects local harmonic, attack and stereo evidence.
3. **Connect notes.** [relink.py](../engine/relink.py) revisits breaks. Candidate passes combine voice range, motion, pitch confidence and shared onsets. [ensemble.py](../engine/ensemble.py) combines compatible proposals. [choir_paths.py](../engine/choir_paths.py) and [voicing.py](../engine/voicing.py) handle sustained harmony and changes within a phrase. Repeated syllables can require two events despite one continuous pitch.
4. **Check for accompaniment.** [accompanied.py](../engine/accompanied.py) tests stationary sound, stereo width and pulse reliability. Strong evidence can trigger an alternative path. [sources_ad.py](../engine/sources_ad.py) measures the mixture. [chamber.py](../engine/chamber.py) estimates source activity. [phrasing.py](../engine/phrasing.py) scores temporal context. [scansion.py](../engine/scansion.py) and [grouping.py](../engine/grouping.py) revisit syllables and shared pitches. A mono path uses different evidence. A lead or a second soprano can be completely missed.
5. **Freeze every pass.** The main program writes event lists, a CSV per method, diagnostic files and a manifest with SHA-256 digests. [verify.py](../verify.py) checks that a run still agrees with that manifest. Digests catch differences. They do not certify who made a file.
6. **Review.** [render.py](../render.py) produces an offline player using [player.html](../player.html) and [audit.js](../audit.js). [triage.py](../triage.py) ranks the risk of a mistake, discounting near-duplicate estimates. [focus.py](../focus.py) builds listening filters. The renderer and filtering stages run after prediction.
7. **Evaluate if labels exist.** [evaluate.py](../evaluate.py) takes independent labels in seconds and matches events one to one. It can add a comparison player to an existing run. Neither the reference nor browser edits feed back into the detector.

The authoritative execution order is `STAGES` in [run.py](../run.py). The 33 stages form a sequence of dependent calculations. The saved passes are alternative drafts, not 33 statistically independent votes. No language model runs at inference time.

## What the 3D axes measure

X is performance time in seconds. Y is sounding pitch in semitones, labeled by octave. Each path follows an estimated note. Z can show any of the following measurements from [measure.py](../measure.py).

| Depth | Interpretation | Most important limitation |
|---|---|---|
| Staff | A separate lane for each part | These are predicted labels. A clear gap in this view does not prove separation. |
| Timbre | First principal component of the relative levels of nine harmonics, scaled to 0–1 inside this recording | Different vowels, pitches and microphones can move one singer on this axis. Values cannot identify the same person across files. |
| Brightness | Weighted mean harmonic number from the first through ninth bands | A bright vowel or an instrument can move this value without a change of singer. |
| Vibrato | Candidate rate between 3 and 9 Hz from approximately one second of pitch movement | Short notes and overlapping singers often lack enough evidence. |
| Stereo balance | Relative right-minus-left evidence scaled to roughly −1 through +1 | Reflections and microphone placement affect balance. Mono carries no useful left-right separation. |

Gray segments denote insufficient evidence for that display. The plot uses local acoustic measurements at the requested pitch. It cannot infer a separate timbre for two singers who contribute indistinguishable energy to the same band.

## Where to start changing the code

- For octave errors, inspect the lower candidate, independent harmonics and temporal evidence before changing a range threshold.
- For entry timing, inspect the pulse and the candidate attacks across the chord. A consonant can precede the stable vowel.
- For assignments through a unison, compare the intervals on either side. Keep an ambiguity when several continuations have equivalent evidence.
- For playback or export, change the review code and rerun the [browser check](../test/check_player.py). A UI change should leave the frozen event hashes intact.

The development branch names in module filenames are historical. Run the pipeline through `run.py`. Several worker scripts execute when imported and expect intermediate files that only exist inside one analysis directory.
