# What the recordings taught us

**A convincing pitch trace can still be a poor transcription.** On the divided choir, 590 of 651 written attacks could be paired to the right pitch and part with flexible timing. Only 461 met the onset and overlap requirements. Only 404 also had the correct start and length on the printed grid.

The figures here describe particular runs. They are useful for choosing what to inspect by ear. Two recordings cannot establish how often the software will succeed on a new choir.

## Two private development cases

We analyzed the audio track of each locally supplied score video. We transcribed the displayed vocal parts separately and aligned them to performance time. The detector received audio alone. It had no title-based rules, singer entrance markers, page images or score clock. We used aggregate evaluations to select later models, settings and processing steps. Both tracks are now development material.

| Case | Reference attacks | Detected | Flexible pairs | Strict pairs | Flexible F1 | Strict F1 |
|---|---:|---:|---:|---:|---:|---:|
| *Shenandoah*, arr. James Erb, divided choir | 651 | 658 | 590 | 461 | 90.15% | 70.44% |
| *Man in the Mirror*, arr. Jack Zaino, accompanied choir and solo | 1,436 | 1,452 | 997 | 817 | 69.04% | 56.58% |

The first transfer to the accompanied recording was frozen **before** review of that score. It found 186 flexible matches and 95 strict matches in 764 detections, yielding **16.91%** and **8.64%** F1 respectively. The large later gain is development progress. The first pass is a useful warning about transferring from a cappella choir to accompanied voices.

The comparisons count written section attacks. They group some divided lower voices within one section. The separate second soprano and foreground solo have dedicated labels when indicated. The piano is excluded. The alignment, repeated syllables, ties, obscured symbols and performance choices introduce uncertainty. The original recordings, page images, performance maps and note lists are omitted. You can reproduce the synthetic tests below without them.

### The timing problem

| Divided choir pass | Flexible F1 | Strict F1 |
|---|---:|---:|
| Previous | 50.70% | 15.69% |
| Phrase tracking | 73.42% | 38.70% |
| Full chords | 87.04% | 56.55% |
| Reattacks | 90.15% | 58.37% |
| Spectral timing | 90.15% | 67.53% |
| Refined | 90.15% | 70.44% |

The last three rows tell the most useful story. The same flexible headline masked a 12.07-point change in strict F1. Listen to consonants and the start of a new vowel on a repeated pitch. A tracker can hear continuous energy and miss an entire syllable.

### Dense chords and overtones

We called a written event dense when at least four distinct written pitches sounded at its midpoint. In the final development versions, the divided case matched 421 of 480 dense attacks, with 32 unpaired dense detections. The accompanied case matched 494 of 750, with 108 unpaired dense detections. These are flexible matches and counts of extras, not strict F1.

The preceding accompanied version had 475 dense matches and 136 extras. The revision recovered 19 more matches while removing 28 extras. It still missed all eight labeled second-soprano attacks. A classifier that assigns the right frequency to the wrong staff can sound plausible when played in full.

In the demo, the second and third sounds share the same lower sources. One has a strong second harmonic. The other adds an independent source an octave above the tenor. Look beyond the coincident frequency for partials with independent fluctuations, different onset or release, or a separate spatial pattern. An exactly phase-locked octave can be acoustically indistinguishable from one voice with a stronger partial.

### What changed with the recording

| Same performance, changed input | Divided flexible | Divided strict | Accompanied flexible | Accompanied strict |
|---|---:|---:|---:|---:|
| Stereo | 90.15% | 70.44% | 69.04% | 56.58% |
| Channels reversed | 90.15% | 70.44% | 69.04% | 56.58% |
| 40% amplitude | 90.15% | 70.44% | 69.19% | 56.92% |
| Resampled through 44.1 kHz | 90.08% | 70.08% | 68.91% | 56.44% |
| Mono | 82.62% | 60.80% | 61.24% | 44.57% |
| Mono plus simulated room | 79.97% | 52.73% | 55.40% | 40.77% |

We averaged the channels for mono. For the room test we convolved the downmix with a direct impulse and a decaying noise tail, using an 18 ms gap, 0.75 s nominal decay and a tail norm of 0.35. Each condition went through the full detector. These are sensitivity tests on the same performances. The public demo uses a separate early-reflection simulation.

A useful regression test was simply reversing left and right. It once changed the detected note count on the accompanied mix. The detector now chooses a consistent channel order using energy and a tie-break, and restores the listening orientation for playback. A constant change of gain and resampling can still change decisions near a threshold.

## Reproduce the public tests

From the repository root, in the environment described in the [README](../README.md), run

```sh
python -m unittest discover -s test/controls
python benchmark.py runs/bench-01 --jobs 2
```

The second command generates 14 local WAVs and separate labels. It records hashes, runs the engine without a reference argument on each WAV, verifies every result and writes a receipt **before** matching any labels. Read `runs/bench-01/scores.json` for counts by clip and by suite. Choose `--suite ensemble` or `--suite backing` for a shorter run.

| Generated test | Pass | Labels | Detections | Strict pairs | Pitch-only F1 | Strict part + pitch F1 |
|---|---|---:|---:|---:|---:|---:|
| 8 ensemble mixtures | Previous | 388 | 360 | 182 | 58.56% | 48.66% |
| 8 ensemble mixtures | Refined | 388 | 370 | 306 | 88.65% | 80.74% |
| 6 backing mixtures | Previous | 603 | 578 | 246 | 54.02% | 41.66% |
| 6 backing mixtures | Refined | 603 | 569 | 313 | 69.45% | 53.41% |

**Solo assignment failed in the backing suite.** The model proposed nine solo attacks. Zero matched the 28 reference solo attacks under the strict rule. Treat the solo label as a review hint. The 16-point gap between pitch-only and part-aware scores also shows why counting frequencies alone overstates how useful the draft is.

The ensemble test varies vocal layers, close pitches, divisi, unisons, octave interference and room decay. The backing test varies synthetic instrument masking, reverberation, foreground leads and repeated attacks. It groups S2 with S for evaluation and preserves multiplicity. Each test uses independently generated oscillator signals. Neither suite substitutes for real singers. The public inputs and seeds are now known regression tests.

One backing case exposed a crash at an exact 40 ms frame boundary. The classifier produced 530 frames while the centered spectral analysis included 531. Both branches now use the same frame count, repeating the final estimate only when a single endpoint is missing. Larger mismatches raise an error. The test is in [test_pipeline.py](../test/controls/test_pipeline.py).

## How the scores work

- **Strict** uses a one-to-one assignment of identical MIDI pitches on the same staff. A detection must start within 100 ms of the reference onset and cover at least half its duration. The public [evaluator](../evaluate.py) uses this rule. One sustained detection can only earn one match.
- **Pitch-only** drops the staff condition. When two parts sing in unison, two detections are still needed for two matches.
- **Flexible** was used for the two private comparisons. Timing was rounded to an independently aligned sixteenth grid. A weighted one-to-one assignment favored overlap, close timing, matching pitch and matching part. The right pitch on the right staff earned credit despite duration and timing deviations. This historical metric depends on a score alignment.
- **Exact grid** additionally requires the same rounded onset and duration. Strict and exact grid matches are separate calculations.
- **F1** is twice the number of matches divided by the sum of written and detected events. Percentages multiply that ratio by 100. The suite figures pool raw counts across clips before division.

For a credible generalization test, freeze a version, collect a new performance and independent labels, then run once. Report misses, extras and per-part scores, including poor cases. Once results influence another setting, call that recording development material.
