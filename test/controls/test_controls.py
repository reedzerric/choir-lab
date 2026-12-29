"""Fast unit checks. The shipping holdout labels are never read by these tests."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

import make_controls as gen
from score_controls import (
    HERE, Note, checked, event_score, frame_score, frames, frozen_runs, measure, read_json,
    read_reference, verify,
)
from score_holdouts import score


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.times = (np.arange(100) + .5) / 100
        self.alto = Note("A", 60, 0., 1.)
        self.tenor = Note("T", 60, 0., 1.)

    def test_unison_and_part_identity(self):
        ref, pred = [self.alto, self.tenor], [self.alto]
        pitch = frame_score(frames(ref, self.times), frames(pred, self.times))
        voice = frame_score(frames(ref, self.times, True), frames(pred, self.times, True))
        self.assertEqual(pitch["f1"], 1.)
        self.assertEqual((voice["tp"], voice["fn"]), (100, 100))
        self.assertEqual(event_score(ref, pred)["fn"], 1)
        self.assertEqual(event_score([self.tenor], pred)["tp"], 1)
        self.assertEqual(event_score([self.tenor], pred, by_part=True)["tp"], 0)

    def test_duplicate_and_fragmentation(self):
        self.assertEqual(event_score([self.alto], [self.alto] * 2)["fp"], 1)
        pieces = [Note("A", 60, 0, .5), Note("A", 60, .5, 1)]
        self.assertEqual(frames([self.alto], self.times), frames(pieces, self.times))
        self.assertEqual(event_score([self.alto], pieces)["tp"], 0)
        self.assertEqual(event_score([self.alto], pieces, require_end=False)["tp"], 1)

    def test_full_coverage_and_half_open_interval(self):
        times = np.array([.005, .015, .025, .035])
        ref = frames([Note("S", 70, .015, .035)], times)
        self.assertEqual(ref, [set(), {70}, {70}, set()])
        pred = frames([Note("S", 70, 0., .04)], times)
        self.assertEqual(frame_score(ref, pred)["fp"], 2)
        self.assertEqual(frame_score(ref, frames([], times))["f1"], 0.)

    def test_non_greedy_event_matching(self):
        ref = [Note("T", 57, .2, 1.2), Note("T", 57, .26, 1.26)]
        pred = [Note("T", 57, .23, 1.23), Note("T", 57, .15, 1.15)]
        # The first prediction can fit either event, the second can only fit the first.
        self.assertEqual(event_score(ref, pred)["tp"], 2)

    def test_tolerance_boundaries(self):
        for start, end, hits in ((.05, 1.20, 1), (.05001, 1.20, 0), (.05, 1.20001, 0)):
            pred = [Note("A", 60, start, end)]
            self.assertEqual(event_score([self.alto], pred)["tp"], hits)
        short = [Note("S", 69, .4, .5)]
        self.assertEqual(event_score(short, [Note("S", 69, .35, .55)])["tp"], 1)
        self.assertEqual(event_score(short, [Note("S", 69, .35, .55001)])["tp"], 0)

    def test_reject_invalid_rows(self):
        for change in (dict(part="Q"), dict(midi=62.5), dict(midi=True), dict(midi=128),
                       dict(start=-.01), dict(start=1.), dict(end=float("nan")), dict(end=2.)):
            with self.assertRaises(ValueError):
                checked({**vars(self.alto), **change}, 1.)


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        gen.generate(cls.folder)
        cls.spec = read_json(cls.folder / "fixtures.json")
        cls.labels = read_reference(cls.folder, cls.spec)

    def test_integrity_and_exact_downmix(self):
        for filename, sha in self.spec["files"].items():
            verify(self.folder / filename, sha)
        for mix in ("dry", "wet"):
            sr, stereo = wavfile.read(self.folder / (mix + "_stereo.wav"))
            mr, mono = wavfile.read(self.folder / (mix + "_mono.wav"))
            self.assertEqual((sr, mr), (gen.RATE, gen.RATE))
            self.assertEqual(len(mono), gen.LENGTH_MS * gen.MS)
            np.testing.assert_array_equal(np.rint(stereo.mean(axis=1)), mono)
            self.assertLess(np.abs(stereo.astype(int)).max(), 32767)
            self.assertEqual(np.any(stereo[1750 * gen.MS:2150 * gen.MS]), mix == "wet")

    def test_reference_self_score(self):
        scores, probes, sections = measure(self.labels, self.labels, self.spec["duration"])
        self.assertEqual(len(self.labels), 27)
        self.assertEqual(len(sections), 7)
        self.assertTrue(all(item["f1"] == 1 for item in scores.values()))
        self.assertEqual(scores["pitch_frames"]["tp"], 3870)
        self.assertEqual(scores["part_pitch_frames"]["tp"], 3998)
        for key in ("gap_active", "strong_partial_65", "soft_entry_pre_62"):
            self.assertEqual(probes[key], 0)
        for key in ("real_octave_65", "soft_entry_post_62", "dense_six_exact", "unison_both"):
            self.assertEqual(probes[key], 1)

    def test_octave_positive_and_negative(self):
        f0 = 440 * 2 ** ((53 - 69) / 12)
        tenor = gen.source_wave("T", 53, 2, 1420 * gen.MS)
        freqs = np.fft.rfftfreq(len(tenor), 1 / gen.RATE)
        power = np.abs(np.fft.rfft(tenor * np.hanning(len(tenor)))) ** 2
        h2 = power[np.abs(freqs - 2 * f0) < 8].sum()
        h1 = power[np.abs(freqs - f0) < 8].sum()
        self.assertGreater(10 * np.log10(h2 / h1), 8)
        _, x = wavfile.read(self.folder / "dry_stereo.wav")
        added = (x[4540 * gen.MS:5960 * gen.MS].mean(axis=1)
                 - x[2320 * gen.MS:3740 * gen.MS].mean(axis=1))
        peak = freqs[np.argmax(np.abs(np.fft.rfft(added)))]
        self.assertLess(abs(peak - 2 * f0), 3)


class SealingTests(unittest.TestCase):
    def test_mixed_engine_rejected(self):
        with TemporaryDirectory(dir=HERE) as temporary:
            root = Path(temporary)
            digest = hashlib.sha256(b"same").hexdigest()
            spec = dict(files={"a.wav": digest, "b.wav": digest})
            for name in ("a", "b"):
                dest = root / name
                dest.mkdir()
                (root / (name + ".wav")).write_bytes(b"same")
                (dest / "predictions.json").write_bytes(b"same")
                manifest = dict(input_sha256=digest, predictions_sha256=digest,
                                code={"engine.py": name})
                (dest / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Engine revision"):
                frozen_runs(root, root, spec, ["a", "b"])

    def test_preflight_and_private_reference(self):
        # A small stand-in, unrelated to the evaluation files. No private labels are opened.
        with TemporaryDirectory(dir=HERE) as temporary:
            base = Path(temporary)
            private, public, result = base / "labels", base / "audio", base / "run"
            for path in (private, public, result):
                path.mkdir()

            def put(path, value):
                data = (value if isinstance(value, str) else json.dumps(value)).encode("utf-8")
                path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()

            wav_hash = put(public / "demo.wav", "sentinel")
            csv_hash = put(private / "demo.csv", "part,midi,start,end,case\nT,57,0,1,one\n")
            dataset = dict(duration=1, reference="demo.csv", reference_sha256=csv_hash,
                           input_sha256=wav_hash)
            commit = put(private / "sealed.json", dict(datasets=dict(demo=dataset)))
            put(base / "commitment.json", dict(files={"demo.wav": wav_hash}, sealed_sha256=commit))
            # Mixed/missing results must fail before opening the private files.
            with self.assertRaisesRegex(FileNotFoundError, "manifest.json"):
                score(result, base, commit)
            sub = result / "demo"
            sub.mkdir()
            sha = put(sub / "predictions.json", {"v": [dict(part="T", midi=57, start=0, end=1)]})
            put(sub / "manifest.json",
                dict(audio=dict(duration=1), code=dict(demo="fixed"), input_sha256=wav_hash,
                     events=dict(v=1), recommended="v", predictions_sha256=sha))
            with redirect_stdout(io.StringIO()):
                metrics, density = score(result, base, commit)
            self.assertTrue(all(m["f1"] == 1 for m in metrics))
            self.assertEqual(density[0]["exact_pitch_set"], 1)
            put(private / "demo.csv", "edited")
            with self.assertRaisesRegex(ValueError, "demo.csv"):
                score(result, base, commit)
            put(sub / "predictions.json", "edited")
            with self.assertRaisesRegex(ValueError, "predictions.json"):
                score(result, base, commit)


if __name__ == "__main__":
    unittest.main()
