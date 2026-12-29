"""Fast checks that require only the inference dependencies."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "engine"))

import run
import evaluate
import verify
import render
import accompanied
import chamber
import numpy as np
from scipy.io import wavfile


class RecordingTests(unittest.TestCase):
    def setUp(self):
        box = TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.folder = Path(box.name)

    def test_exact_hop_does_not_break_accompaniment(self):
        # Exactly 21.20 seconds. The centered pitch STFT has a final frame
        # at 21.20 s, but a half-open model chunk contains 530 frames.
        np.savez(self.folder/"evidence.npz", shift=np.zeros(531))
        def features(length):
            values = np.arange(length, dtype="f")[:,None] + np.zeros((1,53),dtype="f")
            return {key:values for key in chamber.CHANNELS}
        for n in [530,531,532]:
            with patch.object(chamber, "analyze", return_value=features(n)):
                out = accompanied.chamber_on_pitch_grid(self.folder)
                for bank in out.values():
                    self.assertEqual(bank.shape, (531,53))
                    self.assertEqual(bank[-1,0], min(530,n-1))
        with patch.object(chamber,"analyze",return_value=features(529)):
            with self.assertRaisesRegex(ValueError,"invalid classifier"):
                accompanied.chamber_on_pitch_grid(self.folder)

    def test_swapped_channels(self):
        def canonical(x):
            return x[:,::-1] if run.swap_for_analysis(x) else x
        for pair in [[[10,1],[2,8]], [[2,3],[3,2]], [[1,1],[2,2]]]:
            x=np.array(pair,dtype=np.int16)
            np.testing.assert_array_equal(canonical(x),canonical(x[:,::-1]))

    def test_silence_and_short_audio(self):
        src = self.folder / "case.wav"
        for audio in [np.zeros(4*8000, dtype=np.int16), np.ones(7000,dtype=np.int16),
                      np.full(4*8000, np.nan), np.full(4*8000, 44,dtype=np.int16)]:
            wavfile.write(src,8000,audio)
            with self.assertRaises(ValueError):
                run.load_audio(src)

    def test_original_source_untouched(self):
        src = self.folder/"case.wav"
        samples=np.arange(32000,dtype=np.int16)
        wavfile.write(src,8000,samples)
        before=verify.sha(src)
        x,info=run.load_audio(src)
        self.assertEqual(x.shape,(192000,2))
        self.assertEqual(info["channels"],1)
        np.testing.assert_array_equal(x[:,0],x[:,1])
        with self.assertRaises(FileExistsError):
            run.run(src,self.folder)
        self.assertEqual(verify.sha(src),before)

    def test_reference_rejects_duplicate_and_out_of_range_rows(self):
        f = self.folder/"labels.csv"
        for values in ["A,60,0,1\nA,60,0,1", "B,50,0,2", "S,60,nan,1", "Q,60,0,1"]:
            f.write_text("part,midi,start,end\n"+values,encoding="utf8")
            with self.assertRaises(ValueError):
                evaluate.load_reference(f,1)

    def test_reference_match_one_to_one(self):
        a = dict(part="A",midi=62,start=.2,end=1.2)
        t = dict(a,part="T")
        delayed = dict(a,start=.3)
        self.assertEqual(len(evaluate.match([a,t],[delayed,delayed])),1)
        self.assertEqual(len(evaluate.match([a,t],[delayed,delayed],False)),2)
        self.assertFalse(evaluate.match([a],[dict(a,start=.30001)]))
        self.assertFalse(evaluate.match([a],[dict(a,end=.69)]))
        self.assertEqual(evaluate.scores(2,2,1)["F1"],50.)

    def test_frozen_predictions_are_verified_before_grading(self):
        run.write(self.folder/"manifest.json",{"predictions_sha256":"changed"})
        run.write(self.folder/"predictions.json",{})
        with self.assertRaisesRegex(ValueError,"Predictions changed"):
            evaluate.evaluate_folder(self.folder,self.folder/"does_not_exist.csv")
        self.assertFalse((self.folder/"audit.json").exists())

    def test_player_embeds_escaped_metadata(self):
        sample={"title":"</script><script>unexpected()"}
        self.assertNotIn("</script>",render.pack(sample))
        page=render.compose_player(self.folder,sample,{},[],{})
        self.assertNotIn("</script><script>unexpected()",page)
        self.assertNotIn("/*AUDIT_UI*/",page)
        self.assertIn("/*CHOIR_AUDIT*/",page)

    def test_graph_and_model_arrays(self):
        for name in run.STAGES+run.SUPPORT:
            self.assertTrue((run.ENGINE/(name+".py")).is_file(),name)
        for name in run.WEIGHTS:
            with np.load(run.ENGINE/name,allow_pickle=False) as params:
                self.assertTrue(params.files)
                for array in params.values():
                    self.assertIn(array.dtype.kind,"fiub")
                    self.assertTrue(np.isfinite(array).all())


if __name__=="__main__":
    unittest.main()
