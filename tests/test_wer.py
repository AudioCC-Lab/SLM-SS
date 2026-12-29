"""Check English recognition, reference validation and offline model selection."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "SLM-SS"), *sys.path]):
    from metrics.wer import WER
    from metrics.wer_backend import owsm_predict


class WERTest(unittest.TestCase):
    def setUp(self):
        self.whisper = Mock()
        digest = hashlib.sha256(b"base").hexdigest()
        self.whisper._MODELS = {"base": f"https://example.org/{digest}/base.pt"}
        normalizers = Mock()
        normalizers.BasicTextNormalizer.return_value = lambda s: s.lower().strip("! ")
        modules = patch.dict(sys.modules, {"whisper": self.whisper, "whisper.normalizers": normalizers})
        modules.start()
        self.addCleanup(modules.stop)

    def test_offline_checks_weights_before_loading(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, XDG_CACHE_HOME=folder):
            path = Path(folder) / "whisper/base.pt"
            with self.assertRaises(FileNotFoundError):
                WER(model_tag="whisper-base", offline=True)
            path.parent.mkdir()
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                WER(model_tag="whisper-base", offline=True)
            self.whisper.load_model.assert_not_called()
            path.write_bytes(b"base")
            WER(model_tag="whisper-base", offline=True)
            self.whisper.load_model.assert_called_once_with(str(path), device="cpu")

    def test_default_recognizer_matches_by_total_edits(self):
        wer = WER()
        self.assertEqual(wer.model_tag, "whisper-base")
        self.whisper.load_model.assert_called_once_with("base", device="cpu")
        wer.model.transcribe.side_effect = [{"text": "two"}, {"text": "one extra"}, {"text": "junk"}]
        with patch("metrics.wer.sf.read", return_value=(np.zeros((16000, 1), np.float32), 16000)):
            score = wer.score(["ONE!", "Two"], ["a", "b", "c"])
        self.assertEqual(wer.model.transcribe.call_count, 3)
        self.assertEqual(wer.model.transcribe.call_args.kwargs, {
            "language": "en", "task": "transcribe", "beam_size": 5, "temperature": 0.0, "fp16": False,
        })
        self.assertEqual(score["assignment"], [1, 0])
        self.assertEqual(score["dropped_extra_streams"], 1)
        self.assertEqual(score["counts"][0]["insert"], 1)
        self.assertEqual(score["wer"], 0.5)

    def test_reject_empty_normalized_references_before_transcribing(self):
        wer = WER(model_tag="whisper-base")
        for ref in (None, "  ", "<not-available>", "!!!"):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "nonempty"):
                wer.score(["valid", ref], ["a", "b"])
        wer.model.transcribe.assert_not_called()

    def test_long_owsm_transcript_excludes_timestamps(self):
        model = Mock()
        model.decode_long.return_value = [(0, 30, "first"), (30, 32, "last")]
        self.assertEqual(owsm_predict(model, None, 16000, long_form=True), "first last")
        model.assert_not_called()

    def test_long_owsm_error_does_not_score_only_the_first_chunk(self):
        model = Mock()
        model.decode_long.side_effect = RuntimeError("long recognition failed")
        with self.assertRaisesRegex(RuntimeError, "long recognition failed"):
            owsm_predict(model, None, 16000, long_form=True)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
