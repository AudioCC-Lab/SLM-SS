"""Exercise the evaluator's reporting and matching without model downloads."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "SLM-SS"), *sys.path]):
    import evaluate


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.quality = Mock()
        self.quality.read_16k.side_effect = lambda path: int(path.stem)
        self.quality.match_pesq.return_value = ([2, 0], [3.4, 2.7])
        self.utmos = Mock()
        self.utmos.UTMOS.return_value.score.side_effect = float
        self.dnsmos = Mock()
        self.dnsmos.ComputeScore.return_value.side_effect = lambda path: (float(Path(path).stem), {})
        self.wer = Mock()
        modules = {"metrics.quality": self.quality, "metrics.utmos": self.utmos,
                   "metrics.dnsmos": self.dnsmos, "metrics.wer": self.wer, "pesq": Mock()}
        fake_modules = patch.dict(sys.modules, modules)
        fake_modules.start()
        self.addCleanup(fake_modules.stop)

    def evaluate(self, *options, references=True, mixtures=1):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest, results, out = base / "manifest", base / "results", base / "scores"
            refs = [{"audio": f"{i}.wav", "text": "word"} for i in (1, 2)] if references else []
            paths = ["1.wav", "2.wav", "3.wav"]
            manifest.write_text("".join(json.dumps({"id": str(i), "references": refs}) + "\n"
                                        for i in range(mixtures)))
            results.write_text("".join(json.dumps({"id": str(i), "audio": paths, "status": "ok"}) + "\n"
                                       for i in range(mixtures)))
            argv = ["evaluate", "--manifest", str(manifest), "--results", str(results),
                    "--output-dir", str(out), "--device", "cpu", "--metrics", *options]
            with patch.object(sys, "argv", argv), patch.object(evaluate.torch, "set_num_threads"), \
                    contextlib.redirect_stdout(io.StringIO()):
                status = evaluate.main()
            rows = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
            return status, rows, json.loads((out / "summary.json").read_text())

    def test_default_wer_and_explicit_recognizer(self):
        counts = dict(delete=0, insert=0, replace=0, equal=1)
        self.wer.WER.return_value.score.return_value = dict(
            wer=0.0, counts=[counts, counts], dropped_extra_streams=1)
        for options, expected in [
            ([], "whisper-base"),
            (["--wer-model", "espnet/owsm_v3.1_ebf"], "espnet/owsm_v3.1_ebf"),
        ]:
            with self.subTest(expected=expected):
                status, _, summary = self.evaluate("wer", *options)
                self.assertEqual(status, 0)
                self.wer.WER.assert_called_with("cpu", expected, offline=False)
                self.assertEqual(summary["metrics"]["wer"]["model"], expected)
                self.assertEqual(summary["metrics"]["wer"]["beam_size"], 5)

    def test_default_selection_and_duplicate_metrics(self):
        status, (row,), summary = self.evaluate("utmos", "dnsmos", "utmos")
        self.assertEqual(status, 0)
        self.assertEqual(row["metrics"], {"utmos": [3, 1], "dnsmos": [3, 1]})
        self.assertEqual(row["quality_assignment"], [2, 0])
        self.assertEqual(summary["dropped_extra_streams"]["quality"], 1)
        self.assertEqual(summary["metrics"]["utmos"]["valid_mixtures"], 1)
        self.assertEqual(summary["metrics"]["utmos"]["scored_streams"], 2)
        self.utmos.UTMOS.assert_called_once()
        self.quality.match_pesq.assert_called_once()

    def test_all_keeps_extra_streams_and_prediction_order_with_pesq(self):
        status, (row,), summary = self.evaluate("utmos", "pesq", "dnsmos", "--mos-selection", "all")
        self.assertEqual(status, 0)
        self.assertEqual(row["quality_assignment"], [2, 0])
        self.assertEqual(row["mos_assignment"], [0, 1, 2])
        self.assertEqual(row["metrics"]["pesq"], [3.4, 2.7])
        for metric in ("utmos", "dnsmos"):
            self.assertEqual(row["metrics"][metric], [1, 2, 3])
            self.assertEqual(summary["metrics"][metric]["scored_streams"], 3)

    def test_missing_references_only_fail_pesq_in_all_mode(self):
        status, (row,), summary = self.evaluate("pesq", "utmos", "dnsmos", "--mos-selection", "all",
                                                references=False)
        self.assertEqual(status, 1)
        self.assertEqual(set(row["errors"]), {"pesq"})
        self.assertEqual(row["metrics"], {"utmos": [1, 2, 3], "dnsmos": [1, 2, 3]})
        self.assertEqual(summary["metrics"]["pesq"]["valid_mixtures"], 0)

    def test_invalid_match_fails_dependent_metrics(self):
        self.quality.match_pesq.return_value = ([0, 1], [float("nan"), 2.0])
        status, (row,), _ = self.evaluate("utmos", "pesq", "dnsmos")
        self.assertEqual(status, 1)
        self.assertEqual(set(row["errors"]), {"pesq", "utmos", "dnsmos"})
        self.assertEqual(row["metrics"], {})

    def test_dnsmos_remains_independent_of_utmos_reader_in_all_mode(self):
        self.quality.read_16k.side_effect = RuntimeError("resampler unavailable")
        status, (row,), _ = self.evaluate("utmos", "dnsmos", "--mos-selection", "all", references=False)
        self.assertEqual(status, 1)
        self.assertEqual(set(row["errors"]), {"utmos"})
        self.assertEqual(row["metrics"]["dnsmos"], [1, 2, 3])
        self.quality.match_pesq.assert_not_called()

    def test_wer_is_committed_only_for_complete_mixtures(self):
        good = dict(delete=0, insert=0, replace=0, equal=2)
        error = dict(delete=0, insert=0, replace=1, equal=0)
        empty = dict(delete=0, insert=1, replace=0, equal=0)
        self.wer.WER.return_value.score.side_effect = [
            dict(wer=0.5, counts=[good, empty], dropped_extra_streams=1),
            dict(wer=float("inf"), counts=[empty, empty], dropped_extra_streams=1),
            dict(wer=1 / 3, counts=[good, error], dropped_extra_streams=1),
        ]
        status, rows, summary = self.evaluate("wer", mixtures=3)
        self.assertEqual(status, 1)
        for row in rows[:2]:
            self.assertIn("wer", row["errors"])
            self.assertNotIn("wer", row["metrics"])
        wer = summary["metrics"]["wer"]
        self.assertEqual(wer["valid_mixtures"], 1)
        self.assertEqual(wer["scored_streams"], 2)
        self.assertEqual(wer["reference_words"], 3)
        self.assertEqual(wer["pooled"], 1 / 3)
        self.assertEqual(wer["mean"], 0.5)
        self.assertEqual(summary["dropped_extra_streams"]["wer"], 1)


if __name__ == "__main__":
    unittest.main()
