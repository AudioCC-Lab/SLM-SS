"""Inference I/O tests using tiny stand-ins for the separator and codec."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SLM-SS"))
import inference
from utils.audio import load_input
from WavTokenizer import token2wav_allspk
from WavTokenizer.codec import validate_token_sequence


class DummyCodec:
    sample_rate = 24000

    def decode_codes(self, codes):
        return torch.zeros(1, 320 * len(codes))


class InferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_input_wav(self):
        samples = np.array([0.5, -0.75, 0.25], dtype=np.float32)
        path = self.folder / "mix.wav"
        sf.write(path, samples, 16000, subtype="FLOAT")
        wave, info = load_input(path)
        expected = np.pad(samples, (0, 7997))
        expected = expected / (np.abs(expected).max() + 1e-5) * 0.5
        np.testing.assert_array_equal(wave.numpy(), expected)
        self.assertEqual(info["input_frames"], 3)
        self.assertEqual(info["input_channels"], 1)
        self.assertEqual(info["processed_samples"], 8000)

    def test_fallback_uses_native_metadata(self):
        stereo = np.ones((2, 12000), dtype=np.float32)
        stereo[1] *= -0.5
        with patch("utils.audio.sf.info", side_effect=sf.LibsndfileError(1)), \
             patch("utils.audio.librosa.load", return_value=(stereo, 24000)) as load:
            wave, info = load_input("clip.m4a")
        load.assert_called_once_with("clip.m4a", sr=None, mono=False)
        self.assertEqual(info, dict(input_sample_rate=24000, input_channels=2,
                                    input_frames=12000, input_duration=0.5, processed_samples=8000))
        self.assertEqual(tuple(wave.shape), (8000,))
        self.assertGreater(float(wave.mean()), 0)

    def test_legacy_tokens(self):
        self.assertEqual(validate_token_sequence([4097, 0, 4097, 4097, 4095, 4097]), [[0], [4095]])
        self.assertEqual(validate_token_sequence([0, 4097, 2, 4097, 3]), [[0], [2], [3]])
        for invalid in [None, [], [1], [True, 4097, 2], [4096, 4097, 2], [-1, 4097, 2],
                        [1, 4097, 2, 4097, 3, 4097, 4]]:
            with self.subTest(tokens=invalid), self.assertRaises(ValueError):
                validate_token_sequence(invalid)

    def run_inference(self, tokens, tokens_only, *options):
        out = self.folder / ("tokens" if tokens_only else "wave")
        args = ["inference.py", "--input", str(ROOT / "examples/2mix/mixture.wav"),
                "--device", "cpu", "--output-dir", str(out), *options]
        if tokens_only:
            args.append("--tokens-only")
        model = SimpleNamespace(encode=lambda audio: audio)
        result = SimpleNamespace(tokens=tokens, truncated=False, steps=4, avg_logprob=-1.0)
        with patch.object(sys, "argv", args), patch.object(torch, "set_num_threads"), \
             patch.object(inference, "load_separator", return_value=(model, {})), \
             patch.object(inference, "generate", return_value=result) as generate, \
             patch.object(inference, "WavTokenizerCodec", return_value=DummyCodec()) as codec, \
             torch.random.fork_rng(devices=[]), redirect_stdout(StringIO()):
            code = inference.main()
        config = yaml.safe_load((out / "run_config.yaml").read_text())
        self.assertEqual(generate.call_args.args[2:4], (config["beam_size"], config["temperature"]))
        self.assertEqual(codec.call_count, int(not tokens_only))
        self.assertEqual(json.loads((out / "tokens.jsonl").read_text())["inf"], tokens)
        return code, json.loads((out / "results.jsonl").read_text())

    def test_paper_defaults_and_explicit_overrides(self):
        self.run_inference([1, 4097, 2], True)
        config = yaml.safe_load((self.folder / "tokens/run_config.yaml").read_text())
        self.assertEqual((config["beam_size"], config["temperature"]), (20, 1.0))
        self.assertEqual((config["precision"], config["resolved_precision"]), ("auto", "fp32"))

        self.run_inference([1, 4097, 2], False, "--beam-size", "10", "--temperature", "0.8",
                           "--precision", "fp32")
        config = yaml.safe_load((self.folder / "wave/run_config.yaml").read_text())
        self.assertEqual((config["beam_size"], config["temperature"]), (10, 0.8))
        self.assertEqual(config["resolved_precision"], "fp32")

    def test_python_generation_defaults(self):
        # Run one real beam-search step. The first prediction cannot be EOS.
        def forward(tokens, features, **kwargs):
            self.assertEqual(tokens.shape, (20, 1))
            self.assertEqual(features.shape[0], 20)
            logits = torch.zeros(20, 1, 4099)
            logits[:, :, 4098] = 20
            logits[:, :, 42] = 10
            return logits

        model = SimpleNamespace(dims=SimpleNamespace(n_text_ctx=16),
                                install_kv_cache_hooks=lambda: ({}, []),
                                decoder=SimpleNamespace(forward=forward))
        result = inference.generate(model, torch.zeros(1, 2, 4), max_tokens=1)
        self.assertEqual(result.tokens, [42])
        self.assertTrue(result.truncated)

    def test_precision_selection(self):
        for device in ("cuda", "cuda:0", "cuda:1"):
            self.assertEqual(inference.resolve_precision(device, "auto"), "fp16")
            self.assertEqual(inference.resolve_precision(device, "fp32"), "fp32")
        self.assertEqual(inference.resolve_precision("cpu", "auto"), "fp32")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            inference.resolve_precision("cpu", "fp16")

    def test_invalid_tokens_fail_with_or_without_codec(self):
        for flag in (False, True):
            code, report = self.run_inference([1, 2], flag)
            self.assertEqual(code, 1)
            self.assertEqual(report["status"], "error")
            self.assertIn("2 or 3 speaker streams", report["error"])
            self.assertEqual(report["audio"], [])

    def test_valid_tokens_with_or_without_codec(self):
        for flag in (False, True):
            code, report = self.run_inference([1, 4097, 2], flag)
            self.assertEqual((code, report["status"]), (0, "ok"))
            self.assertEqual(len(report["audio"]), 0 if flag else 2)

    def test_independent_decoder_continues_and_reports_errors(self):
        source = self.folder / "input.jsonl"
        out = self.folder / "result"
        source.write_text('\n{"id":"a","inf":[1,4097,2]}\n{"id":"bad"}\n'
                          'not json\n{"id":"a","inf":[4,4097,5]}\n'
                          '{"id":"b","inf":[1,4097,2],"truncated":true}\n'
                          '{"id":"c","inf":[1,4097,2]}\n')
        args = ["decode", "--jsonl", str(source), "--save_dir", str(out)]
        stdout, stderr = StringIO(), StringIO()
        with patch.object(sys, "argv", args), patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(token2wav_allspk, "WavTokenizerCodec", return_value=DummyCodec()) as codec, \
             redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(token2wav_allspk.main(), 1)
        codec.assert_called_once_with(None, None, "cpu")
        self.assertIn("Duplicate sample ID", stderr.getvalue())
        self.assertEqual(json.loads(stdout.getvalue()), {"total": 6, "saved": 2, "failed": 4})
        reports = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
        self.assertEqual([r["status"] for r in reports], ["ok", "invalid_tokens", "truncated", "ok"])
        self.assertEqual(sf.info(out / "c_0.wav").samplerate, 24000)

    def test_empty_jsonl_does_not_load_codec(self):
        source = self.folder / "empty.jsonl"
        source.write_text("  \n")
        args = ["decode", "--jsonl", str(source), "--save_dir", str(self.folder / "out")]
        with patch.object(sys, "argv", args), patch.object(token2wav_allspk, "WavTokenizerCodec") as codec, \
             redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_context:
            token2wav_allspk.main()
        self.assertNotEqual(exit_context.exception.code, 0)
        codec.assert_not_called()


if __name__ == "__main__":
    unittest.main()
