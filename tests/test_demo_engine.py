"""Exercise demo decoding without a checkpoint, FFmpeg, or an accelerator."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from demo.backend.inference import BOS, EOS, SC, _blocked, _blocked_logits, _device, _search
    from models.ar_decoder import TextDecoder


class ScriptedDecoder:
    """Emit logits for a small prefix tree and track the decoder's two caches."""

    blocks = [SimpleNamespace(attn=SimpleNamespace(key="key", value="value"))]

    def __init__(self, transitions):
        self.transitions = transitions
        self.calls = 0

    def __call__(self, inputs, features, kv_cache):
        self.calls += 1
        for key in ("key", "value"):
            kv_cache[key] = torch.cat([kv_cache[key], inputs], 1) if key in kv_cache else inputs
        logits = torch.full((len(inputs), 1, EOS + 1), -torch.inf)
        for row, sequence in enumerate(kv_cache["key"].tolist()):
            for token, score in self.transitions(tuple(sequence[1:])).items():
                logits[row, 0, token] = score
        return logits


class DemoEngineTest(unittest.TestCase):
    def search(self, transitions, width):
        decoder = ScriptedDecoder(transitions)
        hook, cache = Mock(), {}
        model = SimpleNamespace(dims=SimpleNamespace(n_text_ctx=6500), decoder=decoder,
                                install_kv_cache_hooks=lambda: (cache, [hook]))
        commits = []
        try:
            tokens, counts = _search(
                model, torch.zeros(1), width, 2, None,
                lambda i, codes: commits.append((decoder.calls, i, tuple(codes))),
            )
            return tokens, counts, commits
        finally:
            hook.remove.assert_called_once()
            self.assertEqual(cache, {})

    def test_greedy_commits_at_boundaries(self):
        target = [1, 2, SC, 3, SC, 4, 5, EOS]
        tokens, counts, commits = self.search(lambda prefix: {target[len(prefix)]: 0}, 1)
        self.assertEqual(tokens, target[:-1])
        self.assertEqual(counts, [2, 1, 2])
        self.assertEqual(commits, [(3, 1, (1, 2)), (5, 2, (3,)), (8, 3, (4, 5))])

    def test_finalized_hypotheses_participate_in_prefix_consensus(self):
        # The first candidate finishes earlier. Its different first speaker
        # prevents speculative publication while the second candidate continues.
        transitions = {
            (): {10: 0.0, 20: -0.04}, (10,): {SC: 0}, (20,): {SC: 0},
            (10, SC): {3: 0}, (20, SC): {4: 0},
            (10, SC, 3): {EOS: 0}, (20, SC, 4): {5: 0}, (20, SC, 4, 5): {EOS: 0},
        }
        tokens, counts, commits = self.search(transitions.__getitem__, 10)
        self.assertEqual(tokens, [20, SC, 4, 5])
        self.assertEqual(counts, [1, 2])
        self.assertEqual(commits, [(5, 1, (20,)), (5, 2, (4, 5))])

    def test_invalid_streams_and_repetition(self):
        self.assertEqual(set(_blocked(())), {BOS, SC, EOS})
        self.assertIn(EOS, _blocked((1, 2)))
        self.assertIn(SC, _blocked((1, SC, 2, SC, 3)))
        self.assertIn(4, _blocked((4,) * 5))
        with self.assertRaises(RuntimeError):
            self.search(lambda prefix: {len(prefix) % 2: 0}, 1)

    @torch.inference_mode()
    def test_mps_cache_matches_full_decoder_across_blocks(self):
        # Use CPU tensors and small blocks so this also runs on CI without Metal.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            decoder = TextDecoder(n_vocab=32, n_ctx=16, n_state=16, n_head=4, n_layer=2).eval()
            decoder.positional_embedding.normal_(std=0.02)
            features = torch.randn(1, 5, 16)
            history = torch.empty(1, 0, dtype=torch.long)
            cache = {}
            for step in range(10):
                if step:
                    # Reorder beams, retaining repeated parents. Cross-attention
                    # projections remain shared across all beams.
                    parents = torch.tensor([0, 0, 0] if step == 1 else [1, 2, 1])
                    history = history.index_select(0, parents)
                    for layer in decoder.blocks:
                        for key in (layer.attn.key, layer.attn.value):
                            cache[key] = cache[key].index_select(0, parents)
                token = torch.randint(32, (len(history), 1))
                history = torch.cat((history, token), dim=1)
                actual = _blocked_logits(decoder, token, features, cache, step, block=4)
                reference = decoder(history, features)[:, -1:]
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)

    def test_select_accelerator(self):
        for cuda, mps, expected in [(True, False, "cuda"), (False, True, "mps")]:
            with patch.object(torch.cuda, "is_available", return_value=cuda), \
                    patch.object(torch.backends.mps, "is_available", return_value=mps):
                self.assertEqual(_device("auto").type, expected)
        self.assertEqual(_device("cpu").type, "cpu")


if __name__ == "__main__":
    unittest.main()
