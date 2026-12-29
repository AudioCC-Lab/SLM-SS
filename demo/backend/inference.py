"""Local FP32 SLM-SS demo. The HTTP server serializes uses of one instance."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
# The command-line release imports its packages from these two directories.
for path in (ROOT, ROOT / "SLM-SS"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from generation.decoding import BOS, EOS, SPEAKER_SEPARATOR as SC
from utils.checkpoint import load_separator
from WavTokenizer.codec import WavTokenizerCodec, validate_token_sequence


def _device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("未检测到 NVIDIA CUDA 或 Apple MPS。请检查 PyTorch，或指定 --device cpu。")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 环境无法使用 CUDA。")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("当前 PyTorch 环境无法使用 Apple MPS。")
    if name not in ("cuda", "mps", "cpu"):
        raise ValueError("Choose auto, cuda, mps or cpu.")
    return torch.device(name)


def _emit(callback, stage, **payload):
    if callback is not None:
        callback({"stage": stage, **payload})


def _blocked(prefix):
    """Nonempty streams, one or two speaker changes, at most five repeated codes."""
    changes = prefix.count(SC)
    empty = not prefix or prefix[-1] == SC
    repeat = len(prefix) >= 5 and prefix[-5:] == (prefix[-1],) * 5
    return [BOS, EOS if not changes or empty else BOS, SC if changes >= 2 or empty else BOS,
            prefix[-1] if repeat else BOS]


def _blocked_logits(decoder, inputs, features, cache, step, block=128):
    """Incremental FP32 decoding with only one attention shape per block.

    On Apple GPUs, concatenating a new entry every step makes the backend
    retain hundreds of shape-specialized graphs. Pad K/V with zeros at block
    boundaries and mask the unused suffix before softmax. The current offset
    is a tensor input, so it does not specialize the graph.
    """
    position = torch.tensor([step], device=inputs.device)
    capacity = (step // block + 1) * block
    masked = torch.arange(capacity, device=inputs.device) > position
    x = decoder.token_embedding(inputs) + decoder.positional_embedding.index_select(0, position)
    batch, _, dim = x.shape
    for layer in decoder.blocks:
        a = layer.attn
        y = layer.attn_ln(x)
        for projection in (a.key, a.value):
            if step == 0:
                cache[projection] = x.new_zeros((batch, block, dim))
            elif step % block == 0:
                cache[projection] = torch.nn.functional.pad(cache[projection], (0, 0, 0, block))
            values = projection(y)
            cache[projection].scatter_(1, position.expand_as(values), values)

        heads = a.n_head
        scale = (dim // heads) ** -0.25
        q = a.query(y).view(batch, 1, heads, -1).transpose(1, 2) * scale
        k = cache[a.key].view(batch, capacity, heads, -1).permute(0, 2, 3, 1) * scale
        v = cache[a.value].view(batch, capacity, heads, -1).transpose(1, 2)
        weights = (q @ k).masked_fill(masked, -torch.inf).softmax(-1)
        x = x + a.out((weights @ v).reshape(batch, 1, dim))
        cross = layer.cross_attn
        if step == 0:
            cache[cross.key] = cross.key(features)
            cache[cross.value] = cross.value(features)
        x = x + cross(layer.cross_attn_ln(x), features, kv_cache=cache)
        x = x + layer.mlp(layer.mlp_ln(x))
    return decoder.ln(x) @ decoder.token_embedding.weight.T


def _search(model, features, width, seconds, callback, submit):
    """Constrained demo search. Publish a prefix only if every candidate agrees.

    Each step transfers just the top token IDs and scores per beam to the host.
    The initial beam is unique. Later all prefixes differ, so each (beam, ID)
    pair identifies one distinct extension without re-hashing entire sequences.
    """
    started = perf_counter()
    deadline = started + (120 if width == 1 else 180)
    limit = min(model.dims.n_text_ctx - 1, math.ceil(seconds * 75 * 3 * 1.15) + 32)
    beams = [((), 0.0)]
    finished = []
    sealed = []
    offset = 0
    device = features.device
    use_blocks = device.type == "mps"
    cache, hooks = ({}, []) if use_blocks else model.install_kv_cache_hooks()
    # All hypotheses see the same encoder output. Its batch of 1 broadcasts
    # across beams, so the cross-attention cache never needs to be reordered.
    self_keys = [projection for layer in model.decoder.blocks
                 for projection in (layer.attn.key, layer.attn.value)]
    try:
        for step in range(limit):
            if perf_counter() >= deadline:
                if finished:
                    break
                raise TimeoutError("分离超时。请换一段较短的语音。")
            ids = [[seq[-1] if seq else BOS] for seq, _ in beams]
            inputs = torch.tensor(ids, device=device)
            if use_blocks:
                if step % 128 == 0:
                    torch.mps.empty_cache()
                logits = _blocked_logits(model.decoder, inputs, features, cache, step)[:, -1]
            else:
                logits = model.decoder(inputs, features, kv_cache=cache)[:, -1]
            blocked = torch.tensor([_blocked(seq) for seq, _ in beams], device=device)
            logits.scatter_(1, blocked, -torch.inf)
            scores, ids = logits.log_softmax(-1).topk(width + 1, dim=-1)
            ids, scores = ids.tolist(), scores.tolist()
            ranked = [
                (score + prob, row, token)
                for row, (_, score) in enumerate(beams)
                for token, prob in zip(ids[row], scores[row]) if math.isfinite(prob)
            ]
            selected, parents = [], []
            for score, row, token in sorted(ranked, key=lambda item: -item[0]):
                seq = beams[row][0]
                if token == EOS:
                    finished.append((seq, score))
                    if len(finished) >= width:
                        break
                else:
                    selected.append((seq + (token,), score))
                    parents.append(row)
                    if len(selected) == width:
                        break
            if len(finished) >= width or not selected:
                break
            if parents != list(range(len(beams))):
                indices = torch.tensor(parents, device=device)
                for key in self_keys:
                    cache[key] = cache[key].index_select(0, indices)
            beams = selected
            leading = beams[0][0]
            if step % 8 == 0 or leading[-1] == SC:
                elapsed = max(1e-6, perf_counter() - started)
                _emit(callback, "autoregressive", token_count=len(leading),
                      source_index=leading.count(SC) + 1, speaker_changes=leading.count(SC),
                      token_tail=list(leading[-24:]), tokens_per_second=len(leading) / elapsed)
            if SC in leading[offset:]:
                stop = leading.index(SC, offset) + 1
                prefix = leading[:stop]
                if all(seq[:stop] == prefix for seq, _ in beams + finished):
                    sealed.append(leading[offset:stop - 1])
                    submit(len(sealed), sealed[-1])
                    offset = stop
            if any(leading[-6 * k:] == leading[-k:] * 6
                   for k in range(1, min(32, len(leading) // 6) + 1)):
                if finished:
                    break
                raise RuntimeError("模型生成了重复序列。请换一段重叠语音。")
    finally:
        for hook in hooks:
            hook.remove()
        cache.clear()
        if use_blocks:
            torch.mps.empty_cache()

    if not finished:
        raise RuntimeError("模型未在长度上限内完成分离。请换一段较短的语音。")
    tokens, _ = max(finished, key=lambda pair: pair[1] / len(pair[0]))
    streams = validate_token_sequence(tokens)
    if [tuple(s) for s in streams[:len(sealed)]] != sealed:
        raise RuntimeError("The final hypothesis changed an already published speaker.")
    for index in range(len(sealed), len(streams)):
        submit(index + 1, streams[index])
    _emit(callback, "autoregressive_complete", token_count=len(tokens),
          token_tail=list(tokens[-24:]), speaker_changes=len(streams) - 1,
          source_index=len(streams))
    return list(tokens), [len(s) for s in streams]


class SLMSSInference:
    """CUDA or MPS separator with a CPU codec running alongside generation."""

    def __init__(self, materials_root=ROOT, device="auto"):
        self.root = Path(materials_root)
        self.device = _device(device)
        if self.device.type == "mps":
            # Reserve unified memory for the OS, the CPU codec and the browser.
            budget = min(0.5, (6 * 1024**3) / torch.mps.recommended_max_memory())
            torch.mps.set_per_process_memory_fraction(budget)
        self._separator = self._codec = None

    def _checkpoint(self, relative):
        path = self.root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing {relative}. Prepare the demo checkpoints as described in demo/README.md.")
        return path

    def _ensure_loaded(self, callback):
        if self._separator is None:
            _emit(callback, "loading_separator")
            self._separator, _ = load_separator(
                self.root / "SLM-SS/configs/l_s.yaml",
                self._checkpoint("SLM-SS/checkpoints/l_s.ckpt"),
                self.device,
            )
            _emit(callback, "separator_ready", device=self.device.type)

    def _load_codec(self, callback):
        if self._codec is None:
            _emit(callback, "loading_codec")
            self._codec = WavTokenizerCodec(
                config_path=self.root / "WavTokenizer/configs/wavtokenizer_75.yaml",
                checkpoint_path=self._checkpoint("WavTokenizer/checkpoints/wavtokenizer_75.ckpt"),
                device="cpu",
            )
            _emit(callback, "codec_ready")

    def release_models(self):
        self._separator = self._codec = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    @torch.inference_mode()
    def _render(self, codes, index, directory, callback):
        self._load_codec(callback)
        _emit(callback, "codec_decoding", source_index=index)
        audio = self._codec.decode_codes(codes).reshape(-1).numpy()
        if not audio.size or not np.isfinite(audio).all():
            raise RuntimeError("WavTokenizer produced invalid audio.")
        path = directory / f"speaker_{index}.wav"
        temporary = path.with_suffix(".tmp")
        try:
            sf.write(temporary, audio, self._codec.sample_rate, format="WAV", subtype="PCM_16")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        _emit(callback, "source_ready", source_index=index, source_token_count=len(codes),
              sample_rate=self._codec.sample_rate, _output_path=str(path), committed=True)
        return str(path)

    @torch.inference_mode()
    def separate(self, input_path, output_dir, mode="research", progress_callback=None):
        """Process the server's mono 16 kHz WAV and publish 24 kHz WAVs in order."""
        if mode not in ("fast", "research", "beam10"):
            raise ValueError("Choose fast or research.")
        width = 1 if mode == "fast" else 10
        callback = progress_callback
        start = perf_counter()
        samples, rate = sf.read(input_path, dtype="float32")
        if rate != 16000 or samples.ndim != 1 or not 2 * rate <= samples.size <= 20 * rate:
            raise ValueError("Expected 2–20 seconds of mono 16 kHz audio after preprocessing.")
        if not np.isfinite(samples).all() or np.mean(samples ** 2) < 1e-10:
            raise ValueError("请提供有效的非静音语音。")
        duration = samples.size / rate
        samples = samples / (np.abs(samples).max() + 1e-5) * 0.5
        self._ensure_loaded(callback)
        _emit(callback, "encoding", input_duration=duration, device=self.device.type,
              streaming_supported=True, beam_size=width)
        features = self._separator.encode(torch.from_numpy(samples).unsqueeze(0).to(self.device))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        futures = []
        # One codec worker preserves speaker order. Await it even on errors,
        # before the HTTP server can release models or start the next request.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wavtokenizer") as codec:
            def submit(index, segment):
                _emit(callback, "source_sealed", source_index=index, source_token_count=len(segment))
                futures.append(codec.submit(self._render, segment, index, output_dir, callback))

            tokens, counts = _search(self._separator, features, width, duration, callback, submit)
            paths = [future.result() for future in futures]
        elapsed = perf_counter() - start
        _emit(callback, "complete", token_count=len(tokens), speaker_count=len(paths),
              speaker_changes=len(paths) - 1, committed=True)
        return {"outputs": paths, "tokens": tokens, "speaker_token_counts": counts,
                "input_duration": duration, "sample_rate": self._codec.sample_rate,
                "device": self.device.type, "codec_device": "cpu", "timings": {"total": elapsed}}
