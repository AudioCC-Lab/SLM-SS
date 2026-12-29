"""Generate one serialized, single-codebook speaker sequence."""
from dataclasses import dataclass
import torch
from .search import PyTorchInference, BeamSearchDecoder, GreedyDecoder, MaximumLikelihoodRanker, SuppressBlank, SuppressRepeat

BOS, SPEAKER_SEPARATOR, EOS = 4096, 4097, 4098
DEFAULT_BEAM_SIZE = 20
DEFAULT_TEMPERATURE = 1.0


@dataclass
class GenerationResult:
    tokens: list[int]
    avg_logprob: float
    truncated: bool
    steps: int


@torch.inference_mode()
def generate(model, features, beam_size=DEFAULT_BEAM_SIZE, temperature=DEFAULT_TEMPERATURE,
             max_tokens=None, length_penalty=None):
    if features.shape[0] != 1:
        raise ValueError("The public pipeline processes one audio file at a time.")
    if beam_size < 1 or temperature < 0 or (beam_size > 1 and temperature <= 0):
        raise ValueError("beam_size must be positive; beam search requires temperature > 0.")
    if length_penalty is not None and not 0 <= length_penalty <= 1:
        raise ValueError("length_penalty must be in [0, 1].")
    # The old decoder stops after n_text_ctx // 2 generated tokens.
    limit = model.dims.n_text_ctx // 2 if max_tokens is None else max_tokens
    if not 1 <= limit <= model.dims.n_text_ctx - 1:
        raise ValueError("max_tokens must be between 1 and n_text_ctx - 1.")
    inference = PyTorchInference(model, 1)
    search = (BeamSearchDecoder(beam_size, EOS, inference, temperature)
              if beam_size > 1 else GreedyDecoder(temperature, EOS))
    search.reset()
    tokens = torch.full((beam_size, 1), BOS, dtype=torch.long, device=features.device)
    features = features.repeat_interleave(beam_size, dim=0)
    scores = torch.zeros(beam_size, device=features.device)
    filters = [SuppressBlank(1), SuppressRepeat()]
    try:
        for step in range(limit):
            logits = inference.logits(tokens, features)[:, -1]
            for filt in filters:
                filt.apply(logits, tokens)
            tokens, completed = search.update(tokens, logits, scores)
            if completed:
                break
    finally:
        inference.cleanup_caching()
    # Distinguish genuine EOS candidates from the synthetic EOS added at finalize.
    finished = set(search.finished_sequences[0]) if beam_size > 1 else None
    greedy_finished = bool((tokens[:, -1] == EOS).all())
    candidates, sums = search.finalize(tokens.reshape(1, beam_size, -1), scores.reshape(1, beam_size))
    raw_candidates = candidates[0]
    sliced = [[t[1:(t == EOS).nonzero()[0, 0]] for t in candidates[0]]]
    index = int(MaximumLikelihoodRanker(length_penalty).rank(sliced, sums)[0])
    chosen = sliced[0][index].tolist()
    truncated = (tuple(raw_candidates[index].tolist()) not in finished
                 if beam_size > 1 else not greedy_finished)
    return GenerationResult(chosen, float(sums[0][index]) / (len(chosen) + 1), truncated, step + 1)
