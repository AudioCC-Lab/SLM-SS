"""PESQ matching and MOS selection reproduce the original quality evaluator."""
from itertools import permutations
import torch
import torchaudio
import soundfile as sf


def read_16k(path):
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.T.copy())
    if sr != 16000:
        audio = torchaudio.functional.resample(audio, sr, 16000)
    return audio.mean(dim=0)


def match_pesq(references, predictions):
    from pesq import pesq, BufferTooShortError, NoUtterancesError
    if len(predictions) < len(references):
        raise ValueError("Fewer predicted streams than reference speakers.")
    matrix = []
    for ref in references:
        row = []
        for pred in predictions:
            length = min(ref.numel(), pred.numel())
            value = None
            if length >= 4000:
                try:
                    value = float(pesq(16000, ref[:length].numpy(), pred[:length].numpy(), "wb"))
                except (ValueError, BufferTooShortError, NoUtterancesError):
                    pass
            row.append(value)
        matrix.append(row)
    best, best_values = None, None
    for choice in permutations(range(len(predictions)), len(references)):
        values = [matrix[r][i] for r, i in enumerate(choice)]
        if any(v is None for v in values):
            continue
        if best is None or sum(values) > sum(best_values):
            best, best_values = choice, values
    if best is None:
        raise ValueError("No valid PESQ permutation (too short, silent, or invalid audio).")
    return list(best), best_values
