"""Audio preparation and independent PIT matching for reference similarities."""
from itertools import permutations

import numpy as np
import soundfile as sf
import soxr


def read_audio(path):
    """Preserve the research evaluator's mono audio and soxr resampling."""
    audio, rate = sf.read(str(path), dtype="float32")
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Expected nonempty, finite mono audio: {path}")
    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000)
    return audio


def validate_streams(references, predictions):
    if not references:
        raise ValueError("Similarity evaluation requires reference audio.")
    if len(predictions) < len(references):
        raise ValueError("Fewer predicted streams than reference speakers.")


def match_similarity(matrix):
    """Maximize the sum over distinct streams, preserving legacy float32 PIT."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[1] < matrix.shape[0]:
        raise ValueError("Invalid reference/prediction score matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Similarity produced non-finite scores.")
    n_ref, n_pred = matrix.shape
    choice = max(
        permutations(range(n_pred), n_ref),
        key=lambda perm: float(sum(matrix[r, i] for r, i in enumerate(perm))),
    )
    return {
        "scores": [float(matrix[r, i]) for r, i in enumerate(choice)],
        "assignment": list(choice),
        "score_matrix": matrix.tolist(),
        "dropped_extra_streams": n_pred - n_ref,
    }
