import hashlib
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from . import ASR_BEAM_SIZE, DEFAULT_WER_MODEL
from .wer_backend import owsm_predict, pooled_wer


def edit_counts(reference, hypothesis, cleaner):
    from Levenshtein import opcodes
    ref, hyp = cleaner(reference).split(), cleaner(hypothesis).split()
    result = dict(delete=0, insert=0, replace=0, equal=0)
    for op, r0, r1, h0, h1 in opcodes(ref, hyp):
        result[op] += h1 - h0 if op == "insert" else r1 - r0
    result.update(ref_text=" ".join(ref), hyp_text=" ".join(hyp))
    return result


class WER:
    def __init__(self, device="cpu", model_tag=DEFAULT_WER_MODEL, offline=False):
        self.model_tag = model_tag
        if model_tag == "whisper-base":
            import whisper
            from whisper.normalizers import BasicTextNormalizer

            name = "base"  # Multilingual Whisper base; English transcription.
            if offline:
                # A model name can trigger a download even with HF_HUB_OFFLINE set.
                cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
                path = cache / "whisper" / "base.pt"
                if not path.is_file():
                    raise FileNotFoundError(f"Whisper base is not cached at {path}. Run once without --offline.")
                expected = whisper._MODELS[name].split("/")[-2]
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Whisper base checksum mismatch: {path}")
                name = str(path)
            self.model = whisper.load_model(name, device=device)
            self.cleaner = BasicTextNormalizer()
            return

        from espnet2.bin.s2t_inference import Speech2Text
        from espnet2.text.cleaner import TextCleaner
        self.model = Speech2Text.from_pretrained(
            model_tag=model_tag, device=device, task_sym="<asr>", beam_size=ASR_BEAM_SIZE, predict_time=False,
        )
        self.cleaner = TextCleaner("whisper_basic")

    @torch.inference_mode()
    def score(self, transcripts, paths):
        if not transcripts or any(not isinstance(t, str) or t.strip() == "<not-available>"
                                  or not self.cleaner(t).split() for t in transcripts):
            raise ValueError("WER requires nonempty reference transcripts.")
        if len(paths) < len(transcripts):
            raise ValueError("Fewer predicted streams than reference transcripts.")
        hypotheses = []
        for path in paths:
            wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != 16000:
                wav = soxr.resample(wav, sr, 16000)
            if not wav.size or not np.isfinite(wav).all():
                raise ValueError(f"Empty or non-finite audio: {path}")
            if self.model_tag == "whisper-base":
                result = self.model.transcribe(wav, language="en", task="transcribe",
                                               beam_size=ASR_BEAM_SIZE, temperature=0.0, fp16=False)
                hypotheses.append(result["text"])
            else:
                hypotheses.append(owsm_predict(self.model, wav, 16000, beam_size=ASR_BEAM_SIZE,
                                               long_form=len(wav) > 480000))
        grid = [[edit_counts(ref, hyp, self.cleaner) for hyp in hypotheses] for ref in transcripts]
        choice = min(permutations(range(len(paths)), len(transcripts)),
                     key=lambda perm: pooled_wer([grid[r][i] for r, i in enumerate(perm)]))
        counts = [grid[r][i] for r, i in enumerate(choice)]
        return {"wer": pooled_wer(counts), "assignment": list(choice),
                "counts": counts, "hypotheses": hypotheses, "dropped_extra_streams": len(paths) - len(choice)}
