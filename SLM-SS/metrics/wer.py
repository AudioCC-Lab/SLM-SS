from itertools import permutations
import soundfile as sf
import soxr
import torch
from .wer_backend import owsm_predict, pooled_wer, wer_counts


def edit_counts(reference, hypothesis, cleaner):
    from Levenshtein import opcodes
    ref, hyp = cleaner(reference).split(), cleaner(hypothesis).split()
    result = dict(delete=0, insert=0, replace=0, equal=0)
    for op, r0, r1, h0, h1 in opcodes(ref, hyp):
        result[op] += h1 - h0 if op == "insert" else r1 - r0
    result.update(ref_text=" ".join(ref), hyp_text=" ".join(hyp))
    return result


class WER:
    def __init__(self, device="cpu", model_tag="espnet/owsm_v3.1_ebf"):
        from espnet2.bin.s2t_inference import Speech2Text
        from espnet2.text.cleaner import TextCleaner
        self.model = Speech2Text.from_pretrained(
            model_tag=model_tag, device=device, task_sym="<asr>", beam_size=5, predict_time=False,
        )
        self.cleaner = TextCleaner("whisper_basic")

    @torch.inference_mode()
    def score(self, transcripts, paths):
        if any(not isinstance(t, str) or not t.strip() or t == "<not-available>" for t in transcripts):
            raise ValueError("WER requires nonempty reference transcripts.")
        if len(paths) < len(transcripts):
            raise ValueError("Fewer predicted streams than reference transcripts.")
        hypotheses = []
        for path in paths:
            wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != 16000:
                wav = soxr.resample(wav, sr, 16000)
            hypotheses.append(owsm_predict(self.model, wav, 16000, beam_size=5,
                                           long_form=len(wav) > 480000))
        grid = [[edit_counts(ref, hyp, self.cleaner) for hyp in hypotheses] for ref in transcripts]
        choice = min(permutations(range(len(paths)), len(transcripts)),
                     key=lambda perm: pooled_wer([grid[r][i] for r, i in enumerate(perm)]))
        counts = [grid[r][i] for r, i in enumerate(choice)]
        return {"wer": pooled_wer(counts), "assignment": list(choice),
                "counts": counts, "hypotheses": hypotheses, "dropped_extra_streams": len(paths) - len(choice)}
