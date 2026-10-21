"""Levenshtein phoneme similarity, matching GraduationDesign's evaluator."""
import torch
from Levenshtein import distance
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .similarity import match_similarity, read_audio, validate_streams


class LPS:
    def __init__(self, device="cpu", model="facebook/wav2vec2-lv-60-espeak-cv-ft", offline=False):
        self.device = torch.device(device)
        # Only audio preprocessing and CTC decoding are used. Text-to-phoneme
        # conversion is unnecessary, so no phonemizer/eSpeak backend is needed.
        self.processor = Wav2Vec2Processor.from_pretrained(
            model, do_phonemize=False, local_files_only=offline,
        )
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model, local_files_only=offline,
        ).to(self.device).eval()

    def phonemes(self, path):
        inputs = self.processor(
            read_audio(path), return_tensors="pt", sampling_rate=16000,
        ).input_values.to(self.device)
        ids = self.model(inputs).logits.argmax(dim=-1)
        text = self.processor.batch_decode(ids)[0]
        return text.split(" ") if text.strip() else []

    @torch.inference_mode()
    def score(self, references, predictions):
        validate_streams(references, predictions)
        refs = [self.phonemes(path) for path in references]
        if any(not seq for seq in refs):
            raise ValueError("LPS is undefined for an empty reference phoneme sequence.")
        preds = [self.phonemes(path) for path in predictions]
        # Negative similarity is valid: do not clamp to [0, 1].
        matrix = [[1.0 - distance(pred, ref) / len(ref) for pred in preds] for ref in refs]
        result = match_similarity(matrix)
        result.update(reference_phonemes=refs, prediction_phonemes=preds)
        return result
