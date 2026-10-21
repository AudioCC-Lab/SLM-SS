"""Utterance-level speaker similarity using WavLM-SV X-vectors."""
import torch
from torch.nn import functional as F
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

from .similarity import match_similarity, read_audio, validate_streams


class SpkSim:
    def __init__(self, device="cpu", model="microsoft/wavlm-base-plus-sv", offline=False):
        self.device = torch.device(device)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model, local_files_only=offline)
        self.model = WavLMForXVector.from_pretrained(model, local_files_only=offline).to(self.device).eval()

    def embedding(self, path):
        audio = read_audio(path)
        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        vector = self.model(**inputs.to(self.device)).embeddings[0]
        if not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError(f"Invalid speaker embedding: {path}")
        return F.normalize(vector, dim=0)

    @torch.inference_mode()
    def score(self, references, predictions):
        validate_streams(references, predictions)
        refs = torch.stack([self.embedding(path) for path in references])
        preds = torch.stack([self.embedding(path) for path in predictions])
        cosine = (refs @ preds.T).clamp(-1, 1)
        return match_similarity(cosine.cpu().numpy())
