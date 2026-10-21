# Copyright (c) 2024 Takaaki Saeki
# Adapted from https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics
# MIT License; see licenses/DiscreteSpeechMetrics-LICENSE.
"""mHuBERT-147 SpeechBERTScore precision, preserving the research metric."""
import torch
from transformers import AutoModel

from .similarity import match_similarity, read_audio, validate_streams


def speechbert_precision(generated, reference):
    """Mean best reference-frame cosine for each generated frame (not F1)."""
    similarities = torch.matmul(generated, reference.T) / (
        torch.norm(generated, dim=1, keepdim=True)
        * torch.norm(reference, dim=1).unsqueeze(0)
    )
    return similarities.max(dim=1).values.mean().item()


class SBS:
    layer = 8

    def __init__(self, device="cpu", model="utter-project/mHuBERT-147", offline=False):
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(
            model, local_files_only=offline,
        ).to(self.device).eval()

    def features(self, path):
        audio = torch.from_numpy(read_audio(path)).unsqueeze(0).to(self.device)
        # The original toolkit passes raw float32 audio directly, without
        # processor normalization, truncation, or reference-length alignment.
        return self.model(audio, output_hidden_states=True).hidden_states[self.layer].squeeze(0)

    @torch.inference_mode()
    def score(self, references, predictions):
        validate_streams(references, predictions)
        refs = [self.features(path) for path in references]
        preds = [self.features(path) for path in predictions]
        return match_similarity([
            [speechbert_precision(pred, ref) for pred in preds] for ref in refs
        ])
