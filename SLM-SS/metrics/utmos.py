"""UTMOS inference without the original Lightning wrapper."""
from pathlib import Path
import torch
from torch import nn
from .utmos_model import load_ssl_model, DomainEmbedding, LDConditioner, Projection


class UTMOS(nn.Module):
    def __init__(self, checkpoint, ssl_checkpoint, device="cpu"):
        super().__init__()
        self.feature_extractors = nn.ModuleList([
            load_ssl_model(str(ssl_checkpoint)), DomainEmbedding(3, 128),
        ])
        dim = sum(module.get_output_dim() for module in self.feature_extractors)
        conditioner = LDConditioner(input_dim=dim, judge_dim=128, num_judges=3000)
        self.output_layers = nn.ModuleList([
            conditioner,
            Projection(input_dim=conditioner.get_output_dim(), hidden_dim=2048,
                       activation=nn.ReLU(), range_clipping=False),
        ])
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.load_state_dict(checkpoint["state_dict"], strict=True)
        self.eval().to(device)

    @torch.inference_mode()
    def score(self, wav_16k):
        device = next(self.parameters()).device
        inputs = {"wav": wav_16k.reshape(1, -1).to(device),
                  "domains": torch.tensor([0], device=device),
                  "judge_id": torch.tensor([288], device=device)}
        output = {}
        for extractor in self.feature_extractors:
            output.update(extractor(inputs))
        for layer in self.output_layers:
            output = layer(output, inputs)
        return float(output.mean(dim=1).squeeze().cpu()) * 2 + 3
