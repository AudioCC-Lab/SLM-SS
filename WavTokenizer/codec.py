"""Single-codebook WavTokenizer inference and the shared legacy postprocessor."""
from pathlib import Path
import re
import torch
from torch import nn
import yaml
import soundfile as sf
from .decoder.feature_extractors import EncodecFeatures
from .decoder.models import VocosBackbone
from .decoder.heads import ISTFTHead

ROOT = Path(__file__).resolve().parent


class WavTokenizerCodec(nn.Module):
    def __init__(self, config_path=None, checkpoint_path=None, device="cpu"):
        super().__init__()
        config_path = Path(config_path or ROOT / "configs/wavtokenizer_75.yaml")
        checkpoint_path = Path(checkpoint_path or ROOT / "checkpoints/wavtokenizer_75.ckpt")
        cfg = yaml.safe_load(config_path.read_text())
        self.sample_rate = cfg["sample_rate"]
        self.feature_extractor = EncodecFeatures(**cfg["feature_extractor"])
        self.backbone = VocosBackbone(**cfg["backbone"])
        self.head = ISTFTHead(**cfg["head"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("config") != cfg:
            raise ValueError("Codec YAML and checkpoint do not match.")
        self.load_state_dict(checkpoint["state_dict"], strict=True)
        self.eval().to(device)

    @torch.inference_mode()
    def decode_codes(self, codes):
        device = next(self.parameters()).device
        codes = torch.as_tensor(codes, dtype=torch.long, device=device)
        if codes.ndim != 1 or codes.numel() == 0 or bool(((codes < 0) | (codes > 4095)).any()):
            raise ValueError("Expected a nonempty one-dimensional sequence of codes in [0, 4095].")
        # Exactly the single-codebook path used by codes_to_features().
        table = torch.cat([vq.codebook for vq in self.feature_extractor.encodec.quantizer.vq.layers], dim=0)
        features = nn.functional.embedding(codes[None, None, :], table).sum(dim=0).transpose(1, 2)
        bandwidth_id = torch.tensor([0], device=device)
        return self.head(self.backbone(features, bandwidth_id=bandwidth_id)).detach().cpu()


def split_by_value(tokens, sep=4097):
    speakers, current = [], []
    for token in tokens:
        if type(token) is not int:
            raise ValueError("Tokens must be integers.")
        if token == sep:
            if current:
                speakers.append(current)
                current = []
        else:
            current.append(token)
    if current:
        speakers.append(current)
    return speakers


def validate_token_sequence(tokens):
    """Return nonempty speaker streams after applying the release's token rules."""
    if not isinstance(tokens, (list, tuple)):
        raise ValueError("Expected a sequence of integer tokens in 'inf'.")
    speakers = split_by_value(tokens)
    if len(speakers) not in (2, 3):
        raise ValueError(f"Expected 2 or 3 speaker streams, got {len(speakers)}.")
    if any(t < 0 or t > 4095 for speaker in speakers for t in speaker):
        raise ValueError("Invalid audio token outside [0, 4095].")
    return speakers


def decode_token_sequence(tokens, codec):
    return [codec.decode_codes(speaker) for speaker in validate_token_sequence(tokens)]


def validate_sample_id(sample_id):
    if not isinstance(sample_id, str) or sample_id in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", sample_id):
        raise ValueError(f"Invalid sample ID: {sample_id!r}. Use letters, digits, '.', '_' or '-'.")


def save_sequence(tokens, sample_id, output_dir, codec):
    validate_sample_id(sample_id)
    waves = decode_token_sequence(tokens, codec)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, waveform in enumerate(waves):
        path = output_dir / f"{sample_id}_{i}.wav"
        # torchaudio.save's WAV default in the reference script is PCM16.
        sf.write(path, waveform.squeeze(0).numpy(), codec.sample_rate, subtype="PCM_16")
        paths.append(str(path.resolve()))
    return paths
