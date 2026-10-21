from pathlib import Path
import torch
import yaml
from models.separator import Separator


def load_separator(config_path, checkpoint_path, device="cpu"):
    config = yaml.safe_load(Path(config_path).read_text())
    if config.get("format_version") != 1 or config.get("codec") != "wavtokenizer_75":
        raise ValueError("Unsupported separator configuration.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("config") != config:
        raise ValueError("Checkpoint and YAML configuration do not match.")
    model = Separator(config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().to(device), config
