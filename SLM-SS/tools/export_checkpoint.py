"""One-time export of trusted research checkpoints to portable tensor checkpoints.

Only this conversion tool reads Python-object YAML / legacy pickle checkpoints.
The public inference loaders use safe YAML and weights_only=True.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from models.separator import Separator


def plain(value):
    if hasattr(value, "__dict__"):
        return {k: plain(v) for k, v in vars(value).items()}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    raise TypeError(f"Nonportable configuration value: {type(value)}")


def export(source, codec_source):
    (HERE / "configs").mkdir(exist_ok=True)
    (HERE / "checkpoints").mkdir(exist_ok=True)
    report = {}
    for variant in ("l_s", "l_l"):
        folder = source / "exp/wavtokenizer_scale/librimix_wavlm" / variant
        old = plain(yaml.unsafe_load((folder / "hparams.yaml").read_text())["cfg"])
        base = torch.load(source / old["wavlm_path"], map_location="cpu", weights_only=False)
        cfg = {
            "format_version": 1, "variant": variant, "codec": "wavtokenizer_75",
            "encoder": plain(base["cfg"]),
            "decoder": {k: v for k, v in old["model_dims"].items() if k.startswith("n_text_") or k == "n_vocab"},
            "adapter": {"enabled": not old["use_lora"], "dim": old["adapter_dim"]},
            "audio": {"input_sample_rate": 16000, "min_samples": 8000, "peak_scale": 0.5},
        }
        del base
        ckpt = torch.load(folder / "checkpoints/best.ckpt", map_location="cpu", weights_only=False)
        raw = ckpt.get("state_dict", ckpt)
        state, aliases = {}, 0
        for key, value in raw.items():
            name = key[len("w_model."):] if key.startswith("w_model.decoder.") else key
            if name in state:
                if not torch.equal(state[name], value):
                    raise ValueError(f"Conflicting duplicate key: {name}")
                aliases += 1
            else:
                state[name] = value
        model = Separator(cfg)
        model.load_state_dict(state, strict=True)
        target = HERE / f"checkpoints/{variant}.ckpt"
        torch.save({"format_version": 1, "config": cfg, "state_dict": model.state_dict()}, target)
        (HERE / f"configs/{variant}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        report[variant] = {"parameters": sum(p.numel() for p in model.parameters()),
                           "bytes": target.stat().st_size, "duplicate_decoder_keys_removed": aliases,
                           "strict_load": True}
        print(json.dumps({variant: report[variant]}), flush=True)
        del model, state, raw, ckpt

    cfg_old = yaml.safe_load((codec_source / "configs/wavtokenizer_75.yaml").read_text())["model"]["init_args"]
    cfg = {"format_version": 1, "sample_rate": 24000,
           **{name: cfg_old[name]["init_args"] for name in ("feature_extractor", "backbone", "head")}}
    folder = ROOT / "WavTokenizer"
    (folder / "configs").mkdir(exist_ok=True)
    (folder / "checkpoints").mkdir(exist_ok=True)
    ckpt = torch.load(codec_source / "wavtokenizer_75.ckpt", map_location="cpu", weights_only=False)
    state = {k: v for k, v in ckpt["state_dict"].items() if k.startswith(("backbone.", "head.", "feature_extractor."))}
    target = folder / "checkpoints/wavtokenizer_75.ckpt"
    torch.save({"format_version": 1, "config": cfg, "state_dict": state}, target)
    (folder / "configs/wavtokenizer_75.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    report["codec"] = {"bytes": target.stat().st_size, "state_keys": len(state)}
    (ROOT / "validation").mkdir(exist_ok=True)
    (ROOT / "validation/export.json").write_text(json.dumps(report, indent=2) + "\n")
    paths = sorted((HERE / "checkpoints").glob("*.ckpt")) + sorted((HERE / "configs").glob("*.yaml"))
    paths += sorted((folder / "checkpoints").glob("*.ckpt")) + sorted((folder / "configs").glob("*.yaml"))
    lines = []
    for path in paths:
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest() if sys.version_info >= (3, 11) else hash_file(path)
        lines.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    (ROOT / "checksums.sha256").write_text("\n".join(lines) + "\n")


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--codec-source", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(args.source, args.codec_source)
