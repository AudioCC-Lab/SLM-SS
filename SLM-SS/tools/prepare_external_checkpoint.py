"""Convert official third-party checkpoints locally without changing the originals."""
import argparse
import hashlib
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "wavtokenizer": {
        "filename": "wavtokenizer_large_speech_320_v2.ckpt",
        "sha256": "5dd430d5f0d96e2313babb1b896d0f990b65bfd143b2894fc3851cfc3cca9846",
    },
    "utmos": {
        "filename": "epoch=3-step=7459.ckpt",
        "sha256": "44c57e3e4135a243b43d2c82b6a693fcd56f15f9ad0e1eb2a8b31fdecd3a49b8",
    },
}


def convert(kind, source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or output.exists():
        raise FileExistsError("Choose a new output file; existing files are never overwritten.")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    expected = SOURCES[kind]
    if digest.hexdigest() != expected["sha256"]:
        raise ValueError(
            f"Expected the official {expected['filename']} checkpoint. "
            "SHA-256 does not match; see the README for the exact download."
        )
    # Only the exact, hash-verified upstream checkpoint reaches the legacy
    # pickle loader. Normal inference continues to use weights_only=True.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    if kind == "wavtokenizer":
        state = {
            key: value for key, value in state.items()
            if key.startswith(("feature_extractor.", "backbone.", "head."))
        }
        config = yaml.safe_load(
            (ROOT / "WavTokenizer/configs/wavtokenizer_75.yaml").read_text()
        )
        result = {"format_version": 1, "config": config, "state_dict": state}
    else:
        result = {"state_dict": state}
    if not state or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Expected a nonempty tensor-only model state.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(result, stream)
    print(f"Saved {len(state)} model tensors to {output}. Original preserved: {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=sorted(SOURCES), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.kind, args.source, args.output)


if __name__ == "__main__":
    main()
