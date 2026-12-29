"""Install the public PyTorch checkpoints on the first local demo run."""

import hashlib
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


SEPARATOR = "SLM-SS/checkpoints/l_s.ckpt"
CODEC = "WavTokenizer/checkpoints/wavtokenizer_75.ckpt"
SEPARATOR_SHA256 = "6cbc41d368f6b0242f513f4b628d70a755534a7a0f6a0065e80255d8bf826355"


def _download(repo_id, revision, filename):
    from huggingface_hub import hf_hub_download

    print(f"Fetching {repo_id}/{filename} from Hugging Face...", flush=True)
    return Path(hf_hub_download(repo_id=repo_id, revision=revision, filename=filename, token=False))


def _separator(output):
    source = _download("AudioCC-Lab/SLM-SS", "d1e68aa3eaca9c9f8e6328f1b5b27e435eddf408", SEPARATOR)
    digest = hashlib.sha256()
    with source.open("rb") as src, output.open("xb") as dst:
        for chunk in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            dst.write(chunk)
    if digest.hexdigest() != SEPARATOR_SHA256:
        raise ValueError("Downloaded l_s.ckpt failed SHA-256 verification.")


def _codec(output):
    tools = str(Path(__file__).resolve().parents[2] / "SLM-SS" / "tools")
    sys.path.insert(0, tools)
    try:
        from prepare_external_checkpoint import convert
    finally:
        sys.path.remove(tools)

    source = _download("novateur/WavTokenizer-large-speech-75token",
                       "f0eafde4078a49b3875d79d33632a252dcd02f60",
                       "wavtokenizer_large_speech_320_v2.ckpt")
    # The release converter verifies the upstream SHA-256 before deserializing.
    convert("wavtokenizer", source, output)


def prepare_assets(root: Path, offline: bool = False) -> None:
    """Reuse existing checkpoints. Offline mode only checks the two local paths."""
    missing = []
    for name, install in ((SEPARATOR, _separator), (CODEC, _codec)):
        target = Path(root) / name
        if target.is_file():
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Expected a checkpoint file at {target}")
        missing.append((target, install))
    if missing and offline:
        paths = ", ".join(str(path) for path, _ in missing)
        raise FileNotFoundError(f"Missing checkpoints: {paths}. Run once without --offline to download them.")

    for target, install in missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            install(staged)
            # Publish complete files only. Unlike replace(), link() cannot
            # overwrite a checkpoint created by another process during setup.
            os.link(staged, target)
        print(f"Ready: {target}", flush=True)
