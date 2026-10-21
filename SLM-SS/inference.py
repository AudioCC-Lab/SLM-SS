"""Separate arbitrary audio files with a released SLM-SS checkpoint."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from utils.audio import load_input
from utils.checkpoint import load_separator
from generation.decoding import generate
from WavTokenizer.codec import WavTokenizerCodec, save_sequence

EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def collect_inputs(input_path=None, manifest=None):
    if manifest:
        manifest = Path(manifest).resolve()
        rows = []
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = Path(row["audio"])
            rows.append((row["id"], audio if audio.is_absolute() else manifest.parent / audio))
    else:
        path = Path(input_path).resolve()
        files = sorted(x for x in path.rglob("*") if x.suffix.lower() in EXTENSIONS) if path.is_dir() else [path]
        rows = []
        for file in files:
            sid = re.sub(r"[^A-Za-z0-9_.-]", "_", file.stem)
            if path.is_dir():
                sid += "_" + hashlib.sha256(str(file.relative_to(path)).encode()).hexdigest()[:10]
            rows.append((sid, file))
    if not rows:
        raise ValueError("No supported audio files found.")
    seen = set()
    for sid, file in rows:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", sid) or sid in (".", "..") or sid in seen:
            raise ValueError(f"Invalid or duplicate sample ID: {sid}")
        if not file.is_file():
            raise FileNotFoundError(file)
        seen.add(sid)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", help="Audio file or directory (searched recursively).")
    inputs.add_argument("--manifest", help="JSONL with id and audio; paths relative to the manifest.")
    parser.add_argument("--model", choices=["l_s", "l_l"], default="l_s")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--codec-config")
    parser.add_argument("--codec-checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--seed", type=int, default=2002)
    parser.add_argument("--tokens-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    rows = collect_inputs(args.input, args.manifest)
    out = Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        parser.error("Output directory is not empty; choose another or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config_path = Path(args.config or HERE / f"configs/{args.model}.yaml")
    checkpoint_path = Path(args.checkpoint or HERE / f"checkpoints/{args.model}.ckpt")
    model, config = load_separator(config_path, checkpoint_path, args.device)
    codec = None if args.tokens_only else WavTokenizerCodec(args.codec_config, args.codec_checkpoint, args.device)
    run_config = dict(vars(args), resolved_config=str(config_path.resolve()),
                      resolved_checkpoint=str(checkpoint_path.resolve()), model_config=config,
                      torch_version=str(torch.__version__))
    (out / "run_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False))
    failures = 0
    with (out / "tokens.jsonl").open("w") as tokens_file, (out / "results.jsonl").open("w") as results_file:
        for sid, path in rows:
            record = {"id": sid, "input": str(path.resolve()), "audio": []}
            start = time.perf_counter()
            try:
                audio, info = load_input(path)
                with torch.inference_mode():
                    features = model.encode(audio.unsqueeze(0).to(args.device))
                    result = generate(model, features, args.beam_size, args.temperature, args.max_tokens)
                token_record = {"id": sid, "inf": result.tokens, "truncated": result.truncated}
                tokens_file.write(json.dumps(token_record) + "\n")
                tokens_file.flush()
                record.update(info, token_count=len(result.tokens), avg_logprob=result.avg_logprob,
                              truncated=result.truncated, generation_steps=result.steps)
                if codec is not None:
                    record["audio"] = save_sequence(result.tokens, sid, out / "audio", codec)
                record["status"] = "truncated" if result.truncated else "ok"
                if result.truncated:
                    failures += 1
            except Exception as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                failures += 1
            record["elapsed_seconds"] = time.perf_counter() - start
            results_file.write(json.dumps(record, allow_nan=False) + "\n")
            results_file.flush()
            print(json.dumps(record, allow_nan=False), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
