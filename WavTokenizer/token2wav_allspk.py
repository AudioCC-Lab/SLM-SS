"""Decode the same id/inf JSONL format as the original research script."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from WavTokenizer.codec import WavTokenizerCodec, save_sequence, validate_sample_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out = Path(args.save_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        p.error("Output directory is not empty; choose another or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.jsonl).resolve() == (out / "results.jsonl").resolve():
        p.error("Input JSONL and output report must be different files.")
    codec = None
    seen = set()
    total = failures = 0
    with open(args.jsonl) as source, (out / "results.jsonl").open("w") as report:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            total += 1
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("Expected a JSON object.")
                sid = item.get("id")
                validate_sample_id(sid)
                if sid in seen:
                    raise ValueError(f"Duplicate sample ID: {sid}")
            except ValueError as error:
                # Keep results.jsonl keyed by unique IDs for evaluate.py.
                print(f"{args.jsonl}:{line_no}: {error}", file=sys.stderr)
                failures += 1
                continue
            seen.add(sid)
            if codec is None:
                codec = WavTokenizerCodec(args.config, args.checkpoint, args.device)
            row = {"id": sid, "truncated": item.get("truncated", False)}
            try:
                if not isinstance(row["truncated"], bool):
                    raise ValueError("Expected 'truncated' to be a boolean.")
                row.update(status="truncated" if row["truncated"] else "ok",
                           audio=save_sequence(item.get("inf"), sid, out, codec))
                if row["truncated"]:
                    failures += 1
            except ValueError as error:
                row.update(status="invalid_tokens", error=str(error), audio=[])
                failures += 1
            except (OSError, RuntimeError) as error:
                row.update(status="error", error=str(error), audio=[])
                failures += 1
            report.write(json.dumps(row) + "\n")
            report.flush()
    if not total:
        p.error("Input JSONL must contain at least one record.")
    print(json.dumps({"total": total, "saved": total - failures, "failed": failures}))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
