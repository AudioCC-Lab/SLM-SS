"""Decode the same id/inf JSONL format as the original research script."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from WavTokenizer.codec import WavTokenizerCodec, save_sequence


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out = Path(args.save_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        p.error("Output directory is not empty; choose another or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    codec = WavTokenizerCodec(args.config, args.checkpoint, args.device)
    seen, failures = set(), 0
    with open(args.jsonl) as source, (out / "results.jsonl").open("w") as report:
        for line in source:
            item = json.loads(line)
            sid = item["id"]
            if sid in seen:
                raise ValueError(f"Duplicate sample ID: {sid}")
            seen.add(sid)
            row = {"id": sid, "truncated": bool(item.get("truncated", False))}
            try:
                row.update(status="truncated" if row["truncated"] else "ok",
                           audio=save_sequence(item["inf"], sid, out, codec))
                if row["truncated"]:
                    failures += 1
            except ValueError as error:
                row.update(status="invalid_tokens", error=str(error), audio=[])
                failures += 1
            report.write(json.dumps(row) + "\n")
            report.flush()
    print(json.dumps({"total": len(seen), "saved": len(seen) - failures, "failed": failures}))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
