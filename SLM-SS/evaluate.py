"""Evaluate explicit mixture/GT manifests with WER, UTMOS, DNSMOS, PESQ, LPS, SBS and SpkSim."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

from metrics import ASR_BEAM_SIZE, DEFAULT_WER_MODEL

HERE = Path(__file__).resolve().parent
METRICS = ["wer", "utmos", "dnsmos", "pesq", "lps", "sbs", "spksim"]


def resolve(base, path):
    p = Path(path)
    return p if p.is_absolute() else base / p


def score_quality(metrics, backends, paths, refs, base, mos_selection, record):
    """Share PESQ matching when requested, keeping all-stream MOS independent."""
    matched = mos_selection == "pesq_matched"
    mos_indices = list(range(len(paths)))
    pred_audio = None
    if not matched and any(m in metrics for m in ("utmos", "dnsmos")):
        record["mos_assignment"] = mos_indices

    if "pesq" in metrics or matched:
        try:
            if not refs:
                raise ValueError("PESQ matching requires reference audio.")
            from metrics.quality import read_16k, match_pesq
            pred_audio = [read_16k(path) for path in paths]
            reference_audio = [read_16k(resolve(base, r["audio"])) for r in refs]
            assignment, scores = match_pesq(reference_audio, pred_audio)
            if not scores or not np.isfinite(scores).all():
                raise ValueError("PESQ produced empty or non-finite scores.")
            record["quality_assignment"] = assignment
            record["quality_dropped_extra_streams"] = len(paths) - len(assignment)
            if "pesq" in metrics:
                record["metrics"]["pesq"] = scores
            if matched:
                mos_indices = assignment
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            if matched:
                record["errors"].update(dict.fromkeys(metrics, message))
                return
            record["errors"]["pesq"] = message

    for metric in metrics:
        if metric == "pesq":
            continue
        try:
            if metric == "utmos":
                if pred_audio is None:
                    from metrics.quality import read_16k
                    pred_audio = [read_16k(path) for path in paths]
                scores = [backends[metric].score(pred_audio[i]) for i in mos_indices]
            else:
                scores = [float(backends[metric](str(paths[i]))[0]) for i in mos_indices]
            if not scores or not np.isfinite(scores).all():
                raise ValueError("Metric produced empty or non-finite scores.")
            record["metrics"][metric] = scores
        except Exception as error:
            record["errors"][metric] = f"{type(error).__name__}: {error}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="JSONL: id, references [{audio,text}]. Paths relative to manifest.")
    pred = p.add_mutually_exclusive_group(required=True)
    pred.add_argument("--results", help="inference.py results.jsonl; includes failures and truncation status.")
    pred.add_argument("--prediction-dir", help="Directory of {id}_{speaker}.wav (no inference status available).")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=METRICS,
                   help="Metrics to evaluate; defaults to all metrics in one report.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--assets-dir", default=str(HERE / "metrics/assets"))
    p.add_argument("--wer-model", default=DEFAULT_WER_MODEL,
                   help="English WER recognizer: whisper-base or an ESPnet model tag (default: %(default)s).")
    p.add_argument("--lps-model", default="facebook/wav2vec2-lv-60-espeak-cv-ft", help="Hugging Face model ID or local model directory.")
    p.add_argument("--sbs-model", default="utter-project/mHuBERT-147", help="Hugging Face model ID or local model directory; uses hidden_states[8].")
    p.add_argument("--spksim-model", default="microsoft/wavlm-base-plus-sv",
                   help="Hugging Face ID or local directory for a WavLM speaker verification model with an X-vector head.")
    p.add_argument("--offline", action="store_true", help="Use cached/local evaluation models without network checks.")
    p.add_argument("--mos-selection", choices=["pesq_matched", "all"], default="pesq_matched",
                   help="Default retains legacy PESQ-based stream selection, even for MOS-only evaluation.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    args.metrics = list(dict.fromkeys(args.metrics))
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    manifest = Path(args.manifest).resolve()
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        p.error("Manifest must contain unique IDs and at least one sample.")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        p.error("Output directory is not empty; choose another or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    result_rows = {}
    if args.results:
        for line in Path(args.results).read_text().splitlines():
            row = json.loads(line)
            if row["id"] in result_rows:
                p.error(f"Duplicate prediction ID: {row['id']}")
            result_rows[row["id"]] = row
    assets = Path(args.assets_dir)
    backends, initialization_errors = {}, {}
    for metric in args.metrics:
        try:
            print(f"Initializing {metric}...", flush=True)
            if metric == "wer":
                from metrics.wer import WER
                backends[metric] = WER(args.device, args.wer_model, offline=args.offline)
            elif metric == "utmos":
                from metrics.utmos import UTMOS
                backends[metric] = UTMOS(assets / "utmos.ckpt", assets / "wav2vec_small.pt", args.device)
            elif metric == "dnsmos":
                from metrics.dnsmos import ComputeScore
                backends[metric] = ComputeScore(str(assets / "sig_bak_ovr.onnx"))
            elif metric == "lps":
                from metrics.lps import LPS
                backends[metric] = LPS(args.device, args.lps_model, args.offline)
            elif metric == "sbs":
                from metrics.sbs import SBS
                backends[metric] = SBS(args.device, args.sbs_model, args.offline)
            elif metric == "spksim":
                from metrics.spksim import SpkSim
                backends[metric] = SpkSim(args.device, args.spksim_model, args.offline)
            elif metric == "pesq":
                import pesq
        except Exception as error:
            initialization_errors[metric] = f"{type(error).__name__}: {error}"
    values = {metric: [] for metric in args.metrics}
    valid_mixtures = {metric: 0 for metric in args.metrics}
    wer_counts = dict(delete=0, insert=0, replace=0, equal=0)
    n_failed, dropped = 0, {}
    with (out / "samples.jsonl").open("w") as stream:
        for row in rows:
            sid = row["id"]
            record = {"id": sid, "metrics": {}, "errors": dict(initialization_errors)}
            refs = row.get("references", [])
            if args.results:
                prediction = result_rows.get(sid, {"status": "missing", "audio": []})
                paths = [resolve(Path(args.results).resolve().parent, a) for a in prediction.get("audio", [])]
                status = prediction["status"]
            else:
                folder = Path(args.prediction_dir)
                paths = sorted((x for x in folder.glob(f"{sid}_*.wav") if x.stem[len(sid) + 1:].isdigit()),
                               key=lambda x: int(x.stem[len(sid) + 1:]))
                status = "ok" if paths else "missing"
            if status != "ok" or not paths:
                record["errors"]["prediction"] = f"Prediction status: {status}; outputs: {len(paths)}"
            else:
                quality = [m for m in args.metrics if m in ("utmos", "dnsmos", "pesq") and m not in initialization_errors]
                if quality:
                    score_quality(quality, backends, paths, refs, manifest.parent, args.mos_selection, record)
                    if "quality_dropped_extra_streams" in record:
                        dropped["quality"] = dropped.get("quality", 0) + record["quality_dropped_extra_streams"]
                    for metric in quality:
                        if metric in record["metrics"]:
                            values[metric].extend(record["metrics"][metric])
                            valid_mixtures[metric] += 1
                for metric in ("lps", "sbs", "spksim"):
                    if metric not in args.metrics or metric in initialization_errors:
                        continue
                    try:
                        reference_paths = [resolve(manifest.parent, r["audio"]) for r in refs]
                        score = backends[metric].score(reference_paths, paths)
                        record["metrics"][metric] = score["scores"]
                        record[f"{metric}_details"] = {k: v for k, v in score.items() if k != "scores"}
                        values[metric].extend(score["scores"])
                        valid_mixtures[metric] += 1
                        dropped[metric] = dropped.get(metric, 0) + score["dropped_extra_streams"]
                    except Exception as error:
                        record["errors"][metric] = f"{type(error).__name__}: {error}"
                if "wer" in args.metrics and "wer" not in initialization_errors:
                    try:
                        if not refs:
                            raise ValueError("WER requires reference transcripts.")
                        score = backends["wer"].score([r["text"] for r in refs], paths)
                        # Validate every stream before committing any counts for this mixture.
                        if len(score["counts"]) != len(refs):
                            raise ValueError("Expected one WER count per reference transcript.")
                        rates = []
                        totals = dict.fromkeys(wer_counts, 0)
                        for count in score["counts"]:
                            den = count["delete"] + count["replace"] + count["equal"]
                            if den <= 0:
                                raise ValueError("WER requires nonempty normalized reference transcripts.")
                            rates.append((count["delete"] + count["replace"] + count["insert"]) / den)
                            for key in totals:
                                totals[key] += count[key]
                        if not np.isfinite(score["wer"]) or not np.isfinite(rates).all():
                            raise ValueError("WER produced non-finite scores.")
                        dropped["wer"] = dropped.get("wer", 0) + score["dropped_extra_streams"]
                        record["metrics"]["wer"] = score
                        values["wer"].extend(rates)
                        for key in totals:
                            wer_counts[key] += totals[key]
                        valid_mixtures["wer"] += 1
                    except Exception as error:
                        record["errors"]["wer"] = f"{type(error).__name__}: {error}"
            if record["errors"]:
                n_failed += 1
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            print(json.dumps(record, allow_nan=False), flush=True)
    summary = {
        "requested_mixtures": len(rows), "mixtures_with_any_error": n_failed,
        "initialization_errors": initialization_errors, "dropped_extra_streams": dropped,
        "mos_selection": args.mos_selection,
        "dnsmos_definition": "mean(calibrated SIG, calibrated BAK, calibrated OVRL)",
        "metrics": {},
    }
    for metric, scores in values.items():
        item = {"valid_mixtures": valid_mixtures[metric], "scored_streams": len(scores),
                "mean": float(np.mean(scores)) if scores else None,
                "std": float(np.std(scores)) if scores else None}
        if metric == "wer":
            denominator = wer_counts["delete"] + wer_counts["replace"] + wer_counts["equal"]
            item.update(model=args.wer_model, beam_size=ASR_BEAM_SIZE, normalization="whisper_basic", language="en",
                        counts=wer_counts, reference_words=denominator,
                        pooled=(wer_counts["delete"] + wer_counts["replace"] + wer_counts["insert"]) / denominator if denominator else None)
        elif metric == "lps":
            item.update(model=args.lps_model, sample_rate=16000,
                        definition="1 - phoneme_edit_distance / reference_phoneme_count",
                        matching="independent maximum-sum PIT")
        elif metric == "sbs":
            item.update(model=args.sbs_model, sample_rate=16000, hidden_state_index=8,
                        definition="SpeechBERTScore precision (generated-to-reference)",
                        matching="independent maximum-sum PIT")
        elif metric == "spksim":
            item.update(model=args.spksim_model, sample_rate=16000,
                        definition="Cosine similarity of WavLM-SV utterance X-vectors",
                        matching="independent maximum-sum PIT")
        summary["metrics"][metric] = item
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return int(n_failed > 0 or bool(initialization_errors))


if __name__ == "__main__":
    raise SystemExit(main())
