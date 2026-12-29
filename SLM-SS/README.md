# SLM-SS inference and evaluation

This directory implements the single-codebook WavTokenizer system from
[Section III-G of the IEEE T-ASLP paper](https://doi.org/10.1109/TASLPRO.2026.3751943).
The `l_s` and `l_l` checkpoints correspond to rows l-s and l-l of Table VI.

`inference.py` accepts an audio file, directory, or explicit JSONL manifest.
It constructs a pure `torch.nn.Module` from the exported YAML/CKPT and invokes
the sibling WavTokenizer package when waveform output is requested.
Inference uses beam size 20, temperature 1.0 and batch size 1 by default.
With `--precision auto`, the separator uses FP16 mixed precision on CUDA
and FP32 on CPU. WavTokenizer reconstructs the waveforms in FP32.

`evaluate.py` reports WER, UTMOS, DNSMOS, PESQ, LPS, SBS and SpkSim together.
Use `--metrics spksim` for speaker similarity alone. The evaluator compares
WavLM-SV X-vectors from reference and predicted audio at 16 kHz and selects
the one-to-one assignment with the highest total cosine similarity.
Only the requested evaluation models are loaded.

For English WER, `--metrics wer` uses Whisper base by default (Section IV-A).
Pass `--wer-model espnet/owsm_v3.1_ebf` to select the earlier OWSM backend.
The report records the model, ASR beam and text normalization. The
[two-speaker example](../README.md#two-speaker-example) includes both
separation and evaluation commands.

See the outer [README](../README.md) for executable commands and input/output
contracts. This directory contains no trainer, dataset cache or NAR model.
