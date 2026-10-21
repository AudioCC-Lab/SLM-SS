# SLM-SS inference and evaluation

`inference.py` accepts an audio file, directory, or explicit JSONL manifest.
It constructs a pure `torch.nn.Module` from the exported YAML/CKPT and invokes
the sibling WavTokenizer package when waveform output is requested.

`evaluate.py` reports WER, UTMOS, DNSMOS, PESQ, LPS, SBS and SpkSim together.
Use `--metrics spksim` for speaker similarity alone. The evaluator compares
WavLM-SV X-vectors from reference and predicted audio at 16 kHz and selects
the one-to-one assignment with the highest total cosine similarity.
Only the requested evaluation models are loaded.

See the outer [README](../README.md) for executable commands and input/output
contracts. This directory contains no trainer, dataset cache or NAR model.
