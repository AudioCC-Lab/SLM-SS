# SLM-SS

[![arXiv](https://img.shields.io/badge/arXiv-2610.27785-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.27785)
[![Hugging Face model weights](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/Herobrinelth/SLM-SS)

Paper: [arXiv:2610.27785](https://arxiv.org/abs/2610.27785)

Model weights: [huggingface.co/Herobrinelth/SLM-SS](https://huggingface.co/Herobrinelth/SLM-SS)

Offline speech separation using a WavLM encoder, an autoregressive audio-token
decoder, and the single-codebook WavTokenizer codec.

[![SLM-SS pipeline from the TASLP paper](docs/figures/pipeline.png)](docs/figures/pipeline.pdf)

The figure presents the full pipeline from the TASLP paper; click it to view the
original PDF. This repository implements the WavLM + AR inference path with a
single-codebook WavTokenizer codec. The paper's EnCodec and NAR stages are shown
for context.

The two sibling directories have separate responsibilities:

- `SLM-SS/`: Model & Inference & Evaluation.
- `WavTokenizer/`: codec loading, speaker-token splitting and waveform decoding.

## Project layout

```text
SLM-SS/                         # Outer project directory
├── README.md
├── docs/figures/               # Paper pipeline figure (PNG and original PDF)
├── environment.yml             # Conda environment specification: slmss
├── deployment/                 # Bundled dependencies and source provenance
├── SLM-SS/                     # AR separator, inference and evaluation
│   ├── configs/                # yamls
│   ├── checkpoints/            # ckpts
│   └── metrics/assets/         # metric assets
├── WavTokenizer/               # Shared codec and token2wav_allspk.py interface
│   ├── configs/
│   └── checkpoints/
└── examples/2mix/              # Mixture, both GT waveforms and transcripts
```



## Installation from a clean machine

The deployment target is **Linux x86_64 (glibc 2.28+) with Conda and an NVIDIA driver compatible
with the PyTorch CUDA 12.8 runtime**. The repository does not require a separate
system CUDA toolkit. CPU execution is also available through `--device cpu`,
but full-length AR inference is substantially slower.

Copy the whole project, including the complete `deployment/` directory, to the new machine.
The YAML references bundled wheels, so copying only `environment.yml` is insufficient.
Run from the outer repository directory:

```bash
conda env create -f environment.yml
conda activate slmss
```

There is no second evaluation dependency-install step. Conda installs
the C/C++ build tools needed by source-only dependencies such as PESQ.
Internet access to Conda channels and Python package indexes is needed during
installation. Model weights are separate assets; see the next section.

The YAML is a curated deployment specification, not an export of the development
machine. It has no local environment prefix or personal filesystem paths.
Python is 3.10, PyTorch/torchaudio are 2.8.0+cu128, and the environment name is
`slmss`.

Two small source-built wheels are included because ESPnet's inference fork is
not a PyPI release, and Fairseq's old native training extensions are unnecessary
for UTMOS inference. Their fixed source revisions, build mode and SHA-256 hashes
are recorded in `deployment/README.md` and `deployment/wheels.json`. These
packages do not require Git or access to the original server.

## Model assets

The [SLM-SS Hugging Face repository](https://huggingface.co/Herobrinelth/SLM-SS)
contains only the two SLM-SS checkpoints and their matching YAML configurations.
Download them from the outer project directory:

```bash
hf download Herobrinelth/SLM-SS \
  --include "SLM-SS/checkpoints/*.ckpt" "SLM-SS/configs/*.yaml" \
  --local-dir .
```

| Model | Encoder | AR layers | AR hidden size | Parameters |
|---|---|---:|---:|---:|
| `l_s` | WavLM Large | 10 | 512 | 363,435,737 |
| `l_l` | WavLM Large | 12 | 1024 | 528,893,657 |

Each separator checkpoint includes its fine-tuned WavLM parameters. No separate
WavLM or Whisper base-model download is needed for separation. YAML and CKPT
configurations must match exactly. Both variants use the same codec.

### Third-party model downloads

Download third-party models from their upstream projects and follow their
respective terms. These weights are not distributed in the SLM-SS Hub repository.

| Component | Official GitHub repository | Required upstream asset | Local runtime path |
|---|---|---|---|
| WavTokenizer | [jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | `novateur/WavTokenizer-large-speech-75token`: `wavtokenizer_large_speech_320_v2.ckpt` | Convert to `WavTokenizer/checkpoints/wavtokenizer_75.ckpt` |
| UTMOS | [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22) | Official [UTMOS demo files](https://huggingface.co/spaces/sarulab-speech/UTMOS-demo/tree/main): `epoch=3-step=7459.ckpt` | Convert to `SLM-SS/metrics/assets/utmos.ckpt` |
| UTMOS SSL backbone | [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec) | `wav2vec_small.pt` from the same official UTMOS demo | `SLM-SS/metrics/assets/wav2vec_small.pt` |
| DNSMOS | [microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | `DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `SLM-SS/metrics/assets/sig_bak_ovr.onnx` |
| WER / OWSM | [espnet/espnet](https://github.com/espnet/espnet) | `espnet/owsm_v3.1_ebf` | Managed by ESPnet's download cache |
| LPS | [huggingface/transformers](https://github.com/huggingface/transformers) | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Hugging Face cache or `--lps-model` directory |
| SBS | [Takaaki-Saeki/DiscreteSpeechMetrics](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics) | [utter-project/mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147) | Hugging Face cache or `--sbs-model` directory |
| SpkSim | [Microsoft WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | Hugging Face cache or `--spksim-model` directory |

Use the exact WavTokenizer **large-speech-75token v2** checkpoint above: other
codec variants have different codebook meanings even when their shapes match.
The original WavTokenizer and UTMOS checkpoints contain training metadata;
convert them locally for the tensor-only loaders before running inference.
The helper verifies the upstream file's SHA-256, preserves the downloaded
original, and refuses to overwrite an existing output.

Download and prepare the codec (required for waveform reconstruction):

```bash
hf download novateur/WavTokenizer-large-speech-75token \
  wavtokenizer_large_speech_320_v2.ckpt \
  --local-dir ../slmss-upstream/wavtokenizer

python SLM-SS/tools/prepare_external_checkpoint.py \
  --kind wavtokenizer \
  --source ../slmss-upstream/wavtokenizer/wavtokenizer_large_speech_320_v2.ckpt \
  --output WavTokenizer/checkpoints/wavtokenizer_75.ckpt
```

The matching codec configuration is already in Git at
`WavTokenizer/configs/wavtokenizer_75.yaml`.

For UTMOS and DNSMOS evaluation, also prepare:

```bash
hf download sarulab-speech/UTMOS-demo \
  "epoch=3-step=7459.ckpt" wav2vec_small.pt \
  --repo-type space --local-dir ../slmss-upstream/utmos

python SLM-SS/tools/prepare_external_checkpoint.py \
  --kind utmos \
  --source "../slmss-upstream/utmos/epoch=3-step=7459.ckpt" \
  --output SLM-SS/metrics/assets/utmos.ckpt

cp -n ../slmss-upstream/utmos/wav2vec_small.pt SLM-SS/metrics/assets/wav2vec_small.pt
curl --fail --location \
  https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx \
  --output SLM-SS/metrics/assets/sig_bak_ovr.onnx
```

OWSM is downloaded from its upstream repository by ESPnet on the first WER
invocation. Run without `--offline` until the ASR model is cached.

For LPS, SBS and SpkSim, download the upstream models into the Hugging Face cache.

```bash
hf download facebook/wav2vec2-lv-60-espeak-cv-ft --include "*.json" "model.safetensors"
hf download utter-project/mHuBERT-147 --include "*.json" "model.safetensors"
hf download microsoft/wavlm-base-plus-sv config.json preprocessor_config.json pytorch_model.bin
```

Without `--offline`, evaluation can download the selected models on first use.
For local directories, use `--lps-model`, `--sbs-model` or `--spksim-model`.
Include the configuration and weights, the LPS processor/tokenizer files
and the SpkSim feature extractor configuration for the respective models.

## Example: separate and evaluate

Run commands from the outer repository directory:

```bash
python SLM-SS/inference.py \
  --model l_s --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/l_s

python SLM-SS/inference.py \
  --model l_l --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/l_l

python SLM-SS/evaluate.py \
  --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl \
  --metrics wer utmos dnsmos pesq lps sbs spksim \
  --output-dir outputs/l_s_metrics
```

The example includes the mixture, two GT waveforms and reference transcripts
from the original GraduationDesign test dataset. Its source ID is
`237-126133-0019_5639-40744-0024`.
Read `examples/2mix/README.md` for provenance and preprocessing.

CLI scripts also work from another working directory when invoked using their
absolute paths. Default model/config paths are resolved relative to the scripts.
Input and output arguments resolve relative to the caller's working directory.
Paths inside manifests resolve relative to the manifest file.

## Your own audio

```bash
python SLM-SS/inference.py --model l_s --input /path/to/mix.wav \
  --output-dir outputs/custom

python SLM-SS/inference.py --model l_l --input /path/to/audio_directory \
  --output-dir outputs/batch --device cuda:0
```

Directory inference searches recursively and processes files sequentially.
File IDs include a relative-path hash to avoid collisions. An explicit JSONL
manifest provides stable user-defined IDs:

```json
{"id":"example","audio":"relative/path/to/mix.wav"}
```

Output includes `tokens.jsonl`, `results.jsonl`, `run_config.yaml`, and
`audio/{id}_{speaker_index}.wav`. Results contain absolute output paths for
evaluation on the same machine; use `--prediction-dir` after moving outputs.
An existing nonempty output directory requires `--overwrite`; this rewrites
records but does not delete unrelated files. Evaluate using `results.jsonl` to
avoid including stale WAV files.

## Independent codec decoding

```bash
python SLM-SS/inference.py --model l_s \
  --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/tokens --tokens-only

python WavTokenizer/token2wav_allspk.py \
  --jsonl outputs/tokens/tokens.jsonl \
  --save_dir outputs/decoded
```

The independent script and integrated inference use the same postprocessor.
Legacy JSONL records with `id` and `inf` are accepted; reference-token fields
are not required.

## Evaluation

- **WER**: OWSM `espnet/owsm_v3.1_ebf`, beam size 5, Whisper basic text
normalization. Minimize pooled WER over assignments to reference transcripts.
Report corpus-pooled WER plus per-stream mean/std and edit counts.
- **PESQ**: 16 kHz wideband, crop each reference/prediction pair to their common
length, require at least 0.25 seconds, maximize total PESQ over assignments.
- **UTMOS**: the original baseline model, domain 0, judge 288, output `2*x+3`.
- **DNSMOS**: preserve the research evaluator's mean of calibrated SIG, BAK and
OVRL. This is **not** OVRL alone or P.808.
- **LPS**: recognize phonemes with `facebook/wav2vec2-lv-60-espeak-cv-ft`, then
compute `1 - edit_distance / reference_phoneme_count`. Higher is better; negative
values are valid. An empty reference phoneme sequence is reported as an error.
- **SBS**: SpeechBERTScore **precision**, using `utter-project/mHuBERT-147`
`hidden_states[8]`. Average each generated frame's best cosine similarity to
reference frames, preserving the research evaluator's direction and layer.
This is not recall or F1.
- **SpkSim** measures speaker similarity with `microsoft/wavlm-base-plus-sv`.
The evaluator processes each full utterance with the model's feature extractor
and compares L2-normalized X-vectors from the speaker verification head.
Cosine similarity ranges from −1 to 1. Higher values indicate more similar
embeddings. The score is not a probability of speaker identity.

Evaluation runs all seven metrics by default. Use `--metrics` to select a subset.
A single invocation writes every requested metric into the same
`summary.json` and `samples.jsonl` under `--output-dir`, for example
`outputs/l_s_metrics`. The example command above evaluates all seven metrics.
Pass `--offline` when all selected models are cached.

To evaluate speaker similarity alone with the cached WavLM-SV model, run

```bash
python SLM-SS/evaluate.py \
  --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl \
  --metrics spksim --offline --output-dir outputs/l_s_spksim
```

`summary.json` reports the mean and standard deviation under `metrics.spksim`.
For each mixture, `samples.jsonl` stores the selected scores in reference order
and the full cosine matrix in `spksim_details.score_matrix` (reference rows,
prediction columns). `spksim_details.assignment` maps each reference to a
zero-based prediction index.

LPS, SBS and SpkSim need GT audio but no reference transcripts or PESQ. Each independently
maximizes its own score over distinct output streams, retaining the research
PIT matching and excluding counted extra streams. Their audio is resampled to
16 kHz with soxr, without cropping pairs to a common length. Input files must
be mono. Reports include per-stream scores, mean/std, assignment matrices and
dropped-stream counts; LPS also records the recognized phoneme sequences.

These metrics use the dependencies declared in `environment.yml`. LPS disables
unused text-to-phoneme conversion, so phonemizer/eSpeak is unnecessary. SBS
contains the attributed precision implementation and uses Transformers directly;
installing the full `discrete-speech-metrics` package is unnecessary.

By default, quality evaluation uses the PESQ-matched streams for all three
quality scores, including MOS-only invocations. Extra streams are counted and
excluded from those scores. Thus this legacy selection policy needs GT audio
and PESQ even when requesting only MOS. For reference-free MOS over every
predicted stream, explicitly use `--mos-selection all`; this is a different
selection policy and is recorded in the report.

WER, PESQ, LPS, SBS and SpkSim optimize assignments independently. Failed/truncated predictions
are not silently scored: reports retain errors, requested mixtures, valid
mixtures, scored streams and dropped extra streams. Incomplete evaluation
returns a nonzero exit status while retaining successful metric results.

Evaluation manifest:

```json
{"id":"example","audio":"mix.wav","references":[{"audio":"s0.wav","text":"FIRST TRANSCRIPT"},{"audio":"s1.wav","text":"SECOND TRANSCRIPT"}]}
```

Evaluation assets go in `SLM-SS/metrics/assets/`:

```text
utmos.ckpt          # tensor-only export of the baseline checkpoint
wav2vec_small.pt    # SSL initialization asset used by UTMOS
sig_bak_ovr.onnx    # DNSMOS model
```

OWSM uses ESPnet's downloader/cache and may download its model on first use.
Pass `--offline` when the requested evaluation models are already cached to avoid network
metadata checks.
`--assets-dir` and `--wer-model` make these locations/model selection explicit.
`--lps-model`, `--sbs-model` and `--spksim-model` select Hugging Face IDs or local model directories.
The legacy Fairseq asset must come from a trusted source.

## Preserved model behavior and limits

- Input is decoded to 16 kHz mono with librosa, padded to at least 8000 samples,
and normalized by `x / (max(abs(x)) + 1e-5) * 0.5`.
- Audio codes are 0–4095; SOS/SC/EOS are 4096/4097/4098.
- Default generation is FP32, beam 10, temperature 1.0, with legacy repeat
suppression. `--beam-size 1 --temperature 0` selects greedy decoding.
- The default generation budget preserves the old half-context limit: 3250
tokens for these models. `--max-tokens` explicitly overrides it up to 6499.
Truncated outputs are marked and cause a nonzero exit status.
- Postprocessing keeps the original 2/3-speaker acceptance rule, ignores empty
separator slices, rejects invalid codes, and produces 24 kHz PCM16 WAV files.
- Output waveforms keep codec-generated lengths. No new trimming, gain
restoration, padding to mixture length, or source alignment is applied.
- Speaker numbers denote generation order, not persistent speaker identities.
- This is offline inference. Streaming, long-audio stitching, multi-file tensor
batching and real-time guarantees are outside this release.



## Checkpoint conversion

`SLM-SS/tools/export_checkpoint.py` converts trusted research checkpoints to
the tensor-only format used by this project. Normal inference loads the
exported YAML and CKPT files directly.

## License and attribution

See `THIRD_PARTY_NOTICES.md` for source attribution and `licenses/` for copied
licenses. The MIT code license does not replace the terms of datasets,
third-party model assets or evaluation tools.
