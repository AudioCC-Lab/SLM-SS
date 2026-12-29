# SLM-SS · Token-Based Speech Separation With Speech Language Models

[![IEEE T-ASLP](https://img.shields.io/badge/IEEE_T--ASLP-Vol._35_(2027)-00629B)](https://doi.org/10.1109/TASLPRO.2026.3751943)
[![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-00629B)](https://doi.org/10.1109/ICASSP55912.2026.11463173)
[![arXiv](https://img.shields.io/badge/arXiv-2610.27785-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.27785)
[![Hugging Face model weights](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/AudioCC-Lab/SLM-SS)

Separate a recording of two or three overlapping speakers into individual
24 kHz WAV files. This repository releases the **fully autoregressive
WavTokenizer variant** of SLM-SS (Section III-G of the journal article), with two checkpoints
and a seven-metric evaluator.

[**Try in your browser**](https://audiocc-lab.github.io/SLM-SS/) · [**Run the local demo**](demo/README.md) · [Papers](#papers) · [Install](#installation-from-a-clean-machine) · [Download models](#model-assets) · [Run the example](#two-speaker-example) · [BibTeX](#citation)

## Papers

**T-ASLP 2027** · [SLM-SS: Token-Based Speech Separation With Speech Language Models](https://doi.org/10.1109/TASLPRO.2026.3751943)

Chenda Li, Tianhua Li, Yiming Chen, Wei Wang, Jiahe Wang, Xin Zhou, and Yanmin Qian

*IEEE Transactions on Audio, Speech and Language Processing*, vol. 35, pp. 298–312, 2027.
First published online November 10, 2026. DOI [10.1109/TASLPRO.2026.3751943](https://doi.org/10.1109/TASLPRO.2026.3751943).

Chenda Li and Tianhua Li contributed equally. Yanmin Qian is the corresponding author.

**ICASSP 2026** · [SLM-SS: Speech Language Model for Generative Speech Separation](https://doi.org/10.1109/ICASSP55912.2026.11463173)

Tianhua Li, Chenda Li, Wei Wang, Xin Zhou, Xihui Chen, Jianqing Gao, and Yanmin Qian

*IEEE International Conference on Acoustics, Speech and Signal Processing*, pp. 15432–15436, 2026.
DOI [10.1109/ICASSP55912.2026.11463173](https://doi.org/10.1109/ICASSP55912.2026.11463173).

## Try SLM-SS

[Open the WebGPU demo](https://audiocc-lab.github.io/SLM-SS/) in desktop Chrome or Edge. Click **Separate speakers** to separate the built-in mixture. Your recording stays in the browser. The first run downloads about 862 MB of weights from Hugging Face. Most weights are stored in FP16. The browser reuses cached files when available.

Both demos open in English. Select **中文** to switch languages, or **BibTeX** to copy either citation or download both entries.

For the **local Python demo**, install PyTorch and torchaudio for NVIDIA CUDA or Apple MPS, then run the following from the repository root.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The server downloads missing checkpoints on first use and runs the original FP32 model. See [device-specific installation and offline use](demo/README.md). Both demos use `l_s` with beam size 10. The command-line settings below follow the paper.

## Which checkpoint should I use?

Start with `l_s` for faster separation. In the paper's Libri2Mix evaluation,
`l_l` reduced word error rate (WER) by 0.46 percentage points at roughly
twice the inference time. The following results come from Table VI.

| Checkpoint | Paper row | WER ↓ | PESQ ↑ | UTMOS ↑ | DNSMOS ↑ | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|
| `l_s` | l-s | 9.43% | 2.07 | 3.97 | 3.61 | 0.64 |
| `l_l` | l-l | 8.97% | 2.06 | 3.95 | 3.65 | 1.35 |

The command-line separator defaults to beam search with **beam size 20**, temperature
**1.0** and one mixture per batch. English WER uses **Whisper base**.
The real-time factors (RTF) above were measured on an RTX 4090 using FP16.
On CUDA, the command-line tool enables FP16 mixed precision for the separator.
On CPU, it uses FP32. Runtime varies with the hardware and input length.

In the listening test (Table I), the WavTokenizer system received the highest
mean rating among the five separation systems (81.41). TF-LocoFormer had the
lowest WER (5.88%). The two measures capture different aspects of the output.

## How it works

1. WavLM Large encodes a 16 kHz mono mixture into continuous features.
2. The autoregressive decoder predicts one sequence of audio tokens, with
   `<SC>` marking each speaker change.
3. WavTokenizer decodes each speaker's tokens (75 tokens/s) into a separate
   24 kHz waveform. A single codebook supplies all the tokens for each speaker.

<details>
<summary>How this release relates to Figure 2 in the paper</summary>

[![Multi-codebook EnCodec pipeline from Figure 2](docs/figures/pipeline.png)](docs/figures/pipeline.pdf)

Figure 2 shows the multi-codebook system. It uses a non-autoregressive (NAR)
model to predict additional codebooks. The 6.92% WER in Table I belongs to
the **per-talker NAR** variant. Both checkpoints here use WavTokenizer and
skip that step. The release includes the interactive demos, batch inference and evaluation.
It excludes training code, EnCodec separation models and four-speaker checkpoints.

</details>

## Project layout

```text
SLM-SS/                         # Repository root
├── README.md
├── CITATION.cff                # GitHub citation metadata
├── tests/                      # Regression tests without model downloads
├── demo/                       # Python server, React UI and WebGPU source
├── docs/figures/               # Paper pipeline figure (PNG and original PDF)
├── environment.yml             # Conda environment specification: slmss
├── deployment/                 # Bundled dependencies and source provenance
├── SLM-SS/                     # AR separator, inference and evaluation
│   ├── configs/                # Separator configurations
│   ├── checkpoints/            # Separator weights (download separately)
│   └── metrics/assets/         # metric assets
├── WavTokenizer/               # Shared codec and token2wav_allspk.py interface
│   ├── configs/
│   └── checkpoints/
└── examples/2mix/              # Mixture, reference waveforms and transcripts
```

## Installation from a clean machine

For the web interface on macOS or NVIDIA GPUs, see [the local demo](demo/README.md).

The full evaluation environment targets **Linux x86_64 (glibc 2.28+) with Conda and an NVIDIA driver compatible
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

The [SLM-SS Hugging Face repository](https://huggingface.co/AudioCC-Lab/SLM-SS)
hosts both separator checkpoints, their matching YAML configurations and the separate WebGPU files. The Python tools use the checkpoints and YAML files only.
The YAML files are already in Git. To run the example, download `l_s` and
[prepare the codec](#waveform-reconstruction). To use `l_l`, replace `l_s.ckpt`
with `l_l.ckpt` in the command below.

```bash
hf download AudioCC-Lab/SLM-SS \
  SLM-SS/checkpoints/l_s.ckpt \
  --local-dir .
```

| Model | Encoder | AR layers | AR hidden size | Parameters |
|---|---|---:|---:|---:|
| [`l_s`](https://huggingface.co/AudioCC-Lab/SLM-SS/blob/main/SLM-SS/checkpoints/l_s.ckpt) | WavLM Large | 10 | 512 | 363,435,737 |
| [`l_l`](https://huggingface.co/AudioCC-Lab/SLM-SS/blob/main/SLM-SS/checkpoints/l_l.ckpt) | WavLM Large | 12 | 1024 | 528,893,657 |

The counts above include the fine-tuned WavLM encoder and exclude the codec.
Table VI lists 363M and 527M for the corresponding research configurations.
Both released checkpoints use the same codec. Each requires its matching YAML
file. Separation needs no additional WavLM or Whisper download.

### Third-party model downloads

For separation, you only need the WavTokenizer row below. The remaining
models are optional and depend on which metrics you select.

Download third-party models from their upstream projects and follow their
respective terms. These weights are not distributed in the SLM-SS Hub repository.

| Component | Official GitHub repository | Required upstream asset | Local runtime path |
|---|---|---|---|
| WavTokenizer | [jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | `novateur/WavTokenizer-large-speech-75token`: `wavtokenizer_large_speech_320_v2.ckpt` | Convert to `WavTokenizer/checkpoints/wavtokenizer_75.ckpt` |
| UTMOS | [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22) | Official [UTMOS demo files](https://huggingface.co/spaces/sarulab-speech/UTMOS-demo/tree/main): `epoch=3-step=7459.ckpt` | Convert to `SLM-SS/metrics/assets/utmos.ckpt` |
| UTMOS SSL backbone | [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec) | `wav2vec_small.pt` from the same official UTMOS demo | `SLM-SS/metrics/assets/wav2vec_small.pt` |
| DNSMOS | [microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | `DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `SLM-SS/metrics/assets/sig_bak_ovr.onnx` |
| WER / Whisper base (default) | [openai/whisper](https://github.com/openai/whisper) | Multilingual `base` | `$XDG_CACHE_HOME/whisper/base.pt` (default `~/.cache/whisper/base.pt`) |
| WER / OWSM (optional) | [espnet/espnet](https://github.com/espnet/espnet) | `espnet/owsm_v3.1_ebf` | Managed by ESPnet's download cache |
| LPS | [huggingface/transformers](https://github.com/huggingface/transformers) | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Hugging Face cache or `--lps-model` directory |
| SBS | [Takaaki-Saeki/DiscreteSpeechMetrics](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics) | [utter-project/mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147) | Hugging Face cache or `--sbs-model` directory |
| SpkSim | [Microsoft WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | Hugging Face cache or `--spksim-model` directory |

### Waveform reconstruction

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

### Optional evaluation models

For UTMOS and DNSMOS evaluation, also prepare the following files.

```bash
hf download sarulab-speech/UTMOS-demo \
  "epoch=3-step=7459.ckpt" wav2vec_small.pt \
  --repo-type space --local-dir ../slmss-upstream/utmos

python SLM-SS/tools/prepare_external_checkpoint.py \
  --kind utmos \
  --source "../slmss-upstream/utmos/epoch=3-step=7459.ckpt" \
  --output SLM-SS/metrics/assets/utmos.ckpt

# Check the legacy Fairseq file before copying it into the assets directory.
echo "c66c39eaed1b79a61ea8573f71e08f6641ff156b6a8f458cfaab53877dfa4a26  ../slmss-upstream/utmos/wav2vec_small.pt" | sha256sum -c - && \
  cp -n ../slmss-upstream/utmos/wav2vec_small.pt SLM-SS/metrics/assets/wav2vec_small.pt
curl --fail --location \
  https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx \
  --output SLM-SS/metrics/assets/sig_bak_ovr.onnx
```

The first WER run downloads the selected recognizer. Use `--offline` once
its weights are cached. For Whisper base, offline mode also checks the cached
file against the checksum in the installed Whisper package.

For LPS, SBS and SpkSim, download the upstream models into the Hugging Face cache.

```bash
hf download facebook/wav2vec2-lv-60-espeak-cv-ft --include "*.json" "pytorch_model.bin"
hf download utter-project/mHuBERT-147 --include "*.json" "model.safetensors"
hf download microsoft/wavlm-base-plus-sv config.json preprocessor_config.json pytorch_model.bin
```

Without `--offline`, evaluation can download the selected models on first use.
For local directories, use `--lps-model`, `--sbs-model` or `--spksim-model`.
Include the configuration and weights, the LPS processor/tokenizer files
and the SpkSim feature extractor configuration for the respective models.

## Two-speaker example

After installing the environment, downloading `l_s` and preparing
WavTokenizer, run the following commands from the repository root.
The defaults use the separation beam and WER recognizer in Section IV-A
and the temperature in Section IV-D.

```bash
python SLM-SS/inference.py --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/l_s

python SLM-SS/evaluate.py --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl --metrics wer pesq \
  --output-dir outputs/l_s_metrics
```

Listen to `outputs/l_s/audio/2mix_0.wav` and `2mix_1.wav`. The evaluation
writes `outputs/l_s_metrics/summary.json`. Its first WER run downloads
Whisper base if needed. To evaluate without downloading an ASR model,
use `--metrics pesq`. This single example checks the pipeline. The scores
in Table VI are dataset averages.

For the larger separator, download `l_l` and pass `--model l_l`. Use a new
output directory for each run.

The [example manifest](examples/2mix/manifest.jsonl) links the Libri2Mix
mixture `237-126133-0019_5639-40744-0024` to two transcripts and two
voice-activity-trimmed references. See the [sample notes](examples/2mix/README.md)
for source IDs, durations and preprocessing.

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

Directory inference searches recursively for WAV, FLAC, OGG, MP3 and M4A
files and processes them sequentially. Some formats, including AAC in M4A,
require FFmpeg (included in the Conda environment).
In directory mode, file IDs include a relative-path hash to avoid collisions. An explicit JSONL
manifest provides stable user-defined IDs. Use unique IDs containing only
ASCII letters, digits, `_`, `-` and `.`, excluding `.` and `..` by themselves.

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
are not required. Both modes validate the number of speakers and token range,
including `--tokens-only`. Inspect `results.jsonl` for the status of each
prediction. The raw token log retains failed or truncated generations for
diagnosis.

## Evaluation

- **WER** uses OpenAI's multilingual Whisper `base` checkpoint by default
  (`--wer-model whisper-base`). The paper specifies the recognizer. This
  implementation transcribes English in FP32 with ASR beam size 5 and
  temperature 0. The ASR beam is independent of the separation beam.
  To use the earlier ESPnet recognizer, pass `--wer-model espnet/owsm_v3.1_ebf`.
  Both use Whisper basic text normalization and minimize the total number
  of word edits over one-to-one assignments. Multiply `metrics.wer.pooled`
  in `summary.json` by 100 for corpus WER in percent. The `mean` field gives
  equal weight to each stream, regardless of its reference length. Empty
  normalized references and failed long-form decodes invalidate the mixture
  for WER. No partial word counts enter the corpus total.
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
`outputs/l_s_metrics`. After preparing all optional models, run

```bash
python SLM-SS/evaluate.py --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl --output-dir outputs/l_s_all_metrics
```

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
predicted stream, use `--mos-selection all`. In a combined run, PESQ still
requires reference audio and matches streams independently. The report
records `mos_assignment` for all-stream MOS and `quality_assignment` for
PESQ matching.

WER, PESQ, LPS, SBS and SpkSim optimize assignments independently. With
`--results`, the evaluator skips failed and truncated predictions. With
`--prediction-dir`, only the WAV files are available, so the evaluator
cannot check their generation status. Reports include error details, valid
mixture counts, scored streams and extra streams excluded by matching.
Incomplete evaluation returns a nonzero exit status and keeps valid results
for the other metrics.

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

Use `--assets-dir` to change the assets directory and `--wer-model` to
select the recognizer.
`--lps-model`, `--sbs-model` and `--spksim-model` select Hugging Face IDs or local model directories.
The legacy Fairseq asset must come from a trusted source.

## Inference settings and limits

- Input is decoded to 16 kHz mono with librosa, padded to at least 8000 samples,
and normalized by `x / (max(abs(x)) + 1e-5) * 0.5`.
- Audio codes range from 0 to 4095. The decoder uses SOS (4096), SC (4097)
and EOS (4098). The `inf` array stores audio codes and speaker separators,
omitting the outer SOS and EOS.
- Separation uses beam size 20 and temperature 1.0 by default.
  The decoder suppresses EOS on the first step and blocks a sixth consecutive
  occurrence of the same token, as in the research code. The paper does
  not specify a separate N-gram length. Use `--beam-size 1 --temperature 0`
  for greedy decoding.
- `--precision auto` applies FP16 autocast to WavLM and the autoregressive
  decoder on CUDA and uses FP32 on other devices. WavTokenizer runs in FP32.
  `run_config.yaml` records `resolved_precision`. To use the earlier release's
  separation settings, pass `--beam-size 10 --precision fp32`.
- The default generation budget preserves the old half-context limit: 3250
tokens for these models. `--max-tokens` explicitly overrides it up to 6499.
Truncated outputs are marked and cause a nonzero exit status.
- Postprocessing keeps the original 2/3-speaker acceptance rule, ignores empty
separator slices, rejects invalid codes, and produces 24 kHz PCM16 WAV files.
- Output waveforms keep codec-generated lengths. No new trimming, gain
restoration, padding to mixture length, or source alignment is applied.
- Speaker indices start at zero and follow generation order. They can change
across recordings.
- This is offline inference. Streaming, long-audio stitching, multi-file tensor
batching and real-time guarantees are outside this release.

## Checkpoint conversion

`SLM-SS/tools/export_checkpoint.py` converts trusted research checkpoints to
the tensor-only format used by this project. Normal inference loads the
exported YAML and CKPT files directly.

## Tests

Run the I/O and evaluation regression tests from the repository root in the
installed environment. These tests use small fixtures and require no weights.

```bash
python -m unittest discover -s tests -v
```

## Citation

[Download both BibTeX entries](https://audiocc-lab.github.io/SLM-SS/slm-ss.bib) or copy either entry below.

### T-ASLP 2027

```bibtex
@article{li2027slmss,
  author  = {Li, Chenda and Li, Tianhua and Chen, Yiming and Wang, Wei and
             Wang, Jiahe and Zhou, Xin and Qian, Yanmin},
  title   = {{SLM-SS}: Token-Based Speech Separation With Speech Language Models},
  journal = {IEEE Transactions on Audio, Speech and Language Processing},
  year    = {2027},
  volume  = {35},
  pages   = {298--312},
  doi     = {10.1109/TASLPRO.2026.3751943}
}
```

### ICASSP 2026

```bibtex
@inproceedings{li2026slmss,
  author    = {Li, Tianhua and Li, Chenda and Wang, Wei and Zhou, Xin and
               Chen, Xihui and Gao, Jianqing and Qian, Yanmin},
  title     = {{SLM-SS}: Speech Language Model for Generative Speech Separation},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026},
  pages     = {15432--15436},
  doi       = {10.1109/ICASSP55912.2026.11463173}
}
```

## License and attribution

See `THIRD_PARTY_NOTICES.md` for source attribution and `licenses/` for copied
licenses. The MIT code license does not replace the terms of datasets,
third-party model assets or evaluation tools.
