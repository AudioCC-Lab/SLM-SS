# SLM-SS · Token-Based Speech Separation With Speech Language Models

[![IEEE T-ASLP](https://img.shields.io/badge/IEEE_T--ASLP-Vol._35_(2027)-00629B)](https://doi.org/10.1109/TASLPRO.2026.3751943)
[![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-00629B)](https://doi.org/10.1109/ICASSP55912.2026.11463173)
[![arXiv](https://img.shields.io/badge/arXiv-2610.27785-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.27785)
[![Hugging Face model weights](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/AudioCC-Lab/SLM-SS)

SLM-SS separates two or three overlapping voices into individual 24 kHz WAV files.
A speech language model generates one sequence of audio tokens, using `<SC>` to
separate speakers. WavTokenizer reconstructs each voice from its tokens.

This repository provides two checkpoints for the **fully autoregressive,
single-codebook model** (Section III-G of the journal article), interactive
demos and scripts for batch inference and evaluation.

[**Try in your browser**](https://audiocc-lab.github.io/SLM-SS/) · [**Run the local demo**](demo/README.md) · [Papers](#papers) · [Install](#installation-from-a-clean-machine) · [Download models](#model-assets) · [Run the example](#two-speaker-example) · [Evaluate](#evaluation) · [BibTeX](#citation)

## Papers

**T-ASLP 2027** · [SLM-SS: Token-Based Speech Separation With Speech Language Models](https://doi.org/10.1109/TASLPRO.2026.3751943)

Chenda Li<sup>&#42;</sup>, Tianhua Li<sup>&#42;</sup>, Yiming Chen, Wei Wang, Jiahe Wang, Xin Zhou, and Yanmin Qian<br>
<sup>&#42;</sup> These authors contributed equally.

*IEEE Transactions on Audio, Speech and Language Processing*, vol. 35, pp. 298–312, 2027
(online November 10, 2026). DOI [10.1109/TASLPRO.2026.3751943](https://doi.org/10.1109/TASLPRO.2026.3751943).

**ICASSP 2026** · [SLM-SS: Speech Language Model for Generative Speech Separation](https://doi.org/10.1109/ICASSP55912.2026.11463173)

Tianhua Li, Chenda Li, Wei Wang, Xin Zhou, Xihui Chen, Jianqing Gao, and Yanmin Qian

*IEEE International Conference on Acoustics, Speech and Signal Processing*, pp. 15432–15436, 2026.
DOI [10.1109/ICASSP55912.2026.11463173](https://doi.org/10.1109/ICASSP55912.2026.11463173).

## Try SLM-SS

### Browser demo

[Open SLM-SS](https://audiocc-lab.github.io/SLM-SS/) in desktop
Chrome or Edge with WebGPU enabled. Listen to the mixed recording, then click
**Separate speakers** to hear each voice. The first run downloads about 862 MB
of weights from Hugging Face. The browser caches them when space permits and
processes your audio locally.

### Python demo

[Install PyTorch and torchaudio for NVIDIA CUDA or Apple MPS](demo/README.md#run-locally),
then run these commands from the repository root.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) when the server starts.
The launcher downloads missing checkpoints and runs the model in FP32.
See [offline setup](demo/README.md#checkpoints-and-offline-use) to prepare the weights in advance.

Both demos use `l_s` with beam size 10. Select **中文** to switch languages
or **BibTeX** to copy or download the citations.

## Which checkpoint should I use?

Choose `l_s` for speed or `l_l` for a lower word error rate (WER).
On Libri2Mix, `l_l` reduced WER by 0.46 percentage points and took about twice
as long as `l_s`. Table VI of the journal article reports the following scores
and real-time factors (RTF).

| Checkpoint | Paper row | WER ↓ | PESQ ↑ | UTMOS ↑ | DNSMOS ↑ | RTF ↓ |
|---|---|---:|---:|---:|---:|---:|
| `l_s` | l-s | 9.43% | 2.07 | 3.97 | 3.61 | 0.64 |
| `l_l` | l-l | 8.97% | 2.06 | 3.95 | 3.65 | 1.35 |

We trained both separators on LibriMix mixtures made from **460 hours of clean
speech**. All source recordings came from two [LibriSpeech](https://www.openslr.org/12/)
subsets, `train-clean-100` and `train-clean-360`.

In a listening test with 30 participants, the WavTokenizer model earned the
highest mean quality score among five separation systems (**81.41**, Table I).

## How it works

1. **Encode the mixture.** WavLM Large extracts continuous features from 16 kHz mono audio.
2. **Generate tokens.** The autoregressive decoder generates one speaker's tokens
   at a time, inserting `<SC>` between speakers.
3. **Reconstruct each voice.** WavTokenizer decodes each speaker's tokens
   (75 tokens per second, one codebook) into a 24 kHz waveform.

<details>
<summary>Multi-codebook model in Figure 2</summary>

[![Multi-codebook EnCodec pipeline from Figure 2](docs/figures/pipeline.png)](docs/figures/pipeline.pdf)

Figure 2 shows the EnCodec model. A non-autoregressive (NAR) decoder predicts
the residual codebooks. Its per-talker variant achieved 6.92% WER in Table I.
The `l_s` and `l_l` checkpoints use a single WavTokenizer codebook, so the
autoregressive decoder generates all the tokens needed for reconstruction.

</details>

## Installation from a clean machine

The command-line tools use Conda on **Linux x86_64 with glibc 2.28+**.
For GPU inference, use an NVIDIA driver compatible with CUDA 12.8.
For CPU inference, pass `--device cpu`. On macOS, see the
[local Python demo](demo/README.md).

From the repository root, create the `slmss` environment. Conda uses the bundled
ESPnet and Fairseq wheels in `deployment/wheels/`.

```bash
conda env create -f environment.yml
conda activate slmss
```

Conda installs Python 3.10, PyTorch and torchaudio 2.8.0+cu128, FFmpeg, and
the build tools for PESQ. Installation requires access to the Conda channels
and Python package indexes. See [deployment notes](deployment/README.md) for
wheel sources, build instructions and [checksums](deployment/wheels.json).

## Model assets

For command-line inference, download one separator checkpoint from
[Hugging Face](https://huggingface.co/AudioCC-Lab/SLM-SS) and
[prepare WavTokenizer](#waveform-reconstruction). The example uses `l_s`.
For `l_l`, replace `l_s.ckpt` with `l_l.ckpt` in the download command.

```bash
hf download AudioCC-Lab/SLM-SS \
  SLM-SS/checkpoints/l_s.ckpt \
  --local-dir .
```

| Model | Encoder | AR layers | AR hidden size | Parameters |
|---|---|---:|---:|---:|
| [`l_s`](https://huggingface.co/AudioCC-Lab/SLM-SS/blob/main/SLM-SS/checkpoints/l_s.ckpt) | WavLM Large | 10 | 512 | 363,435,737 |
| [`l_l`](https://huggingface.co/AudioCC-Lab/SLM-SS/blob/main/SLM-SS/checkpoints/l_l.ckpt) | WavLM Large | 12 | 1024 | 528,893,657 |

Each checkpoint includes the fine-tuned WavLM encoder. The parameter counts
cover the encoder and decoder. Both models share the same external codec.
The CLI selects the matching [YAML configuration](SLM-SS/configs/) from `--model`.

### Waveform reconstruction

Both separators predict tokens from the
[WavTokenizer large-speech-75token v2](https://huggingface.co/novateur/WavTokenizer-large-speech-75token)
codebook. Download that checkpoint and convert it once. The conversion tool
checks the source file's SHA-256 and writes the tensors to a new file.

```bash
hf download novateur/WavTokenizer-large-speech-75token \
  wavtokenizer_large_speech_320_v2.ckpt \
  --local-dir ../slmss-upstream/wavtokenizer

python SLM-SS/tools/prepare_external_checkpoint.py \
  --kind wavtokenizer \
  --source ../slmss-upstream/wavtokenizer/wavtokenizer_large_speech_320_v2.ckpt \
  --output WavTokenizer/checkpoints/wavtokenizer_75.ckpt
```

The [codec configuration](WavTokenizer/configs/wavtokenizer_75.yaml) is included.
The browser demo loads [preconverted WebGPU weights](https://huggingface.co/AudioCC-Lab/SLM-SS/tree/main/webgpu)
for `l_s` and the [WavTokenizer](https://github.com/jishengpeng/WavTokenizer) decoder.

## Two-speaker example

Run the separator on the [Libri2Mix example](examples/2mix/README.md), then
evaluate the separated voices against the reference recordings and transcripts.
The CLI defaults to `l_s`, beam size **20**, temperature **1.0** and one
mixture per batch.

```bash
python SLM-SS/inference.py --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/l_s

python SLM-SS/evaluate.py --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl --metrics wer pesq \
  --output-dir outputs/l_s_metrics
```

Listen to `outputs/l_s/audio/2mix_0.wav` and `outputs/l_s/audio/2mix_1.wav`.
Read the scores in `outputs/l_s_metrics/summary.json`. The first WER run
downloads Whisper base if needed. For PESQ alone, use `--metrics pesq`.

The [manifest](examples/2mix/manifest.jsonl) pairs the mixture with two
transcripts and two references trimmed to each speaker's active speech.
To try the larger checkpoint, download `l_l.ckpt`, pass `--model l_l` and choose
a new output directory.

## Your own audio

```bash
python SLM-SS/inference.py --model l_s --input /path/to/mix.wav \
  --output-dir outputs/custom

python SLM-SS/inference.py --model l_l --input /path/to/audio_directory \
  --output-dir outputs/batch --device cuda:0
```

Directory mode searches recursively for WAV, FLAC, OGG, MP3 and M4A files.
It processes one file at a time and appends a hash of each relative path to
the file ID. FFmpeg handles formats such as AAC in M4A.

To choose your own IDs, pass `--manifest` with one JSON object per line.
Use unique IDs containing ASCII letters, digits, `_`, `-` or `.`.
The names `.` and `..` are reserved.

```json
{"id":"example","audio":"relative/path/to/mix.wav"}
```

Paths inside a manifest are relative to that file. Command-line paths are
relative to your working directory. The scripts resolve default model and
configuration paths from their own locations.

Each run writes `run_config.yaml`, `tokens.jsonl`, `results.jsonl` and
`audio/{id}_{speaker_index}.wav`. Use a fresh output directory for each run.
`--overwrite` replaces the reports and WAV files with matching names.

Pass `results.jsonl` to `--results` for evaluation. The file records absolute
audio paths and generation status. If you move the WAV files, use
`--prediction-dir /new/path/audio`. This mode scores all files matching
`{id}_{speaker_index}.wav` in that directory, including files from earlier runs.

## Independent codec decoding

Use `--tokens-only` to generate tokens now and reconstruct the waveforms later.

```bash
python SLM-SS/inference.py --model l_s \
  --manifest examples/2mix/manifest.jsonl \
  --output-dir outputs/tokens --tokens-only

python WavTokenizer/token2wav_allspk.py \
  --jsonl outputs/tokens/tokens.jsonl \
  --save_dir outputs/decoded
```

Both paths validate the speaker count and token range. The standalone decoder
accepts JSONL records with `id` and `inf`. Check `results.jsonl` for each
prediction's status and `tokens.jsonl` for the generated sequences.

## Evaluation

`evaluate.py` runs all seven metrics by default. [Prepare the evaluation models](#optional-evaluation-models)
and run the command below, or choose a subset with `--metrics`.

```bash
python SLM-SS/evaluate.py --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl --output-dir outputs/l_s_all_metrics
```

To compute speaker similarity with a cached model, use `--metrics spksim --offline`.

```bash
python SLM-SS/evaluate.py \
  --manifest examples/2mix/manifest.jsonl \
  --results outputs/l_s/results.jsonl \
  --metrics spksim --offline --output-dir outputs/l_s_spksim
```

For your own data, provide one JSON object per mixture. WER uses the
reference transcripts. PESQ, LPS, SBS and SpkSim use the reference audio.

```json
{"id":"example","audio":"mix.wav","references":[{"audio":"s0.wav","text":"FIRST TRANSCRIPT"},{"audio":"s1.wav","text":"SECOND TRANSCRIPT"}]}
```

### How the evaluator matches speakers

WER, PESQ, LPS, SBS and SpkSim each find their own one-to-one assignment
between references and predictions. WER minimizes the total number of word
edits. The other four metrics maximize their respective scores. The evaluator
counts extra predictions and excludes them from the matched scores.

By default, UTMOS and DNSMOS score the streams selected by PESQ. This requires
reference audio even for MOS alone. To score every predicted stream without
references, pass `--metrics utmos dnsmos --mos-selection all`.

### Word error rate

The default recognizer (`--wer-model whisper-base`) is OpenAI's multilingual
Whisper `base`. It transcribes English in FP32 with beam size 5 and temperature 0.
To use OWSM, pass `--wer-model espnet/owsm_v3.1_ebf`. Both recognizers use
Whisper's basic text normalization.

For **corpus WER (%)**, multiply `metrics.wer.pooled` in `summary.json` by 100.
The pooled rate divides total word edits by total reference words.
The `metrics.wer.mean` field gives each stream equal weight. If a reference
is empty after normalization or transcription fails, the evaluator excludes
the whole mixture from WER.

### Audio metrics

| Metric | Calculation |
|---|---|
| PESQ | Wideband PESQ at 16 kHz. Trim each pair to the shorter duration and require at least 0.25 s of audio. |
| UTMOS | Use the baseline model with domain 0 and judge 288. Rescale its output `x` to `2*x + 3`. |
| DNSMOS | Average the calibrated SIG, BAK and OVRL scores. |
| LPS | Compute `1 - edit_distance / reference_phoneme_count` on recognized phonemes. Scores can be negative. An empty reference sequence raises an error. |
| SBS | Compute SpeechBERTScore precision from mHuBERT `hidden_states[8]`. For each generated frame, find the highest cosine similarity to any reference frame, then average over generated frames. |
| SpkSim | Compute cosine similarity (−1 to 1) between L2-normalized utterance X-vectors from the WavLM speaker verification model. |

LPS, SBS and SpkSim use full-length mono recordings resampled to 16 kHz with soxr.

### Evaluation reports

- `summary.json` gives the mean, standard deviation and number of valid
  mixtures and scored streams for each metric.
- `samples.jsonl` records per-stream scores, assignments, excluded streams
  and errors. `quality_assignment` records PESQ matching. `mos_assignment`
  lists the streams scored with `--mos-selection all`.
- For SpkSim, `spksim_details.score_matrix` has one row per reference and
  one column per prediction. `spksim_details.assignment` lists zero-based
  prediction indices in reference order. LPS also reports phoneme sequences.

With `--results`, evaluation skips failed and truncated predictions.
`--prediction-dir` reads WAV files directly and skips the status check.
If evaluation is incomplete, the script saves valid scores and exits with a
nonzero status.

### Optional evaluation models

UTMOS uses `utmos.ckpt` and `wav2vec_small.pt`. DNSMOS uses `sig_bak_ovr.onnx`.
The commands below save these files in `SLM-SS/metrics/assets/`. To load them
from another directory, pass `--assets-dir` to `evaluate.py`.

```bash
hf download sarulab-speech/UTMOS-demo \
  "epoch=3-step=7459.ckpt" wav2vec_small.pt \
  --repo-type space --local-dir ../slmss-upstream/utmos

python SLM-SS/tools/prepare_external_checkpoint.py \
  --kind utmos \
  --source "../slmss-upstream/utmos/epoch=3-step=7459.ckpt" \
  --output SLM-SS/metrics/assets/utmos.ckpt

# Verify the Fairseq checkpoint before copying it.
echo "c66c39eaed1b79a61ea8573f71e08f6641ff156b6a8f458cfaab53877dfa4a26  ../slmss-upstream/utmos/wav2vec_small.pt" | sha256sum -c - && \
  cp -n ../slmss-upstream/utmos/wav2vec_small.pt SLM-SS/metrics/assets/wav2vec_small.pt

mkdir -p SLM-SS/metrics/assets
curl --fail --location \
  https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx \
  --output SLM-SS/metrics/assets/sig_bak_ovr.onnx
```

WER, LPS, SBS and SpkSim can download their models on first use. To prepare
the Hugging Face cache for LPS, SBS and SpkSim in advance, use these commands.

```bash
hf download facebook/wav2vec2-lv-60-espeak-cv-ft --include "*.json" "pytorch_model.bin"
hf download utter-project/mHuBERT-147 --include "*.json" "model.safetensors"
hf download microsoft/wavlm-base-plus-sv config.json preprocessor_config.json pytorch_model.bin
```

Use `--offline` once the selected models are cached. Whisper checks the cached
`base.pt` against the checksum in the installed package.

`--lps-model`, `--sbs-model` and `--spksim-model` accept Hugging Face model IDs
or local directories. Include each model's configuration and weights, plus
the processor and tokenizer for LPS and the feature extractor settings for SpkSim.

### Third-party model downloads

| Component | Project | Model or file | Location |
|---|---|---|---|
| UTMOS | [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22) | [UTMOS demo](https://huggingface.co/spaces/sarulab-speech/UTMOS-demo/tree/main): `epoch=3-step=7459.ckpt` | Convert to `SLM-SS/metrics/assets/utmos.ckpt` |
| UTMOS SSL backbone | [facebookresearch/fairseq](https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec) | `wav2vec_small.pt` from the UTMOS demo | `SLM-SS/metrics/assets/wav2vec_small.pt` |
| DNSMOS | [microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | `DNSMOS/DNSMOS/sig_bak_ovr.onnx` | `SLM-SS/metrics/assets/sig_bak_ovr.onnx` |
| WER / Whisper base (default) | [openai/whisper](https://github.com/openai/whisper) | Multilingual `base` | `$XDG_CACHE_HOME/whisper/base.pt` (default `~/.cache/whisper/base.pt`) |
| WER / OWSM (optional) | [espnet/espnet](https://github.com/espnet/espnet) | `espnet/owsm_v3.1_ebf` | Managed by ESPnet's download cache |
| LPS | [huggingface/transformers](https://github.com/huggingface/transformers) | [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Hugging Face cache or `--lps-model` directory |
| SBS | [Takaaki-Saeki/DiscreteSpeechMetrics](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics) | [utter-project/mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147) | Hugging Face cache or `--sbs-model` directory |
| SpkSim | [Microsoft WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) | [microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv) | Hugging Face cache or `--spksim-model` directory |

## Inference settings and limits

- **Input.** The CLI processes one complete recording at a time. It loads
  16 kHz mono audio with librosa, pads short clips to 8,000 samples and
  normalizes each waveform with `x / (max(abs(x)) + 1e-5) * 0.5`.
- **Decoding.** The default beam size is 20 and the temperature is 1.0.
  Use `--beam-size 1 --temperature 0` for greedy decoding. The decoder
  suppresses EOS at the first step and limits identical tokens to five in a row.
- **Precision.** With `--precision auto`, WavLM and the autoregressive decoder
  use FP16 autocast on CUDA and FP32 elsewhere. WavTokenizer runs in FP32.
  See `resolved_precision` in `run_config.yaml` for the separator's precision.
- **Length.** The default limit is 3,250 tokens. Set `--max-tokens` to raise it
  to at most 6,499. The CLI flags truncated predictions and exits with a nonzero status.
- **Tokens.** The vocabulary contains audio codes 0–4095, SOS (4096), SC (4097)
  and EOS (4098). The `inf` array stores the audio codes and SC markers.
- **Output.** The decoder discards empty segments, checks for two or three valid
  streams and writes 24 kHz PCM16 WAV files at the lengths produced by the codec.
  Speaker indices start at zero and follow generation order within each recording.

## Project layout

```text
SLM-SS/                         # Repository root
├── README.md
├── CITATION.cff                # GitHub citation metadata
├── tests/                      # Regression tests with small fixtures
├── demo/                       # Python server, React UI and WebGPU source
├── docs/figures/               # Paper pipeline figure (PNG and original PDF)
├── environment.yml             # Conda environment for the CLI
├── deployment/                 # Bundled dependencies and source provenance
├── SLM-SS/                     # AR separator, inference and evaluation
│   ├── configs/                # Separator configurations
│   ├── checkpoints/            # Separator weights (download separately)
│   └── metrics/assets/         # UTMOS and DNSMOS files (download separately)
├── WavTokenizer/               # Shared codec and token2wav_allspk.py interface
│   ├── configs/
│   └── checkpoints/
└── examples/2mix/              # Mixture, reference waveforms and transcripts
```

## Checkpoint conversion

Use [export_checkpoint.py](SLM-SS/tools/export_checkpoint.py) to convert
trusted research checkpoints to the tensor-only format. The published
checkpoints are ready for inference.

## Tests

Run the I/O and evaluation tests from the repository root in the `slmss`
environment. The tests use small fixtures.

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

The code is licensed under the [MIT License](LICENSE). Datasets, pretrained
weights and third-party tools have their own terms. See
[third-party notices](THIRD_PARTY_NOTICES.md) and [licenses](licenses/).
