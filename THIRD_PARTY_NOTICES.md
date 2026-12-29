# Third-party sources

The repository preserves source headers and these license notices:


| Component                                                       | Source                                                                                                       | Notice                           |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| Fairseq 0.10.0 wheel for UTMOS | [facebookresearch/fairseq v0.10.0](https://github.com/facebookresearch/fairseq/blob/v0.10.0/LICENSE) | `licenses/Fairseq-LICENSE` |
| WavLM implementation                                            | [https://github.com/microsoft/unilm/tree/master/wavlm](https://github.com/microsoft/unilm/tree/master/wavlm) | `licenses/WavLM-LICENSE`         |
| AR decoder/search adapted through the research Whisper fork     | [https://github.com/openai/whisper](https://github.com/openai/whisper)                                       | `licenses/Whisper-LICENSE`       |
| WavTokenizer                                                    | [https://github.com/jishengpeng/WavTokenizer](https://github.com/jishengpeng/WavTokenizer)                   | `WavTokenizer/LICENSE`           |
| UTMOS implementation adapted from the research vendored package | [sarulab-speech/UTMOS22](https://github.com/sarulab-speech/UTMOS22); copyright sarulab-speech and mrfakename                                                             | `licenses/UTMOS-LICENSE`         |
| DNSMOS calibration/inference                                    | [https://github.com/microsoft/DNS-Challenge](https://github.com/microsoft/DNS-Challenge)                     | `licenses/DNS-Challenge-LICENSE` |
| SpeechBERTScore precision implementation | [Takaaki-Saeki/DiscreteSpeechMetrics](https://github.com/Takaaki-Saeki/DiscreteSpeechMetrics); copyright 2024 Takaaki Saeki | `licenses/DiscreteSpeechMetrics-LICENSE` |


Internal EnCodec-derived modules in `WavTokenizer/encoder/` retain their Meta
copyright and MIT license; see `licenses/EnCodec-LICENSE`
(source: https://github.com/facebookresearch/encodec).

The runtime uses pure PyTorch loading, explicit configuration and paths,
single-codebook postprocessing, arbitrary-audio inference and manifest-based
evaluation. Research training code and unrelated metrics are not included.
Internal codec modules retain their upstream names for weight compatibility.

LibriSpeech example audio attribution is in `examples/2mix/README.md`.
The code license does not grant additional rights to third-party model weights,
PESQ, ASR services, evaluation dependencies or datasets. Model assets are
distributed separately from Git source.

The [SLM-SS model repository](https://huggingface.co/AudioCC-Lab/SLM-SS)
hosts the `l_s` and `l_l` checkpoints and their YAML configurations. Its
[`webgpu/` directory](https://huggingface.co/AudioCC-Lab/SLM-SS/tree/main/webgpu)
also contains browser-ready tensors for `l_s` and the decoder from
[WavTokenizer 75 tokens/s](https://huggingface.co/novateur/WavTokenizer-large-speech-75token)
under its [MIT notice](demo/assets/licenses/WavTokenizer.txt). These files use
a mix of FP16 and FP32 storage. Python inference uses the full-precision
WavTokenizer checkpoint from the upstream model repository.

The demo bundles React, React DOM and Scheduler. The [demo license directory](demo/assets/licenses/)
contains their MIT notices and attribution for the two LibriSpeech mixtures.
Obtain standalone WavTokenizer, UTMOS, wav2vec and DNSMOS weights from the
upstream projects listed in the README. Their original terms apply.

For English WER the evaluator supports [OpenAI Whisper](https://github.com/openai/whisper)
base and [ESPnet OWSM](https://huggingface.co/espnet/owsm_v3.1_ebf).
Each recognizer downloads its own weights separately.

LPS uses `facebook/wav2vec2-lv-60-espeak-cv-ft` through Transformers; SBS uses
`utter-project/mHuBERT-147` (hidden state 8, precision). SpkSim uses the
[WavLM-SV speaker verification model](https://huggingface.co/microsoft/wavlm-base-plus-sv)
through Transformers' `WavLMForXVector`. Download these weights
from their upstream model repositories linked in the README. They are not
redistributed here or in the SLM-SS Hub repository. Consult each upstream model
card for its applicable terms. The SBS adaptation retains the original cosine
precision calculation while caching utterance features and integrating PIT
matching and manifest-based reports.
