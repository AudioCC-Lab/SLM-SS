# WavTokenizer codec

The codec reconstructs 24 kHz audio from a single 4096-entry codebook. Its
backbone, head and codebook lookup preserve the research implementation.

`codec.py` exposes `WavTokenizerCodec.decode_codes(codes)` and the shared
`save_sequence(tokens, sample_id, output_dir, codec)` postprocessor.
`token2wav_allspk.py` is the independent JSONL-to-WAV interface:

```bash
python WavTokenizer/token2wav_allspk.py \
  --jsonl outputs/l_s/tokens.jsonl --save_dir outputs/decoded
```

It accepts the original `{"id": "...", "inf": [...]}` schema. Speaker splitting,
2/3-speaker validation, invalid-token handling, bandwidth ID 0 and PCM16 WAV
output are shared with SLM-SS. The script selects CUDA when available and
CPU otherwise. Use `--device` to override this choice.

Each nonempty line needs a unique ID. The decoder writes `results.jsonl`
with one entry per accepted ID and reports malformed lines and duplicate
IDs on stderr. It continues after individual record errors and exits with
a nonzero status if any record failed or was truncated. The summary counts
only complete outputs as `saved`. Truncated audio can be saved for inspection. Use the report with `evaluate.py --results`
to exclude it from scoring.

The internal feature extractor retains its upstream `EncodecFeatures` name
and implementation to preserve checkpoint compatibility. This does not expose
an EnCodec inference branch or multi-codebook token protocol.

Original project: https://github.com/jishengpeng/WavTokenizer
See `LICENSE` and the outer `THIRD_PARTY_NOTICES.md`.

Download `wavtokenizer_large_speech_320_v2.ckpt` from the upstream
`novateur/WavTokenizer-large-speech-75token` release and convert it locally using
`SLM-SS/tools/prepare_external_checkpoint.py`. See the outer README's
**Third-party model downloads** section for the complete commands. Codec weights
are obtained from upstream and are not hosted in the SLM-SS model repository.
