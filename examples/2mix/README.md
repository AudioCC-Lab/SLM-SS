# Two-speaker example

This example uses mixture `237-126133-0019_5639-40744-0024` from the Libri2Mix
`test` split prepared for the study (`libri_mix_single_offset`). It was the first
entry in the original `dataset/groundtruth_mix.scp` and was selected before
inference. Use it to check the pipeline. Dataset-level results appear in
[Table VI of the paper](https://doi.org/10.1109/TASLPRO.2026.3751943).

- `mixture.wav`: the original 16 kHz mono test mixture, copied unchanged (8.845 s).
- `gt/source_0.wav`, `gt/source_1.wav`: references indexed by the original
  `dataset/groundtruth.scp`, copied unchanged (6.845 s and 8.295 s). Their contents
  match the corresponding test-set `s1_vad` and `s2_vad` files.
- `transcripts.json`: reference text from the original
  `dataset/LibriSpeech_WERMETADATA.scp`, keyed by the two LibriSpeech source IDs.
- `manifest.jsonl`: explicit input/GT/text mapping for inference and evaluation.
- `metadata.json`: original sample ID, source indexes and audio properties.

The references use the speech-active portions of each speaker's recording
and can be shorter than the mixture. For each pair, the PESQ evaluator
crops both signals to the shorter duration without realigning the audio.

Run inference and evaluation from the outer repository directory using the
commands in the main README. The manifest ID remains `2mix`.

The speech originates from [LibriSpeech / OpenSLR 12](https://www.openslr.org/12),
prepared by Vassil Panayotov with assistance from Daniel Povey, derived from
LibriVox audiobooks. OpenSLR distributes LibriSpeech under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The research preparation creates a two-speaker mixture and associated processed
reference signals. These audio files are dataset material, separate from the
repository's code license.
