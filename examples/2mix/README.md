# Two-speaker example

Source mixture: `237-126133-0019_5639-40744-0024`, from the original
GraduationDesign Libri2Mix `test` split (`libri_mix_single_offset`).
This is the first entry in the original `dataset/groundtruth_mix.scp`, selected
before inference without ranking candidates by model scores. This single example
is for demonstrating the pipeline, not for reporting dataset-level performance.

- `mixture.wav`: the original 16 kHz mono test mixture, copied unchanged (8.845 s).
- `gt/source_0.wav`, `gt/source_1.wav`: references indexed by the original
  `dataset/groundtruth.scp`, copied unchanged (6.845 s and 8.295 s). Their contents
  match the corresponding test-set `s1_vad` and `s2_vad` files.
- `transcripts.json`: reference text from the original
  `dataset/LibriSpeech_WERMETADATA.scp`, keyed by the two LibriSpeech source IDs.
- `manifest.jsonl`: explicit input/GT/text mapping for inference and evaluation.
- `metadata.json`: original sample ID, source indexes and audio properties.

The mixture and GT have different durations because this is the existing
prepared research dataset. The PESQ evaluator retains the original common-length
cropping policy. No newly aligned references are synthesized.

Run inference and evaluation from the outer repository directory using the
commands in the main README. The manifest ID remains `2mix`.

The speech originates from [LibriSpeech / OpenSLR 12](https://www.openslr.org/12),
prepared by Vassil Panayotov with assistance from Daniel Povey, derived from
LibriVox audiobooks. OpenSLR distributes LibriSpeech under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The research preparation creates a two-speaker mixture and associated processed
reference signals. These audio files are dataset material, separate from the
repository's code license.
