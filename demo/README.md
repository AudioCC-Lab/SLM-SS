# SLM-SS interactive demo

Separate a recording of two or three speakers and listen to each voice as it becomes available. You can use a bundled English example, select an audio file, or record from a microphone. Each result is a downloadable mono WAV at 24 kHz.

| | [Open the browser demo](https://audiocc-lab.github.io/SLM-SS/) | Run the Python demo |
|---|---|---|
| Compute | WebGPU in a desktop browser | PyTorch on NVIDIA CUDA or Apple MPS |
| First use | About 862 MB of browser weights from Hugging Face | About 3.21 GB if both checkpoints are missing |
| Model | `l_s`, mixed FP16/FP32 storage | `l_s`, FP32, no quantization |
| Audio processing | In the browser | On your computer through a loopback server |

Open **BibTeX** to see the [T-ASLP 2027 article](https://doi.org/10.1109/TASLPRO.2026.3751943) and the [ICASSP 2026 paper](https://doi.org/10.1109/ICASSP55912.2026.11463173) together. You can copy either entry or [download both](https://audiocc-lab.github.io/SLM-SS/slm-ss.bib).

Both demos run beam search with 10 candidates. For the paper's evaluation settings, use the [command-line inference and evaluation instructions](../README.md#two-speaker-example). The CLI defaults to beam size 20. The two demo implementations can produce slightly different token sequences.

## Run locally

Use a Python 3.10–3.12 environment. The repository includes the built web interface. You only need Python packages to start the server.

```bash
git clone https://github.com/AudioCC-Lab/SLM-SS.git
cd SLM-SS
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.

Install a matching pair of PyTorch and torchaudio wheels for your device. The following examples use [PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/). For other CUDA versions, select the matching wheels in the [PyTorch installer](https://pytorch.org/get-started/locally/).

**Apple Silicon**

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0
```

**NVIDIA GPU with a CUDA 12.8 compatible driver**

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

**Start the demo** from the repository root on either platform.

```bash
python -m pip install -r demo/requirements.txt
python demo/app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) after the server prints the URL. The interface opens in English. Select **中文** to switch languages without restarting a download or a running job. Click **Separate speakers** to run the default example. Use **Three speakers** for the three-speaker mixture or **Choose audio** for your own recording. Each separated track has a **Download WAV** link. Press Ctrl+C in the terminal to stop the server.

The default device order is CUDA, then MPS. The separator runs on the selected accelerator. A CPU worker reconstructs waveforms with WavTokenizer while the separator continues generating tokens. The server uses FFmpeg from your PATH or the binary supplied by `imageio-ffmpeg`.

## Checkpoints and offline use

The launcher reuses the standard checkpoint paths below. For each missing file, it downloads the public source at a pinned revision and checks its SHA-256 digest. WavTokenizer conversion extracts the tensors and configuration without quantizing them. Allow about 5 GB for the download cache and the installed checkpoints, in addition to the Python environment.

| Local file | Source |
|---|---|
| `SLM-SS/checkpoints/l_s.ckpt` | [AudioCC-Lab/SLM-SS](https://huggingface.co/AudioCC-Lab/SLM-SS) |
| `WavTokenizer/checkpoints/wavtokenizer_75.ckpt` | [novateur/WavTokenizer-large-speech-75token](https://huggingface.co/novateur/WavTokenizer-large-speech-75token) |

Run `python demo/app.py --prepare-only` to prepare the files in advance. After installing dependencies and weights, `python demo/app.py --offline` starts the demo without downloading anything. You can also follow the [manual checkpoint instructions](../README.md#model-assets). Evaluation models are optional and are unused by the demo.

| Option | Behavior |
|---|---|
| `--device cuda` or `--device mps` | Require a specific accelerator. |
| `--device cpu` | Use a slower CPU path for debugging. |
| `--port 8080` | Listen on http://127.0.0.1:8080 instead. |

The server binds to `127.0.0.1` and accepts same-origin browser requests. Use recordings of at least 2 seconds and at most 64 MiB. Only the first 20 seconds are processed. Uploaded files are deleted after the job. Results stay in a temporary directory for about six hours or until normal shutdown. Save any tracks you want to keep.

## Browser build and tests

The [GitHub Pages demo](https://audiocc-lab.github.io/SLM-SS/) uses a Web Worker and WebGPU. Use desktop Chrome or Edge with hardware acceleration enabled. The browser requests [model shards](https://huggingface.co/AudioCC-Lab/SLM-SS/tree/main/webgpu) only after separation starts, verifies their hashes, and reuses Cache Storage where available. It needs no Python service. If your browser lacks WebGPU, use the Python version above.

The two interfaces share the React source in `src/`. The Python API lives in `backend/`, and `browser/` contains the WebGPU kernels, model loader and decoder. To modify the interface, install Node.js and run these commands from `demo/`.

```bash
npm install
npm run build
npm run build:pages
```

The first build updates the bundled `web/` directory. The second creates a standalone `pages/` directory for HTTPS or localhost hosting. The published site is the root of the `gh-pages` branch.

Run the demo tests from the repository root. They do not need model downloads or a GPU.

```bash
python -m unittest demo.test_assets demo.test_server
python -m unittest discover -s tests -p 'test_demo*.py'
```

See [sample attribution](assets/licenses/samples.md), [software notices](assets/licenses/upstream.txt), and [third-party sources](../THIRD_PARTY_NOTICES.md).
