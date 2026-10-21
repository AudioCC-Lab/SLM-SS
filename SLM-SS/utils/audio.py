from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch


def load_input(path):
    info = sf.info(str(path))
    audio, _ = librosa.load(str(path), sr=16000, mono=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    audio = np.float32(np.pad(audio, (0, max(0, 8000 - len(audio)))))
    audio = audio / (np.abs(audio).max() + 1e-5) * 0.5
    return torch.from_numpy(audio), {
        "input_sample_rate": info.samplerate, "input_channels": info.channels,
        "input_frames": info.frames, "input_duration": info.duration,
        "processed_samples": len(audio),
    }
