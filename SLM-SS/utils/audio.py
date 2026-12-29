import librosa
import numpy as np
import soundfile as sf
import torch


def load_input(path):
    try:
        info = sf.info(str(path))
    except sf.LibsndfileError:
        # M4A/AAC may need librosa's FFmpeg fallback. Recover metadata before
        # downmixing and resampling, since libsndfile cannot inspect the file.
        native, sr = librosa.load(str(path), sr=None, mono=False)
        frames = native.shape[-1]
        channels = 1 if native.ndim == 1 else native.shape[0]
        duration = frames / sr
        audio = librosa.resample(librosa.to_mono(native), orig_sr=sr, target_sr=16000)
    else:
        sr, channels = info.samplerate, info.channels
        frames, duration = info.frames, info.duration
        audio, _ = librosa.load(str(path), sr=16000, mono=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    audio = np.float32(np.pad(audio, (0, max(0, 8000 - len(audio)))))
    audio = audio / (np.abs(audio).max() + 1e-5) * 0.5
    return torch.from_numpy(audio), {
        "input_sample_rate": sr, "input_channels": channels,
        "input_frames": frames, "input_duration": duration,
        "processed_samples": len(audio),
    }
