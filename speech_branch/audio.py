from __future__ import annotations

from pathlib import Path
import wave

import torch
import torch.nn.functional as F

NOISE_NAMES = ["babble", "cafe", "car", "factory", "street"]
NOISE_TO_ID = {name: i for i, name in enumerate(NOISE_NAMES)}


def _load_audio(path: str | Path, frame_offset: int = 0, num_frames: int = -1) -> tuple[torch.Tensor, int]:
    import torchaudio

    try:
        return torchaudio.load(str(path), frame_offset=frame_offset, num_frames=num_frames)
    except (ImportError, ModuleNotFoundError, RuntimeError):
        # torchaudio 2.9 delegates decoding to optional torchcodec.
        import soundfile as sf

        data, sample_rate = sf.read(str(path), start=frame_offset, frames=num_frames, always_2d=True, dtype="float32")
        return torch.from_numpy(data.T.copy()), int(sample_rate)


def wav_info(path: str | Path) -> tuple[int, int, int]:
    """Return sample_rate, frame_count, channel_count across torchaudio versions."""
    import torchaudio

    if hasattr(torchaudio, "info"):
        info = torchaudio.info(str(path))
        return int(info.sample_rate), int(info.num_frames), int(info.num_channels)
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getframerate(), handle.getnframes(), handle.getnchannels()
    except (wave.Error, OSError):
        waveform, sample_rate = _load_audio(path)
        return int(sample_rate), int(waveform.shape[-1]), int(waveform.shape[0])


def load_wav(path: str | Path, target_sr: int = 16000) -> tuple[torch.Tensor, int]:
    """Load a waveform as mono float32 [L], resampling when needed."""
    import torchaudio

    waveform, sr = _load_audio(path)  # [channels, samples]
    waveform = waveform.float()
    waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    return waveform, sr


def load_wav_segment(
    path: str | Path,
    start_sec: float,
    duration_sec: float,
    target_sr: int = 16000,
) -> tuple[torch.Tensor, int]:
    """Read only one source segment, then convert it to mono and target_sr."""
    import torchaudio

    source_sr, _, _ = wav_info(path)
    frame_offset = max(0, int(round(float(start_sec) * source_sr)))
    num_frames = max(0, int(round(float(duration_sec) * source_sr)))
    waveform, sr = _load_audio(path, frame_offset=frame_offset, num_frames=num_frames)
    waveform = waveform.float()
    waveform = waveform.mean(dim=0) if waveform.shape[0] > 1 else waveform[0]
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        sr = target_sr
    return waveform, sr


def crop_or_pad(waveform: torch.Tensor, length: int, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fixed [length] audio and a valid-sample mask [length]."""
    waveform = waveform.flatten()
    if waveform.numel() >= length:
        max_start = waveform.numel() - length
        start = int(torch.randint(max_start + 1, (), generator=generator)) if max_start else 0
        return waveform[start : start + length], torch.ones(length, dtype=torch.bool)
    output = torch.zeros(length, dtype=waveform.dtype)
    output[: waveform.numel()] = waveform
    mask = torch.zeros(length, dtype=torch.bool)
    mask[: waveform.numel()] = True
    return output, mask


def rms(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.mean(x.square()).clamp_min(1e-8))


def mix_noise(clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """Mix using alpha=RMS(x)/(RMS(n)*10**(snr_db/20)), then clamp safely."""
    noise = noise.flatten()
    if noise.numel() < clean.numel():
        repeats = (clean.numel() + noise.numel() - 1) // max(noise.numel(), 1)
        noise = noise.repeat(repeats)
    if noise.numel() > clean.numel():
        noise = noise[: clean.numel()]
    alpha = rms(clean) / (rms(noise) * (10.0 ** (snr_db / 20.0)))
    noisy = clean + alpha * noise
    # Keep finite values and avoid clipping at the audio boundary.
    noisy = torch.nan_to_num(noisy)
    peak = noisy.abs().max()
    return noisy.div(torch.maximum(peak, torch.tensor(1.0, dtype=noisy.dtype)))


def list_noise_files(noise_dir: str | Path, names: list[str] | None = None) -> dict[int, list[Path]]:
    root = Path(noise_dir)
    names = names or NOISE_NAMES
    result: dict[int, list[Path]] = {}
    for idx, name in enumerate(names):
        folder = root / name
        files = sorted(folder.glob("*.wav")) if folder.exists() else []
        if not files:
            raise FileNotFoundError(f"No .wav noise files found for class '{name}' in {folder}")
        result[idx] = files
    return result


def prepare_waveform(
    clean: torch.Tensor,
    target_length: int,
    noise: torch.Tensor | None = None,
    snr_db: float | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop/pad clean audio, and optionally mix noise before final normalization."""
    clean = clean.flatten()
    # Preserve the real-audio mask: padded tail is not a valid frame.
    clean_fixed, mask = crop_or_pad(clean, target_length, generator)
    if noise is not None and snr_db is not None:
        noise_fixed, _ = crop_or_pad(noise, target_length, generator)
        clean_fixed = mix_noise(clean_fixed, noise_fixed, snr_db)
    return clean_fixed, mask
