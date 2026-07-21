from __future__ import annotations

import hashlib
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from .audio import NOISE_NAMES, NOISE_TO_ID, list_noise_files, load_wav, load_wav_segment, prepare_waveform
from .labels import JOINT_LABEL_NAMES, joint_label


def _va_binary_label(value: Any, scheme: str) -> int:
    if isinstance(value, str):
        value = value.strip().lower()
        if scheme in {"k_emocon_1_5", "kemocon_1_5"} and value.isdigit():
            value = int(value)
        elif value in {"low", "negative", "0"}:
            return 0
        elif value in {"high", "positive", "1"}:
            return 1
        else:
            raise ValueError(f"Unknown VA label: {value!r}")
    score = int(value)
    if scheme in {"k_emocon_1_5", "kemocon_1_5"}:
        if not 1 <= score <= 5:
            raise ValueError(f"K-EmoCon VA score must be in [1, 5], got {value!r}")
        return int(score >= 3)
    if score not in (0, 1):
        raise ValueError(f"Binary VA label must be 0 or 1, got {value!r}")
    return score


def joint_name(label: int) -> str:
    try:
        return JOINT_LABEL_NAMES[int(label)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"joint_label must be in [0, 3], got {label!r}") from exc


def _noise_label(value: Any, names: list[str] | None = None) -> int:
    names = names or NOISE_NAMES
    if isinstance(value, str):
        value = value.strip().lower()
        if value in names:
            return names.index(value)
        if value in NOISE_TO_ID and NOISE_NAMES == names:
            return NOISE_TO_ID[value]
    index = int(value)
    if not 0 <= index < len(names):
        raise ValueError(f"noise_class must be in [0, {len(names) - 1}], got {value!r}")
    return index


def _stable_seed(seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return (int(seed) + int.from_bytes(digest[:8], "little")) % (2**63 - 1)


class SpeechDataset(Dataset):
    """Legacy CSV dataset plus lazy, noisy K-EmoCon manifest loading."""

    def __init__(self, csv_path: str | Path, config: dict[str, Any], split: str = "train"):
        self.csv_path = Path(csv_path)
        self.config = config
        self.split = split
        self.is_kemocon = config.get("dataset", {}).get("name", "").lower() == "kemocon"
        if self.is_kemocon:
            self._init_kemocon()
        else:
            self._init_legacy()

    def _init_legacy(self) -> None:
        self.mode = self.config["data"]["mode"]
        self.va_label_scheme = self.config["data"].get("va_label_scheme", "binary")
        self.sample_rate = int(self.config["data"]["sample_rate"])
        self.target_length = int(self.sample_rate * float(self.config["data"]["clip_seconds"]))
        self.snr_choices = [float(x) for x in self.config["data"].get("snr_choices", [-5, 0, 5, 10, 15])]
        self.noise_names = list(self.config["data"].get("noise_classes", NOISE_NAMES))
        self._noise_waveform_cache: dict[Path, torch.Tensor] = {}
        self.table = pd.read_csv(self.csv_path)
        required = {"audio_path", "arousal", "valence"}
        if self.mode == "pre_noised":
            required |= {"noise_class", "snr_db"}
        missing = required - set(self.table.columns)
        if missing:
            raise ValueError(f"{self.csv_path} is missing columns: {sorted(missing)}")
        self.noise_files = list_noise_files(self.config["data"]["noise_dir"], self.noise_names) if self.mode == "online_mix" else None

    def _init_kemocon(self) -> None:
        self.table = pd.read_csv(self.csv_path)
        required = {"sample_id", "source_audio_path", "start_sec", "duration_sec", "arousal", "valence", "arousal_raw", "valence_raw", "target_pid", "debate_id"}
        missing = required - set(self.table.columns)
        if missing:
            raise ValueError(f"{self.csv_path} is missing columns: {sorted(missing)}")
        if "joint_label" not in self.table.columns:
            warnings.warn(
                f"{self.csv_path} has no joint_label; generating it dynamically from arousal and valence.",
                UserWarning,
                stacklevel=2,
            )
        else:
            for row_index, row in self.table.iterrows():
                expected = joint_label(row["arousal"], row["valence"])
                try:
                    actual = int(row["joint_label"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid joint_label at row {row_index}: {row['joint_label']!r}") from exc
                if actual != expected:
                    raise ValueError(
                        f"joint_label mismatch at row {row_index}: expected {expected} from "
                f"2 * arousal + valence, got {actual}"
                    )
        dataset_cfg = self.config["dataset"]
        self.sample_rate = int(dataset_cfg.get("sample_rate", 16000))
        self.target_length = int(round(self.sample_rate * float(dataset_cfg.get("segment_seconds", 5))))
        noise_cfg = self.config.get("noise", {})
        self.use_noise_augmentation = bool(noise_cfg.get("enabled", True))
        self.noise_names = list(noise_cfg.get("classes", {}).keys()) or list(NOISE_NAMES)
        self.snr_choices = [float(x) for x in noise_cfg.get("snr_values", [-5, 0, 5, 10, 15])]
        self._noise_waveform_cache: dict[Path, torch.Tensor] = {}
        if self.use_noise_augmentation and noise_cfg.get("classes"):
            self.noise_files = self._list_configured_noise(noise_cfg["classes"])
        elif self.use_noise_augmentation:
            self.noise_files = list_noise_files(noise_cfg.get("root", ""), self.noise_names)
        else:
            self.noise_files = None
        self.epoch = 0

    @staticmethod
    def _list_configured_noise(classes: dict[str, str]) -> dict[int, list[Path]]:
        result: dict[int, list[Path]] = {}
        for idx, (name, folder) in enumerate(classes.items()):
            path = Path(folder)
            if path.is_file():
                files = [path] if path.suffix.lower() == ".wav" else []
            else:
                files = sorted(path.glob("*.wav"))
            if not files:
                raise FileNotFoundError(f"No .wav noise files found for class '{name}' in {folder}")
            result[idx] = files
        return result

    def _load_cached_noise(self, path: str | Path) -> torch.Tensor:
        """Load each noise file once per DataLoader worker."""
        path = Path(path)
        waveform = self._noise_waveform_cache.get(path)
        if waveform is None:
            waveform, _ = load_wav(path, self.sample_rate)
            self._noise_waveform_cache[path] = waveform
        return waveform

    def __len__(self) -> int:
        return len(self.table)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _generator(self, index: int, sample_id: str | None = None) -> torch.Generator:
        generator = torch.Generator()
        seed = int(self.config.get("seed", 42))
        if self.is_kemocon:
            sid = sample_id or str(self.table.iloc[index]["sample_id"])
            seed = _stable_seed(seed, sid) if self.split != "train" else _stable_seed(seed + self.epoch * 100003, sid)
        else:
            seed += index + (self.epoch if self.split == "train" else 0) * 100003
        generator.manual_seed(seed)
        return generator

    def _get_kemocon(self, index: int) -> dict[str, Any]:
        row = self.table.iloc[index]
        sample_id = str(row["sample_id"])
        generator = self._generator(index, sample_id)
        clean, _ = load_wav_segment(row["source_audio_path"], float(row["start_sec"]), float(row["duration_sec"]), self.sample_rate)
        noise_class = -1
        snr_db = float("nan")
        if self.use_noise_augmentation:
            noise_class = int(torch.randint(len(self.noise_names), (), generator=generator))
            noise_path = self.noise_files[noise_class][int(torch.randint(len(self.noise_files[noise_class]), (), generator=generator))]
            noise = self._load_cached_noise(noise_path)
            snr_db = self.snr_choices[int(torch.randint(len(self.snr_choices), (), generator=generator))]
            waveform, attention_mask = prepare_waveform(clean, self.target_length, noise=noise, snr_db=snr_db, generator=generator)
        else:
            waveform, attention_mask = prepare_waveform(clean, self.target_length, generator=generator)
        arousal = int(row["arousal"])
        valence = int(row["valence"])
        computed_joint = joint_label(arousal, valence)
        if "joint_label" in self.table.columns:
            manifest_joint = int(row["joint_label"])
            if manifest_joint != computed_joint:
                raise ValueError(f"joint_label mismatch for sample {sample_id}: expected {computed_joint}, got {manifest_joint}")
        return {
            "waveform": waveform,
            "attention_mask": attention_mask,
            "arousal": torch.tensor(arousal, dtype=torch.long),
            "valence": torch.tensor(valence, dtype=torch.long),
            "joint_label": torch.tensor(computed_joint, dtype=torch.long),
            "noise_class": torch.tensor(noise_class, dtype=torch.long),
            "snr_db": torch.tensor(snr_db, dtype=torch.float32),
            "sample_id": sample_id,
            "debate_id": str(row["debate_id"]),
            "target_pid": str(row["target_pid"]),
            "start_sec": torch.tensor(float(row["start_sec"]), dtype=torch.float32),
            "target_speech_ratio": torch.tensor(float(row.get("target_speech_ratio", 0.0)), dtype=torch.float32),
            "partner_speech_ratio": torch.tensor(float(row.get("partner_speech_ratio", 0.0)), dtype=torch.float32),
            "source_audio_path": str(row["source_audio_path"]),
            "unsafe_mixed_speaker_debug": int(row.get("unsafe_mixed_speaker_debug", 0)),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.is_kemocon:
            return self._get_kemocon(index)
        row = self.table.iloc[index]
        generator = self._generator(index)
        audio_path = Path(str(row["audio_path"]))
        if not audio_path.is_absolute():
            audio_path = self.csv_path.parent / audio_path
        clean, _ = load_wav(audio_path, self.sample_rate)
        noise_class = -1
        snr_db = float("nan")
        if self.mode == "pre_noised":
            noise_class = _noise_label(row["noise_class"], self.noise_names)
            snr_db = float(row["snr_db"])
            waveform, attention_mask = prepare_waveform(clean, self.target_length, generator=generator)
        else:
            noise_class = int(torch.randint(len(self.noise_names), (), generator=generator))
            noise_path = self.noise_files[noise_class][int(torch.randint(len(self.noise_files[noise_class]), (), generator=generator))]
            noise = self._load_cached_noise(noise_path)
            snr_db = self.snr_choices[int(torch.randint(len(self.snr_choices), (), generator=generator))]
            waveform, attention_mask = prepare_waveform(clean, self.target_length, noise=noise, snr_db=snr_db, generator=generator)
        arousal = _va_binary_label(row["arousal"], self.va_label_scheme)
        valence = _va_binary_label(row["valence"], self.va_label_scheme)
        computed_joint = joint_label(arousal, valence)
        return {
            "waveform": waveform,
            "attention_mask": attention_mask,
            "arousal": torch.tensor(arousal, dtype=torch.long),
            "valence": torch.tensor(valence, dtype=torch.long),
            "joint_label": torch.tensor(computed_joint, dtype=torch.long),
            "noise_class": torch.tensor(noise_class, dtype=torch.long),
            "snr_db": torch.tensor(snr_db, dtype=torch.float32),
            "audio_path": str(row["audio_path"]),
        }


def prepare_inference_waveform(config: dict[str, Any], audio_path: str | Path, start_sec: float = 0.0, duration_sec: float | None = None, sample_id: str = "predict") -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Load a window and optionally apply the same deterministic artificial noise as evaluation."""
    dataset_cfg = config.get("dataset", {})
    sr = int(dataset_cfg.get("sample_rate", config.get("data", {}).get("sample_rate", 16000)))
    duration = float(duration_sec or dataset_cfg.get("segment_seconds", config.get("data", {}).get("clip_seconds", 5.0)))
    length = int(round(sr * duration))
    clean, _ = load_wav_segment(audio_path, start_sec, duration, sr)
    generator = torch.Generator().manual_seed(_stable_seed(int(config.get("seed", 42)), sample_id))
    noise_cfg = config.get("noise", {})
    if not noise_cfg.get("enabled", True):
        return (*prepare_waveform(clean, length, generator=generator), -1, float("nan"))
    names = list(noise_cfg.get("classes", {}).keys()) or list(NOISE_NAMES)
    if noise_cfg.get("classes"):
        files = SpeechDataset._list_configured_noise(noise_cfg["classes"])
    else:
        files = list_noise_files(noise_cfg.get("root", ""), names)
    noise_class = int(torch.randint(len(names), (), generator=generator))
    noise_path = files[noise_class][int(torch.randint(len(files[noise_class]), (), generator=generator))]
    noise, _ = load_wav(noise_path, sr)
    snrs = [float(x) for x in noise_cfg.get("snr_values", config.get("data", {}).get("snr_choices", [-5, 0, 5, 10, 15]))]
    snr_db = snrs[int(torch.randint(len(snrs), (), generator=generator))]
    return (*prepare_waveform(clean, length, noise=noise, snr_db=snr_db, generator=generator), noise_class, snr_db)
