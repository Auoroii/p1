from __future__ import annotations

import copy
import wave

import pandas as pd
import pytest
import torch
import torchaudio

from speech_branch.dataset import SpeechDataset
from speech_branch.cross_validation import build_fold_tables, validate_fixed_fold_manifest
from speech_branch.kemocon import (
    KEMOCON_RECOMMENDED_DYAD_FOLDS,
    build_manifests,
    fixed_dyad_fold_mapping,
    parse_debate_filename,
    read_annotation,
    window_speaker_ratios,
)
from speech_branch.losses import compute_loss
from speech_branch.model import MockWavLMEncoder, SpeechEmotionModel


def _save_wav(path, waveform, sample_rate):
    data = torch.clamp(waveform, -1, 1).mul(32767).short().numpy().tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(int(waveform.shape[0]))
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(data)


def _make_fixture(tmp_path):
    root = tmp_path / "K-EmoCon"
    audio_dir = root / "debate_audios"
    ann = root / "emotion_annotations" / "self_annotations"
    audio_dir.mkdir(parents=True)
    ann.mkdir(parents=True)
    noise = tmp_path / "noise"
    for name in ["babble", "cafe", "car", "factory", "street"]:
        (noise / name).mkdir(parents=True)
        _save_wav(noise / name / "noise.wav", torch.randn(1, 16000), 16000)
    for debate in ["p1.p2", "p3.p4", "p5.p6"]:
        path = audio_dir / f"{debate}.wav"
        _save_wav(path, torch.randn(1, 320000), 16000)
        x, y = debate.split(".")
        for pid in (x[1:], y[1:]):
            pd.DataFrame({"seconds": [0, 5, 10, 15, 20], "arousal": [1, 2, 3, 4, 5], "valence": [5, 2, 3, "x", 1]}).to_csv(ann / f"P{pid}.self.csv", index=False)
    activity = tmp_path / "speaker_activity.csv"
    pd.DataFrame([
        {"debate_id": debate, "start_sec": 0, "end_sec": 10, "speaker_pid": debate.split(".")[0][1:]}
        for debate in ["p1.p2", "p3.p4", "p5.p6"]
    ] + [
        {"debate_id": debate, "start_sec": 10, "end_sec": 20, "speaker_pid": debate.split(".")[1][1:]}
        for debate in ["p1.p2", "p3.p4", "p5.p6"]
    ]).to_csv(activity, index=False)
    config = {
        "seed": 42,
        "dataset": {"name": "kemocon", "root": str(root), "audio_dir": str(audio_dir), "annotation_root": str(root / "emotion_annotations"), "metadata_dir": str(root / "metadata"), "annotation_perspective": "self", "segment_seconds": 5, "sample_rate": 16000},
        "speaker_filter": {"enabled": True, "activity_csv": str(activity), "min_target_ratio": .60, "max_partner_ratio": .20, "allow_unfiltered_debug": False},
        "split": {"method": "group_kfold", "n_splits": 3, "seed": 42, "test_fold": 0, "val_fold": 1},
        "manifest": {"output_dir": str(tmp_path / "manifests")},
        "data": {"batch_size": 2, "num_workers": 0},
        "noise": {"enabled": True, "always_add_noise": True, "root": str(noise), "classes": {name: str(noise / name) for name in ["babble", "cafe", "car", "factory", "street"]}, "snr_values": [-5, 0, 5, 10, 15]},
        "train": {"lambda_noise": .05, "lambda_snr": .02, "snr_mean": 7, "snr_std": 7},
    }
    return config


def test_filename_and_annotation_alignment(tmp_path):
    assert parse_debate_filename("p1.p2.wav") == {"debate_id": "p1.p2", "participant_x": "1", "participant_y": "2"}
    path = tmp_path / "P1.self.csv"
    pd.DataFrame({"SECONDS": [0, 5, 10, 15, 20], "AROUSAL": [5, 1, 2, "x", 4], "Valence": [1, 2, 3, 4, 5]}).to_csv(path, index=False)
    rows, _ = read_annotation(path, 4)
    assert [row["arousal_raw"] for row in rows] == [1, 2, 4]
    assert rows[0]["arousal"] == 0 and rows[1]["arousal"] == 0 and rows[-1]["arousal"] == 1


def test_manifest_filter_split_and_dataloader(tmp_path):
    config = _make_fixture(tmp_path)
    tables, summary = build_manifests(config)
    assert len(tables["all"]) == 9  # invalid labels and speaker-inactive windows are removed
    assert not (set(tables["train"].debate_id) & set(tables["val"].debate_id))
    assert not (set(tables["train"].debate_id) & set(tables["test"].debate_id))
    assert not (set(tables["val"].debate_id) & set(tables["test"].debate_id))
    output = config["manifest"]["output_dir"]
    for name, table in tables.items():
        table.to_csv(f"{output}/{name}.csv", index=False) if False else None
    # Use the test table directly without requiring a second project-level write helper.
    csv = tmp_path / "test.csv"
    tables["test"].to_csv(csv, index=False)
    dataset = SpeechDataset(csv, config, "valid")
    first = dataset[0]
    second = dataset[0]
    assert first["waveform"].shape == (80000,)
    assert torch.equal(first["waveform"], second["waveform"])
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["waveform"].shape[1:] == (80000,)


def test_speaker_overlap_is_filtered():
    activity = {"p1.p2": [{"start": 0, "end": 5, "speaker_pid": "1"}, {"start": 2, "end": 5, "speaker_pid": "2"}]}
    target, partner = window_speaker_ratios(activity, "p1.p2", "1", "2", 0, 5)
    assert target == 1.0 and partner == .6


def test_recommended_fixed_dyad_folds_are_speaker_and_session_independent():
    debates = [debate for fold in KEMOCON_RECOMMENDED_DYAD_FOLDS.values() for debate in fold]
    split_config = {"method": "fixed_dyad_group_5fold", "n_splits": 5}
    mapping = fixed_dyad_fold_mapping(debates, split_config)
    rows = []
    for debate in debates:
        left, right = (value[1:] for value in debate.split("."))
        for label in range(4):
            rows.append({
                "sample_id": f"{debate}_{label}",
                "debate_id": debate,
                "target_pid": left,
                "partner_pid": right,
                "joint_label": label,
                "fold": mapping[debate],
                "split": "train",
            })
    all_table = pd.DataFrame(rows)

    validate_fixed_fold_manifest(all_table, {"split": split_config})
    tables, summary = build_fold_tables(all_table, test_fold="A", val_fold="B")

    assert summary["train_folds"] == ["C", "D", "E"]
    assert summary["val_fold"] == "B"
    assert summary["test_fold"] == "A"
    assert all(not values for values in summary["overlaps"].values())
    assert set(tables["test"].debate_id) == set(KEMOCON_RECOMMENDED_DYAD_FOLDS[0])
    assert set(tables["val"].debate_id) == set(KEMOCON_RECOMMENDED_DYAD_FOLDS[1])
    assert len(tables["all"]) == len(tables["train"]) + len(tables["val"]) + len(tables["test"])


def test_fixed_dyad_mapping_rejects_manifest_drift():
    debates = [debate for fold in KEMOCON_RECOMMENDED_DYAD_FOLDS.values() for debate in fold]
    with pytest.raises(ValueError, match="does not match"):
        fixed_dyad_fold_mapping(debates[:-1], {"method": "fixed_dyad_group_5fold", "n_splits": 5})


def test_mock_encoder_forward_backward():
    model = SpeechEmotionModel(MockWavLMEncoder(hidden_size=8, stride=4), dropout=0)
    output = model(torch.randn(2, 320), torch.ones(2, 320, dtype=torch.bool))
    loss = compute_loss(output, {"joint_label": torch.tensor([2, 1]), "noise_class": torch.tensor([0, 1]), "snr_db": torch.tensor([0., 10.])}, {"train": {"lambda_noise": .05, "lambda_snr": .02, "snr_mean": 7, "snr_std": 7}})["loss"]
    loss.backward()
    assert torch.isfinite(loss)
