from __future__ import annotations

import warnings
import wave

import pandas as pd
import torch

from speech_branch.dataset import JOINT_LABEL_NAMES, SpeechDataset, joint_label
from speech_branch.kemocon import read_annotation, read_perspective_annotation
from speech_branch.losses import compute_loss
from speech_branch.metrics import joint_metrics
from speech_branch.model import MockWavLMEncoder, SpeechEmotionModel
from train import _joint_class_weights, prediction_rows


def _config(noise_dir):
    return {
        "seed": 1,
        "dataset": {"name": "kemocon", "sample_rate": 16000, "segment_seconds": 1},
        "noise": {"enabled": True, "classes": {"babble": str(noise_dir)}, "snr_values": [-5, 0, 5, 10, 15]},
        "train": {"lambda_noise": 0.05, "lambda_snr": 0.02, "snr_mean": 7, "snr_std": 7},
    }


def _touch_wav(path):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(16000); handle.writeframes(b"\0\0" * 16000)


def test_canonical_joint_mapping():
    assert [joint_label(a, v) for a, v in [(0, 0), (1, 0), (0, 1), (1, 1)]] == [0, 2, 1, 3]
    assert [JOINT_LABEL_NAMES[i] for i in range(4)] == ["LALV", "LAHV", "HALV", "HAHV"]


def test_continuous_scores_are_preserved_before_thresholding(tmp_path):
    path = tmp_path / "P1.self.csv"
    pd.DataFrame({"seconds": [0, 5], "arousal": [2.5, 3.0], "valence": [3.2, 2.9]}).to_csv(path, index=False)
    rows, audit = read_annotation(path, emotion_threshold=3.0)
    assert rows[0]["arousal_raw"] == 2.5 and rows[0]["valence_raw"] == 3.2
    assert rows[0]["arousal"] == 0 and rows[0]["valence"] == 1
    assert rows[1]["arousal"] == 1 and rows[1]["valence"] == 0
    assert audit["emotion_threshold"] == 3.0


def test_three_perspective_scores_are_averaged_on_common_seconds(tmp_path):
    root = tmp_path / "emotion_annotations"
    (root / "self_annotations").mkdir(parents=True)
    (root / "partner_annotations").mkdir()
    (root / "external_annotations").mkdir()
    pd.DataFrame({"seconds": [5, 10], "arousal": [1, 5], "valence": [5, 1]}).to_csv(root / "self_annotations" / "P1.self.csv", index=False)
    pd.DataFrame({"seconds": [5, 10], "arousal": [3, 1], "valence": [3, 5]}).to_csv(root / "partner_annotations" / "P1.partner.csv", index=False)
    for reviewer, arousal, valence in [("R1", [2, 4], [1, 3]), ("R2", [4, 2], [3, 1])]:
        pd.DataFrame({"seconds": [0, 5], "arousal": arousal, "valence": valence}).to_csv(root / "external_annotations" / f"P1.{reviewer}.csv", index=False)
    rows, audit = read_perspective_annotation(root, "1", "mean_three", emotion_threshold=3.0)
    assert len(rows) == 1
    assert rows[0]["seconds"] == 5
    assert rows[0]["arousal_raw"] == (1 + 3 + 3) / 3
    assert rows[0]["valence_raw"] == (5 + 3 + 2) / 3
    assert rows[0]["arousal"] == 0 and rows[0]["valence"] == 1
    assert audit["alignment"] == "common_seconds"


def test_manifest_joint_fallback_and_validation(tmp_path, monkeypatch):
    noise = tmp_path / "noise.wav"; _touch_wav(noise)
    config = _config(tmp_path)
    base = {
        "sample_id": "s1", "source_audio_path": "audio.wav", "start_sec": 0, "duration_sec": 1,
        "arousal": 1, "valence": 0, "arousal_raw": 4, "valence_raw": 1, "debate_id": "d", "target_pid": "1",
    }
    csv_path = tmp_path / "old.csv"; pd.DataFrame([base]).to_csv(csv_path, index=False)
    monkeypatch.setattr("speech_branch.dataset.load_wav_segment", lambda *args, **kwargs: (torch.zeros(16000), 16000))
    monkeypatch.setattr("speech_branch.dataset.load_wav", lambda *args, **kwargs: (torch.zeros(16000), 16000))
    with warnings.catch_warnings(record=True) as caught:
        dataset = SpeechDataset(csv_path, config, "valid")
    assert any("no joint_label" in str(item.message) for item in caught)
    assert dataset[0]["joint_label"].item() == 2
    bad = dict(base); bad["joint_label"] = 3
    bad_path = tmp_path / "bad.csv"; pd.DataFrame([bad]).to_csv(bad_path, index=False)
    try:
        SpeechDataset(bad_path, config, "valid")
    except ValueError as error:
        assert "joint_label mismatch" in str(error)
    else:
        raise AssertionError("inconsistent joint_label was accepted")


def test_joint_head_loss_metrics_and_backward():
    model = SpeechEmotionModel(MockWavLMEncoder(hidden_size=8, stride=4), dropout=0)
    output = model(torch.randn(2, 320), torch.ones(2, 320, dtype=torch.bool))
    assert output["joint_logits"].shape == (2, 4)
    batch = {"arousal": torch.tensor([0, 1]), "valence": torch.tensor([0, 1]), "joint_label": torch.tensor([0, 3]), "noise_class": torch.tensor([0, 0]), "snr_db": torch.tensor([0.0, 10.0])}
    losses = compute_loss(output, batch, {"loss": {"lambda_joint": 0.5, "lambda_noise": 0.05, "lambda_snr": 0.02, "snr_mean": 7, "snr_std": 7}})
    assert torch.isfinite(losses["joint_loss"]) and torch.isfinite(losses["loss"])
    losses["loss"].backward()
    values = joint_metrics([0, 1, 2, 3], [0, 1, 3, 3])
    assert len(values["confusion_matrix"]) == 4 and len(values["confusion_matrix"][0]) == 4
    assert "joint_head_consistency_rate" not in values


def test_joint_weights_and_prediction_columns(tmp_path):
    counts, weights = _joint_class_weights(pd.Series([0, 0, 1, 2, 3]))
    assert counts == [2, 1, 1, 1] and weights[0] == 0.625
    record = {"sample_id": "s", "debate_id": "d", "target_pid": "1", "start_sec": 0, "joint_target": 0, "joint_prediction": 0, "joint_prob_lalv": .4, "joint_prob_lahv": .3, "joint_prob_halv": .2, "joint_prob_hahv": .1, "noise_class": "babble", "noise_class_prediction": 0, "snr_db": 0, "snr_prediction": 0, "layer_weight_3": .25, "layer_weight_6": .25, "layer_weight_9": .25, "layer_weight_12": .25}
    row = prediction_rows([record], {"noise": {"classes": {"babble": "x"}}, "train": {"snr_mean": 7, "snr_std": 7}})[0]
    assert all(name in row for name in ("joint_prob_lalv", "joint_prob_lahv", "joint_prob_halv", "joint_prob_hahv"))
