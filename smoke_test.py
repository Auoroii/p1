from __future__ import annotations

import torch

from speech_branch.losses import compute_loss
from speech_branch.model import MockWavLMEncoder, SpeechEmotionModel


def main() -> None:
    torch.manual_seed(7)
    config = {"train": {"lambda_noise": 0.05, "lambda_snr": 0.02, "snr_mean": 7.0, "snr_std": 7.0}}
    encoder = MockWavLMEncoder(hidden_size=24, num_layers=12, stride=4)
    model = SpeechEmotionModel(encoder, dropout=0.0)
    waveform = torch.randn(2, 320, requires_grad=False)
    attention_mask = torch.ones(2, 320, dtype=torch.bool)
    attention_mask[0, 240:] = False
    outputs = model(waveform, attention_mask)
    assert "arousal_logits" not in outputs
    assert "valence_logits" not in outputs
    assert outputs["joint_logits"].shape == (2, 4)
    assert outputs["noise_logits"].shape == (2, 5)
    assert outputs["snr_prediction"].shape == (2, 1)
    assert outputs["speech_embedding"].shape == (2, 256)
    assert outputs["noise_condition"].shape == (2, 128)
    assert outputs["layer_attention"].shape == (2, 4)
    assert len(outputs["time_attentions"]) == 4
    assert torch.allclose(outputs["layer_attention"].sum(-1), torch.ones(2), atol=1e-5)
    for weights in outputs["time_attentions"]:
        assert weights.shape == (2, 80)
        assert torch.allclose(weights[0, :60].sum(), torch.tensor(1.0), atol=1e-5)
        assert torch.all(weights[0, 60:] == 0)
    batch = {
        "joint_label": torch.tensor([2, 1]),
        "noise_class": torch.tensor([2, 4]),
        "snr_db": torch.tensor([0.0, 10.0]),
    }
    losses = compute_loss(outputs, batch, config)
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["joint_loss"])
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.all((outputs["joint_logits"].argmax(-1) >= 0) & (outputs["joint_logits"].argmax(-1) <= 3))
    print("smoke_test passed: joint shapes, finite losses, backward, masks, and normalized attention are valid")


if __name__ == "__main__":
    main()
