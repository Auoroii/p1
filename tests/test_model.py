import torch

from speech_branch.losses import compute_loss
from speech_branch.model import MockWavLMEncoder, SpeechEmotionModel


def test_mock_forward_and_backward():
    torch.manual_seed(0)
    model = SpeechEmotionModel(MockWavLMEncoder(hidden_size=16, stride=4), dropout=0.0)
    x = torch.randn(2, 160)
    mask = torch.ones(2, 160, dtype=torch.bool)
    mask[1, 120:] = False
    output = model(x, mask)
    config = {"train": {"lambda_noise": 0.05, "lambda_snr": 0.02, "snr_mean": 7.0, "snr_std": 7.0}}
    loss = compute_loss(output, {"joint_label": torch.tensor([2, 1]), "noise_class": torch.tensor([0, 3]), "snr_db": torch.tensor([-5.0, 15.0])}, config)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert output["layer_attention"].shape == (2, 4)
    assert torch.allclose(output["layer_attention"].sum(1), torch.ones(2), atol=1e-5)


def test_time_attention_masks_padding():
    model = SpeechEmotionModel(MockWavLMEncoder(hidden_size=12, stride=4), dropout=0.0)
    x = torch.randn(1, 160)
    mask = torch.zeros(1, 160, dtype=torch.bool)
    mask[:, :80] = True
    output = model(x, mask)
    for attention in output["time_attentions"]:
        valid = attention[0] > 0
        assert torch.allclose(attention[0, valid].sum(), torch.tensor(1.0), atol=1e-5)
        assert torch.all(attention[0, ~valid] == 0)


def test_post_wavlm_modules_can_be_disabled():
    torch.manual_seed(0)
    model = SpeechEmotionModel(
        MockWavLMEncoder(hidden_size=12, stride=4),
        dropout=0.0,
        use_post_wavlm_modules=False,
    )
    output = model(torch.randn(2, 160), torch.ones(2, 160, dtype=torch.bool))
    assert output["joint_logits"].shape == (2, 4)
    assert output["speech_embedding"].shape == (2, 12)
    assert output["noise_logits"] is None
    assert output["snr_prediction"] is None
    assert output["layer_attention"] is None

    config = {"loss": {"lambda_noise": 0.05, "lambda_snr": 0.02}}
    losses = compute_loss(
        output,
        {"joint_label": torch.tensor([0, 3]), "noise_class": torch.tensor([0, 1]), "snr_db": torch.tensor([0.0, 10.0])},
        config,
    )
    assert losses["noise"].item() == 0.0
    assert losses["snr"].item() == 0.0
    losses["loss"].backward()
    assert any(parameter.grad is not None for parameter in model.joint_head.parameters())


def test_compact_post_wavlm_head_is_smaller_and_supports_two_layers():
    full = SpeechEmotionModel(MockWavLMEncoder(hidden_size=16, stride=4), dropout=0.0, use_noise_conditioning=False)
    compact = SpeechEmotionModel(
        MockWavLMEncoder(hidden_size=16, stride=4),
        emotion_layers=(6, 12),
        dropout=0.0,
        use_noise_conditioning=False,
        post_hidden_dim=128,
        fusion_hidden_dim=64,
        classifier_hidden_dim=64,
    )
    output = compact(torch.randn(2, 160), torch.ones(2, 160, dtype=torch.bool))
    full_parameters = sum(parameter.numel() for parameter in full.parameters() if parameter.requires_grad)
    compact_parameters = sum(parameter.numel() for parameter in compact.parameters() if parameter.requires_grad)
    assert output["joint_logits"].shape == (2, 4)
    assert output["layer_attention"].shape == (2, 2)
    assert compact_parameters < full_parameters
