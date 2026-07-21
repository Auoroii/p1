from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _additive_attention_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert a boolean attention mask to the additive form expected by MHA."""
    if mask.dtype == torch.bool:
        converted = torch.zeros(mask.shape, device=mask.device, dtype=dtype)
        return converted.masked_fill(mask, float("-inf"))
    return mask.to(dtype=dtype)


@contextmanager
def _compatible_mha_masks():
    """Make WavLM's bool padding mask and float relative-position mask agree.

    Some Transformers WavLM releases call PyTorch multi-head attention with a
    bool ``key_padding_mask`` and a float ``attn_mask``. Newer PyTorch versions
    warn about this combination and plan to reject it. Normalize only for the
    duration of the WavLM forward pass, preserving the original mask semantics.
    """
    original = F.multi_head_attention_forward

    def patched(*args, **kwargs):
        mutable_args = list(args)
        key_index, attention_index = 14, 16
        key_mask = kwargs.get("key_padding_mask", mutable_args[key_index] if len(mutable_args) > key_index else None)
        attention_mask = kwargs.get("attn_mask", mutable_args[attention_index] if len(mutable_args) > attention_index else None)
        if key_mask is not None and attention_mask is not None and key_mask.dtype != attention_mask.dtype:
            if key_mask.dtype == torch.bool:
                key_mask = _additive_attention_mask(key_mask, attention_mask.dtype)
            if attention_mask.dtype == torch.bool:
                attention_mask = _additive_attention_mask(attention_mask, key_mask.dtype)
            if "key_padding_mask" in kwargs:
                kwargs["key_padding_mask"] = key_mask
            elif len(mutable_args) > key_index:
                mutable_args[key_index] = key_mask
            if "attn_mask" in kwargs:
                kwargs["attn_mask"] = attention_mask
            elif len(mutable_args) > attention_index:
                mutable_args[attention_index] = attention_mask
        return original(*mutable_args, **kwargs)

    F.multi_head_attention_forward = patched
    try:
        yield
    finally:
        F.multi_head_attention_forward = original


class MockWavLMEncoder(nn.Module):
    """Small differentiable WavLM-shaped encoder used only by tests."""

    def __init__(self, hidden_size: int = 32, num_layers: int = 12, stride: int = 4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.stride = stride
        self.input_projection = nn.Conv1d(1, hidden_size, kernel_size=7, stride=stride, padding=3)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size), nn.GELU())
            for _ in range(num_layers)
        ])

    def forward(self, waveform: torch.Tensor, attention_mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        # waveform [B, L] -> features [B, T, D]
        x = self.input_projection(waveform.unsqueeze(1)).transpose(1, 2)
        hidden_states = [x]
        for layer in self.layers:
            x = x + layer(x)
            hidden_states.append(x)
        mask = F.max_pool1d(attention_mask.float().unsqueeze(1), self.stride, self.stride, ceil_mode=True).squeeze(1) > 0
        mask = mask[:, : x.shape[1]]
        if mask.shape[1] < x.shape[1]:
            mask = F.pad(mask, (0, x.shape[1] - mask.shape[1]), value=False)
        return hidden_states, mask


class WavLMEncoder(nn.Module):
    """Hugging Face WavLM wrapper. hidden_states[0] is the projected convolution output."""

    def __init__(self, model_name: str, freeze: bool = True, unfreeze_top_n: int = 0):
        super().__init__()
        from transformers import WavLMModel

        self.wavlm = WavLMModel.from_pretrained(model_name)
        self.hidden_size = int(self.wavlm.config.hidden_size)
        self.num_layers = int(self.wavlm.config.num_hidden_layers)
        if freeze:
            for parameter in self.wavlm.parameters():
                parameter.requires_grad = False
        if unfreeze_top_n > 0:
            layers = self.wavlm.encoder.layers
            for layer in layers[-unfreeze_top_n:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    def forward(self, waveform: torch.Tensor, attention_mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        with _compatible_mha_masks():
            result = self.wavlm(waveform, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hidden_states = list(result.hidden_states)
        # WavLM's internal attention mask is defined on feature frames, not samples.
        try:
            feature_mask = self.wavlm._get_feature_vector_attention_mask(hidden_states[-1].shape[1], attention_mask)
        except (AttributeError, TypeError):
            feature_mask = F.interpolate(attention_mask.float().unsqueeze(1), size=hidden_states[-1].shape[1], mode="nearest").squeeze(1) > 0
        return hidden_states, feature_mask.bool()


class Wav2Vec2Encoder(nn.Module):
    """Hugging Face wav2vec 2.0 wrapper with the same interface as WavLMEncoder."""

    def __init__(self, model_name: str, freeze: bool = True, unfreeze_top_n: int = 0):
        super().__init__()
        from transformers import Wav2Vec2Model

        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.hidden_size = int(self.wav2vec2.config.hidden_size)
        self.num_layers = int(self.wav2vec2.config.num_hidden_layers)
        if freeze:
            for parameter in self.wav2vec2.parameters():
                parameter.requires_grad = False
        if unfreeze_top_n > 0:
            layers = self.wav2vec2.encoder.layers
            for layer in layers[-unfreeze_top_n:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    def forward(self, waveform: torch.Tensor, attention_mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        result = self.wav2vec2(waveform, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        hidden_states = list(result.hidden_states)
        try:
            feature_mask = self.wav2vec2._get_feature_vector_attention_mask(hidden_states[-1].shape[1], attention_mask)
        except (AttributeError, TypeError):
            feature_mask = F.interpolate(attention_mask.float().unsqueeze(1), size=hidden_states[-1].shape[1], mode="nearest").squeeze(1) > 0
        return hidden_states, feature_mask.bool()


class NoiseConditioning(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.projections = nn.ModuleList([nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 256)) for _ in range(4)])
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.conv = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(256)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.LayerNorm(256), nn.Dropout(dropout), nn.Linear(256, output_dim))

    def forward(self, hidden: Sequence[torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
        # each selected hidden layer [B, T, D]; output condition [B, 128]
        projected = torch.stack([module(hidden[i]) for i, module in enumerate(self.projections)], dim=1)  # [B, 4, T, 256]
        weights = torch.softmax(self.layer_weights, dim=0)
        x = (projected * weights.view(1, 4, 1, 1)).sum(dim=1)  # [B, T, 256]
        residual = x
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout(F.gelu(x))
        x = self.norm(x + residual)
        m = mask.to(x.dtype).unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        mean = (x * m).sum(dim=1) / denom
        variance = ((x - mean.unsqueeze(1)).square() * m).sum(dim=1) / denom
        stats = torch.cat([mean, variance.clamp_min(1e-8).sqrt()], dim=-1)  # [B, 512]
        return self.mlp(stats)


class EmotionFeatureBlock(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, feature_dim)
        self.conv1 = nn.Conv1d(feature_dim, feature_dim, 3, padding=1)
        self.conv2 = nn.Conv1d(feature_dim, feature_dim, 3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B, T, D] -> emotion feature [B, T, 256]
        x = self.input_projection(self.input_norm(x))
        residual = x
        x = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        x = F.gelu(x)
        x = self.dropout(self.conv2(x.transpose(1, 2)).transpose(1, 2))
        x = F.gelu(x)
        return self.output_norm(x + residual)


class FiLMBlock(nn.Module):
    def __init__(self, condition_dim: int = 128, feature_dim: int = 256):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(condition_dim, feature_dim), nn.GELU(), nn.Linear(feature_dim, 2 * feature_dim))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.network(condition).chunk(2, dim=-1)
        return (1.0 + gamma.unsqueeze(1)) * features + beta.unsqueeze(1)


class TimeAttention(nn.Module):
    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(feature_dim, max(1, feature_dim // 2)), nn.Tanh(), nn.Linear(max(1, feature_dim // 2), 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x [B, T, 256], mask [B, T] -> pooled [B, 256], attention [B, T]
        logits = self.score(x).squeeze(-1).masked_fill(~mask.bool(), -1e4)
        attention = torch.softmax(logits, dim=-1) * mask.to(x.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return (x * attention.unsqueeze(-1)).sum(dim=1), attention


class SpeechEmotionModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        noise_layers: Sequence[int] = (1, 2, 3, 4),
        emotion_layers: Sequence[int] = (3, 6, 9, 12),
        dropout: float = 0.1,
        noise_condition_dim: int = 128,
        post_hidden_dim: int = 256,
        fusion_hidden_dim: int = 128,
        classifier_hidden_dim: int = 128,
        joint_num_classes: int = 4,
        num_noise_classes: int = 5,
        use_post_wavlm_modules: bool = True,
        use_noise_conditioning: bool = True,
        condition_ablation: str = "normal",
    ):
        super().__init__()
        if not emotion_layers:
            raise ValueError("emotion_layers must contain at least one layer index")
        if use_noise_conditioning and len(noise_layers) != 4:
            raise ValueError("noise_layers must contain four layer indices when noise conditioning is enabled")
        if min(post_hidden_dim, fusion_hidden_dim, classifier_hidden_dim) <= 0:
            raise ValueError("post_hidden_dim, fusion_hidden_dim, and classifier_hidden_dim must be positive")
        self.encoder = encoder
        self.noise_layers = tuple(noise_layers)
        self.emotion_layers = tuple(emotion_layers)
        self.use_post_wavlm_modules = bool(use_post_wavlm_modules)
        self.use_noise_conditioning = bool(use_noise_conditioning)
        self.condition_ablation = str(condition_ablation).lower()
        input_dim = int(encoder.hidden_size)
        if self.use_post_wavlm_modules:
            self.noise_conditioning = NoiseConditioning(input_dim, noise_condition_dim, dropout) if self.use_noise_conditioning else None
            self.emotion_blocks = nn.ModuleList([EmotionFeatureBlock(input_dim, post_hidden_dim, dropout) for _ in self.emotion_layers])
            self.film_blocks = nn.ModuleList([FiLMBlock(noise_condition_dim, post_hidden_dim) for _ in self.emotion_layers]) if self.use_noise_conditioning else None
            self.time_attention = nn.ModuleList([TimeAttention(post_hidden_dim) for _ in self.emotion_layers])
            self.fusion_wz = nn.Linear(post_hidden_dim, fusion_hidden_dim)
            self.fusion_wc = nn.Linear(noise_condition_dim, fusion_hidden_dim) if self.use_noise_conditioning else None
            self.fusion_v = nn.Linear(fusion_hidden_dim, 1)
            self.noise_head = nn.Sequential(nn.Linear(noise_condition_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, num_noise_classes)) if self.use_noise_conditioning else None
            self.snr_head = nn.Sequential(nn.Linear(noise_condition_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1)) if self.use_noise_conditioning else None
            classifier_input_dim = post_hidden_dim
        else:
            # In the ablation mode the classifier consumes a masked mean of the
            # final WavLM hidden state directly. The input projection is part
            # of the classifier head, so every other post-WavLM module is off.
            self.noise_conditioning = None
            self.emotion_blocks = None
            self.film_blocks = None
            self.time_attention = None
            self.fusion_wz = None
            self.fusion_wc = None
            self.fusion_v = None
            self.noise_head = None
            self.snr_head = None
            classifier_input_dim = input_dim
        self.joint_head = nn.Sequential(nn.Linear(classifier_input_dim, classifier_hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(classifier_hidden_dim, joint_num_classes))

    @staticmethod
    def _masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(x.dtype).unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, waveform: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        hidden_states, frame_mask = self.encoder(waveform, attention_mask)
        if not self.use_post_wavlm_modules:
            embedding = self._masked_mean_pool(hidden_states[-1], frame_mask)
            return {
                "joint_logits": self.joint_head(embedding),
                "noise_logits": None,
                "snr_prediction": None,
                "speech_embedding": embedding,
                "noise_condition": None,
                "layer_attention": None,
                "time_attentions": [],
            }

        required_layers = self.emotion_layers + (self.noise_layers if self.use_noise_conditioning else ())
        max_index = max(required_layers)
        if len(hidden_states) <= max_index:
            raise ValueError(f"Encoder returned {len(hidden_states)} hidden states but layer {max_index} was requested")
        noise_hidden = [hidden_states[i] for i in self.noise_layers] if self.use_noise_conditioning else []
        condition = self.noise_conditioning(noise_hidden, frame_mask) if self.use_noise_conditioning else None
        if condition is not None and not self.training:
            if self.condition_ablation == "zero":
                condition = torch.zeros_like(condition)
            elif self.condition_ablation == "shuffle" and condition.shape[0] > 1:
                condition = condition.roll(shifts=1, dims=0)
        pooled: list[torch.Tensor] = []
        time_attentions: list[torch.Tensor] = []
        for block_index, (layer_index, block, attention) in enumerate(zip(self.emotion_layers, self.emotion_blocks, self.time_attention)):
            feature = block(hidden_states[layer_index])
            modulated = self.film_blocks[block_index](feature, condition) if condition is not None else feature
            z, time_weight = attention(modulated, frame_mask)
            pooled.append(z)
            time_attentions.append(time_weight)
        z_layers = torch.stack(pooled, dim=1)  # [B, 4, 256]
        fusion_input = self.fusion_wz(z_layers)
        if condition is not None:
            fusion_input = fusion_input + self.fusion_wc(condition).unsqueeze(1)
        scores = self.fusion_v(torch.tanh(fusion_input)).squeeze(-1)
        layer_attention = torch.softmax(scores, dim=-1)  # [B, 4]
        embedding = (layer_attention.unsqueeze(-1) * z_layers).sum(dim=1)  # [B, 256]
        noise_logits = self.noise_head(condition) if self.noise_head is not None and condition is not None else None
        snr_prediction = self.snr_head(condition) if self.snr_head is not None and condition is not None else None
        return {
            "joint_logits": self.joint_head(embedding),
            "noise_logits": noise_logits,
            "snr_prediction": snr_prediction,
            "speech_embedding": embedding,
            "noise_condition": condition,
            "layer_attention": layer_attention,
            "time_attentions": time_attentions,
        }
