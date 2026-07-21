from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _loss_cfg(config: dict[str, Any]) -> dict[str, Any]:
    """Read the new loss section while keeping the original train fields valid."""
    result = dict(config.get("train", {}))
    result.update(config.get("loss", {}))
    return result


def _weights(value: Any, device: torch.device) -> torch.Tensor | None:
    if value is None:
        return None
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def _focal_cross_entropy(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """Class-weighted focal CE with p_t taken before class weighting."""
    log_probability = F.log_softmax(logits, dim=-1)
    log_pt = log_probability.gather(1, target.long().unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    loss = -((1.0 - pt).pow(gamma) * log_pt)
    if weight is not None:
        loss = loss * weight.gather(0, target.long())
    return loss.mean()


def compute_loss(outputs: dict[str, torch.Tensor | None], batch: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, torch.Tensor]:
    cfg = _loss_cfg(config)
    device = outputs["joint_logits"].device

    if "joint_logits" not in outputs:
        raise ValueError("Model output does not contain joint_logits; a four-class checkpoint/model is required")
    if "joint_label" in batch:
        joint_target = batch["joint_label"].to(device).long()
    else:
        joint_target = (2 * batch["arousal"].to(device).long() + batch["valence"].to(device).long())
    joint_weights = _weights(cfg.get("joint_class_weights"), device)
    if str(cfg.get("joint_loss_type", "focal")).lower() == "focal":
        joint = _focal_cross_entropy(outputs["joint_logits"], joint_target, joint_weights, float(cfg.get("joint_focal_gamma", 2.0)))
    else:
        joint = F.cross_entropy(outputs["joint_logits"], joint_target, weight=joint_weights)
    lambda_joint = float(cfg.get("lambda_joint", 1.0))
    lambda_noise = float(cfg.get("lambda_noise", 0.05))
    lambda_snr = float(cfg.get("lambda_snr", 0.02))
    noise_logits = outputs.get("noise_logits")
    noise_target = batch.get("noise_class")
    if noise_logits is None or lambda_noise == 0.0 or noise_target is None or not bool(torch.all(noise_target >= 0)):
        noise = joint.new_zeros(())
    else:
        noise = F.cross_entropy(noise_logits, noise_target.to(device))

    snr_prediction = outputs.get("snr_prediction")
    snr_target_value = batch.get("snr_db")
    if snr_prediction is None or lambda_snr == 0.0 or snr_target_value is None or not bool(torch.isfinite(snr_target_value).all()):
        snr = joint.new_zeros(())
    else:
        mean = float(cfg.get("snr_mean", 7.0))
        std = float(cfg.get("snr_std", 7.0))
        snr_target = (snr_target_value.to(device) - mean) / max(std, 1e-8)
        snr = F.smooth_l1_loss(snr_prediction.squeeze(-1), snr_target)

    total = lambda_joint * joint + lambda_noise * noise + lambda_snr * snr

    return {
        "loss": total,
        "total_loss": total,
        "joint": joint,
        "joint_loss": joint,
        "noise": noise,
        "noise_loss": noise,
        "snr": snr,
        "snr_loss": snr,
    }
