from __future__ import annotations

import argparse
import json

import torch

from speech_branch.audio import prepare_waveform, load_wav
from speech_branch.dataset import JOINT_LABEL_NAMES, prepare_inference_waveform
from speech_branch.utils import load_config, resolve_device
from train import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict emotion for one noisy wav")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    if not any(key.startswith("joint_head.") for key in checkpoint.get("model_state", {})):
        raise ValueError("旧checkpoint不包含joint_head，无法执行四分类predict；请重新训练模型。")
    if any(key.startswith(("arousal_head.", "valence_head.")) for key in checkpoint.get("model_state", {})):
        raise ValueError("Checkpoint contains removed arousal/valence heads; please use a joint-only checkpoint.")
    config = checkpoint["config"] if args.config is None else load_config(args.config)
    device = resolve_device(config.get("device", "auto"))
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    if config.get("dataset", {}).get("name", "").lower() == "kemocon":
        waveform, mask, noise_class, sampled_snr = prepare_inference_waveform(config, args.audio, args.start_sec, args.duration_sec, sample_id=f"predict:{args.audio}:{args.start_sec}")
    else:
        sr = int(config["data"]["sample_rate"]); length = int(sr * float(config["data"]["clip_seconds"]))
        waveform, _ = load_wav(args.audio, sr); waveform, mask = prepare_waveform(waveform, length); noise_class, sampled_snr = -1, float("nan")
    with torch.no_grad():
        output = model(waveform.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
    j_prob = output["joint_logits"].softmax(-1).squeeze(0).cpu()
    direct = int(j_prob.argmax())
    snr_cfg = config.get("train", {}); mean, std = float(snr_cfg.get("snr_mean", 7.0)), float(snr_cfg.get("snr_std", 7.0))
    noise_names = list(config.get("noise", {}).get("classes", {}).keys()) or list(config.get("data", {}).get("noise_classes", []))
    snr_prediction = output.get("snr_prediction")
    layer_attention = output.get("layer_attention")
    result = {
        "joint_emotion": {"class": JOINT_LABEL_NAMES[direct], "class_id": direct, "probability": float(j_prob[direct])},
        "joint_probabilities": {JOINT_LABEL_NAMES[i]: float(j_prob[i]) for i in range(4)},
        "noise_class": noise_names[noise_class] if 0 <= noise_class < len(noise_names) else noise_class,
        "predicted_snr_db": None if snr_prediction is None or not config.get("noise", {}).get("enabled", True) else float(snr_prediction.item() * std + mean),
        "sampled_input_snr_db": sampled_snr,
        "wavlm_layer_weights": None if layer_attention is None else layer_attention.squeeze(0).cpu().tolist(),
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"Joint emotion:\n  class: {JOINT_LABEL_NAMES[direct]}\n  probability: {j_prob[direct]:.4f}")
    print("Joint probabilities:")
    for name, probability in result["joint_probabilities"].items(): print(f"  {name}: {probability:.4f}")
    snr_text = "disabled" if result["predicted_snr_db"] is None else f"{result['predicted_snr_db']:.2f} dB"
    layer_text = "disabled" if result["wavlm_layer_weights"] is None else result["wavlm_layer_weights"]
    print(f"Noise class: {result['noise_class']}\nPredicted SNR: {snr_text}\nWavLM layer weights: {layer_text}")


if __name__ == "__main__":
    main()
