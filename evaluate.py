from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from speech_branch.dataset import JOINT_LABEL_NAMES, SpeechDataset
from speech_branch.utils import load_config, resolve_device
from train import _write_confusion, _write_group_metrics, _write_predictions, build_model, run_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a speech emotion checkpoint")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--condition-ablation", choices=("normal", "zero", "shuffle"), default="normal")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    config.setdefault("model", {})["condition_ablation"] = args.condition_ablation
    device = resolve_device(config.get("device", "auto"))
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint.get("model_state", {})
    if not any(key.startswith("joint_head.") for key in state):
        raise ValueError("旧checkpoint不包含joint_head，无法执行四分类evaluate；请使用包含joint_head的新checkpoint并重新训练。")
    if any(key.startswith(("arousal_head.", "valence_head.")) for key in state):
        raise ValueError("Checkpoint contains removed arousal/valence heads; please use a joint-only checkpoint.")
    model = build_model(config, device)
    model.load_state_dict(state, strict=True)
    dataset = SpeechDataset(args.csv, config, "test")
    data_cfg = config.get("data", {})
    loader = DataLoader(dataset, batch_size=int(data_cfg.get("batch_size", 4)), shuffle=False, num_workers=int(data_cfg.get("num_workers", 0)))
    metrics = run_epoch(model, loader, config, device, return_records=True)
    records = metrics.pop("records")
    print("Joint four-class:", {k: metrics[k] for k in ("joint_accuracy", "joint_macro_f1", "joint_uar")})
    for index, name in JOINT_LABEL_NAMES.items():
        recall = metrics["joint_confusion_matrix"][index][index] / max(sum(metrics["joint_confusion_matrix"][index]), 1)
        print(f"{name} recall: {recall:.6f}")
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_predictions(output_dir / "test_predictions.csv", records, config)
    _write_confusion(output_dir / "test_joint_confusion_matrix.csv", metrics["joint_confusion_matrix"])
    _write_group_metrics(output_dir, "test", metrics, config)
    shutil.copyfile(output_dir / "predictions" / "test_joint_by_snr.csv", output_dir / "test_joint_by_snr.csv")
    shutil.copyfile(output_dir / "predictions" / "test_joint_by_noise.csv", output_dir / "test_joint_by_noise.csv")


if __name__ == "__main__":
    main()
