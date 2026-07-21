from __future__ import annotations

import argparse
import csv
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - exercised only in minimal environments
    tqdm = None
from torch.utils.data import DataLoader

from speech_branch.dataset import JOINT_LABEL_NAMES, SpeechDataset
from speech_branch.kemocon import DYAD_GROUP_FOLD_METHODS
from speech_branch.losses import compute_loss
from speech_branch.metrics import JOINT_LABELS, JOINT_LABEL_NAMES as METRIC_JOINT_NAMES, summarize_records, write_group_csv
from speech_branch.model import SpeechEmotionModel, Wav2Vec2Encoder, WavLMEncoder
from speech_branch.utils import load_config, resolve_device, save_json, seed_everything


def build_model(config: dict[str, Any], device: torch.device) -> SpeechEmotionModel:
    m = config["model"]
    encoder_type = str(m.get("encoder_type", "wavlm")).lower()
    encoder_cls = Wav2Vec2Encoder if encoder_type in {"wav2vec2", "wav2vec"} else WavLMEncoder
    encoder = encoder_cls(m["pretrained_name"], bool(m["freeze_encoder"]), int(m.get("unfreeze_top_n", 0)))
    model = SpeechEmotionModel(
        encoder=encoder,
        noise_layers=m.get("noise_layers", [1, 2, 3, 4]),
        emotion_layers=m.get("emotion_layers", [3, 6, 9, 12]),
        dropout=float(m.get("dropout", 0.1)),
        noise_condition_dim=int(m.get("noise_condition_dim", 128)),
        post_hidden_dim=int(m.get("post_hidden_dim", 256)),
        fusion_hidden_dim=int(m.get("fusion_hidden_dim", 128)),
        classifier_hidden_dim=int(m.get("classifier_hidden_dim", 128)),
        joint_num_classes=int(m.get("joint_num_classes", 4)),
        num_noise_classes=int(m.get("noise_classes", 5)),
        use_post_wavlm_modules=bool(m.get("use_post_wavlm_modules", True)),
        use_noise_conditioning=bool(m.get("use_noise_conditioning", True)),
        condition_ablation=str(m.get("condition_ablation", "normal")),
    )
    return model.to(device)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    # Keep bookkeeping metadata on CPU. Moving it to CUDA and then calling
    # .cpu().item() once per sample creates an unnecessary synchronization.
    model_tensor_keys = {"waveform", "attention_mask", "joint_label", "arousal", "valence", "noise_class", "snr_db"}
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) and key in model_tensor_keys else value
        for key, value in batch.items()
    }


def _data_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("dataset", {}).get("name", "").lower() == "kemocon":
        output = dict(config.get("data", {}))
        manifest_dir = Path(config.get("manifest", {}).get("output_dir", "data/kemocon/manifests"))
        output.update({"train_csv": str(manifest_dir / "train.csv"), "valid_csv": str(manifest_dir / "val.csv"), "test_csv": str(manifest_dir / "test.csv")})
        output.setdefault("batch_size", 4)
        output.setdefault("num_workers", 0)
        return output
    return config["data"]


def _joint_class_weights(values) -> tuple[list[int], list[float]]:
    counts = values.astype(int).value_counts().reindex(JOINT_LABELS, fill_value=0).to_numpy(dtype=int)
    if (counts == 0).any():
        missing = [JOINT_LABEL_NAMES[i] for i, count in enumerate(counts) if count == 0]
        raise ValueError(
            "Training manifest has no samples for joint class(es) "
            f"{missing}; cannot compute finite balanced weights. Please change the data split."
        )
    total = int(counts.sum())
    weights = (total / (4.0 * counts.astype(float))).tolist()
    return counts.tolist(), weights


def _assert_split_isolation(
    train_set: SpeechDataset,
    valid_set: SpeechDataset,
    test_set: SpeechDataset | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Audit sample, debate, and participant isolation before model creation."""
    datasets = {"train": train_set, "val": valid_set}
    if test_set is not None:
        datasets["test"] = test_set
    if config.get("dataset", {}).get("name", "").lower() != "kemocon":
        return {
            "method": "legacy_csv",
            "samples": {name: len(dataset) for name, dataset in datasets.items()},
            "note": "speaker/session isolation requires K-EmoCon manifest metadata",
        }

    def values(dataset: SpeechDataset, column: str) -> set[str]:
        if column not in dataset.table:
            return set()
        return set(dataset.table[column].astype(str))

    sample_sets = {name: values(dataset, "sample_id") for name, dataset in datasets.items()}
    debate_sets = {name: values(dataset, "debate_id") for name, dataset in datasets.items()}
    participant_sets = {
        name: values(dataset, "target_pid") | values(dataset, "partner_pid")
        for name, dataset in datasets.items()
    }
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    overlaps: dict[str, list[str]] = {}
    for left, right in pairs:
        if left not in datasets or right not in datasets:
            continue
        overlaps[f"{left}_{right}_samples"] = sorted(sample_sets[left] & sample_sets[right])
        overlaps[f"{left}_{right}_debates"] = sorted(debate_sets[left] & debate_sets[right])
        overlaps[f"{left}_{right}_participants"] = sorted(participant_sets[left] & participant_sets[right])
    if any(overlaps[key] for key in overlaps if key.endswith("_samples")):
        raise RuntimeError(f"sample_id leakage detected before training: {overlaps}")

    split_method = str(config.get("split", {}).get("method", "")).lower()
    segment_methods = {"stratified_ratio", "sample_ratio", "segment_ratio", "sample_stratified"}
    if split_method not in segment_methods and any(
        overlaps[key] for key in overlaps if key.endswith(("_debates", "_participants"))
    ):
        raise RuntimeError(f"Speaker/session leakage detected before training: {overlaps}")

    distributions = {
        name: dataset.table["joint_label"].astype(int).value_counts().reindex(JOINT_LABELS, fill_value=0).astype(int).to_dict()
        for name, dataset in datasets.items()
    }
    if split_method in DYAD_GROUP_FOLD_METHODS:
        if test_set is None:
            raise FileNotFoundError("Fixed five-fold training requires a test.csv manifest")
        missing = {
            name: [int(label) for label, count in counts.items() if int(count) == 0]
            for name, counts in distributions.items()
        }
        missing = {name: labels for name, labels in missing.items() if labels}
        if missing:
            raise ValueError(f"Fixed five-fold train/val/test manifests must contain all four classes; missing={missing}")
        expected_fold_counts = {"train": 3, "val": 1, "test": 1}
        actual_fold_counts = {
            name: int(dataset.table["fold"].nunique()) if "fold" in dataset.table else 0
            for name, dataset in datasets.items()
        }
        if actual_fold_counts != expected_fold_counts:
            raise ValueError(
                "Fixed five-fold rotation must use 3 train folds, 1 validation fold, and 1 test fold; "
                f"found {actual_fold_counts}"
            )

    return {
        "method": split_method,
        "samples": {name: len(dataset) for name, dataset in datasets.items()},
        "debates": {name: sorted(values(dataset, "debate_id")) for name, dataset in datasets.items()},
        "participants": {name: sorted(participant_sets[name]) for name in datasets},
        "joint_distribution": distributions,
        "overlaps": overlaps,
    }


def _loss_summary(config: dict[str, Any]) -> dict[str, Any]:
    result = dict(config.get("train", {}))
    result.update(config.get("loss", {}))
    return result


def _output_tag(value: str, fallback: str) -> str:
    value = str(value or fallback).strip().lower()
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in value)
    return safe.strip("_") or fallback


def resolve_output_dir(config: dict[str, Any]) -> Path:
    """Resolve a collision-resistant output directory from the experiment config."""
    train_cfg = config.get("train", {})
    if not bool(train_cfg.get("auto_output_dir", True)):
        return Path(train_cfg.get("output_dir") or train_cfg.get("output_root", "checkpoints"))

    model_cfg = config.get("model", {})
    encoder_type = str(model_cfg.get("encoder_type", "")).lower()
    pretrained_name = str(model_cfg.get("pretrained_name", "")).lower()
    if encoder_type in {"wav2vec", "wav2vec2"} or "wav2vec" in pretrained_name:
        model_tag = "wav2vec2"
    elif "wavlm" in pretrained_name or encoder_type == "wavlm":
        model_tag = "wavlm"
    else:
        model_tag = _output_tag(encoder_type or pretrained_name.split("/")[-1], "model")

    split_method = str(config.get("split", {}).get("method", "group_kfold")).lower()
    if split_method in {"stratified_ratio", "sample_ratio", "segment_ratio", "sample_stratified"}:
        split_tag = "segment"
    elif split_method in {"group_ratio", "ratio", "group_holdout"}:
        split_tag = "group"
    else:
        split_tag = "kfold"

    post_tag = "full" if bool(model_cfg.get("use_post_wavlm_modules", True)) else "simple"
    noise_tag = "noisy" if bool(config.get("noise", {}).get("enabled", False)) else "clean"
    experiment_tag = _output_tag(train_cfg.get("experiment_tag", ""), "")
    root = Path(train_cfg.get("output_root", "checkpoints"))
    tag = f"_{experiment_tag}" if experiment_tag else ""
    return root / f"kemocon_{model_tag}_{split_tag}_{post_tag}{tag}_{noise_tag}"


SELECTION_METRICS = {
    "val_joint_loss": ("joint_loss", True),
    "val_joint_accuracy": ("joint_accuracy", False),
    "val_joint_macro_f1": ("joint_macro_f1", False),
    "val_joint_uar": ("joint_uar", False),
}


def _selection_spec(selection_metric: str) -> tuple[str, bool]:
    """Return the validation metric key and whether lower is better."""
    try:
        return SELECTION_METRICS[selection_metric]
    except KeyError as exc:
        supported = ", ".join(SELECTION_METRICS)
        raise ValueError(f"Unsupported checkpoint.selection_metric={selection_metric!r}; supported: {supported}") from exc


def _sample_value(batch: dict[str, Any], key: str, index: int, default: Any = "") -> Any:
    value = batch.get(key, default)
    if torch.is_tensor(value):
        item = value[index].detach().cpu().item()
        return item
    if isinstance(value, (list, tuple)):
        return value[index]
    return value


def run_epoch(model: torch.nn.Module, loader: DataLoader, config: dict[str, Any], device: torch.device, optimizer=None, scaler=None, return_records: bool = False, progress_desc: str | None = None) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    records: list[dict[str, Any]] = []
    noise_names = list(config.get("noise", {}).get("classes", {}).keys()) or list(config.get("data", {}).get("noise_classes", []))
    iterator = tqdm(loader, desc=progress_desc, leave=False, dynamic_ncols=True) if tqdm is not None and progress_desc else loader
    for batch in iterator:
        batch = _move_batch(batch, device)
        with torch.set_grad_enabled(training):
            use_amp = device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(batch["waveform"], batch["attention_mask"])
                losses = compute_loss(outputs, batch, config)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(losses["loss"]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("train", {}).get("grad_clip", 1.0)))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.get("train", {}).get("grad_clip", 1.0)))
                    optimizer.step()
        with torch.no_grad():
            # Transfer batch outputs once. Repeated .cpu()/.item() calls inside
            # the per-sample loop force the CUDA stream to synchronize dozens
            # of times per batch.
            direct_pred = outputs["joint_logits"].argmax(-1).detach().cpu().tolist()
            probs = outputs["joint_logits"].softmax(-1).detach().cpu().tolist()
            noise_logits = outputs.get("noise_logits")
            snr_prediction = outputs.get("snr_prediction")
            layer_attention = outputs.get("layer_attention")
            has_noise_targets = noise_logits is not None and bool(torch.all(batch["noise_class"] >= 0))
            has_snr_targets = snr_prediction is not None and bool(torch.isfinite(batch["snr_db"]).all())
            noise_predictions = None if not has_noise_targets else noise_logits.argmax(-1).detach().cpu().tolist()
            snr_predictions = None if not has_snr_targets else snr_prediction.detach().squeeze(-1).cpu().tolist()
            layer_attention_values = None if layer_attention is None else layer_attention.detach().cpu().tolist()
            joint_target = batch.get("joint_label", 2 * batch["arousal"] + batch["valence"])
            joint_targets = joint_target.detach().cpu().tolist()
            noise_target_values = batch["noise_class"].detach().cpu().tolist()
            snr_target_values = batch["snr_db"].detach().cpu().tolist()
            noise_targets = noise_target_values if has_noise_targets else None
            snr_targets = snr_target_values if has_snr_targets else None
            loss_values = {key: float(losses[key].detach().cpu()) for key in ("loss", "joint", "noise", "snr")}
            for i in range(len(joint_targets)):
                true_joint = int(joint_targets[i])
                row: dict[str, Any] = {
                    "loss": loss_values["loss"],
                    "joint_loss": loss_values["joint"],
                    "noise_loss": loss_values["noise"],
                    "snr_loss": loss_values["snr"],
                    "joint_target": true_joint, "joint_prediction": int(direct_pred[i]),
                    "joint_prob_lalv": float(probs[i][0]), "joint_prob_lahv": float(probs[i][1]),
                    "joint_prob_halv": float(probs[i][2]), "joint_prob_hahv": float(probs[i][3]),
                    "sample_id": str(_sample_value(batch, "sample_id", i, "")),
                    "debate_id": str(_sample_value(batch, "debate_id", i, "")),
                    "target_pid": str(_sample_value(batch, "target_pid", i, "")),
                    "start_sec": _sample_value(batch, "start_sec", i, ""),
                    "noise_class": noise_names[int(noise_target_values[i])] if noise_names and 0 <= int(noise_target_values[i]) < len(noise_names) else str(_sample_value(batch, "noise_class_name", i, noise_target_values[i])),
                    "snr_db": float(snr_target_values[i]),
                    "target_speech_ratio": _sample_value(batch, "target_speech_ratio", i, ""),
                    "partner_speech_ratio": _sample_value(batch, "partner_speech_ratio", i, ""),
                }
                if noise_targets is not None:
                    row.update({
                        "noise_class_target": int(noise_targets[i]),
                        "noise_class_prediction": int(noise_predictions[i]),
                    })
                if snr_targets is not None:
                    row.update({
                        "snr_target": float(snr_targets[i]),
                        "snr_prediction": float(snr_predictions[i]),
                    })
                if layer_attention is not None:
                    for layer, weight in zip((3, 6, 9, 12), layer_attention_values[i]):
                        row[f"layer_weight_{layer}"] = float(weight)
                records.append(row)
        if tqdm is not None and progress_desc and hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{loss_values['loss']:.4f}", joint=f"{loss_values['joint']:.4f}")
    metrics = summarize_records(records, float(_loss_summary(config).get("snr_mean", 7.0)), float(_loss_summary(config).get("snr_std", 7.0)))
    if return_records:
        metrics["records"] = records
    return metrics


PREDICTION_COLUMNS = [
    "sample_id", "debate_id", "target_pid", "start_sec", "joint_true", "joint_true_name", "joint_pred", "joint_pred_name",
    "joint_prob_lalv", "joint_prob_lahv", "joint_prob_halv", "joint_prob_hahv",
    "noise_class", "snr_db", "noise_pred", "snr_pred_db", "layer_weight_3", "layer_weight_6", "layer_weight_9", "layer_weight_12", "target_speech_ratio", "partner_speech_ratio",
]


def prediction_rows(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    snr_cfg = _loss_summary(config)
    mean, std = float(snr_cfg.get("snr_mean", 7.0)), float(snr_cfg.get("snr_std", 7.0))
    noise_names = list(config.get("noise", {}).get("classes", {}).keys()) or list(config.get("data", {}).get("noise_classes", []))
    rows = []
    for r in records:
        direct = int(r["joint_prediction"])
        row = {
            "sample_id": r.get("sample_id", ""), "debate_id": r.get("debate_id", ""), "target_pid": r.get("target_pid", ""), "start_sec": r.get("start_sec", ""),
            "joint_true": r["joint_target"], "joint_true_name": JOINT_LABEL_NAMES[r["joint_target"]], "joint_pred": direct, "joint_pred_name": JOINT_LABEL_NAMES[direct],
            "joint_prob_lalv": r["joint_prob_lalv"], "joint_prob_lahv": r["joint_prob_lahv"], "joint_prob_halv": r["joint_prob_halv"], "joint_prob_hahv": r["joint_prob_hahv"],
            "noise_class": r.get("noise_class", ""), "snr_db": r.get("snr_db", ""),
            "noise_pred": noise_names[r["noise_class_prediction"]] if r.get("noise_class_prediction", -1) >= 0 and r["noise_class_prediction"] < len(noise_names) else "",
            "snr_pred_db": r["snr_prediction"] * std + mean if "snr_prediction" in r else "",
            "target_speech_ratio": r.get("target_speech_ratio", ""), "partner_speech_ratio": r.get("partner_speech_ratio", ""),
        }
        row.update({f"layer_weight_{layer}": r.get(f"layer_weight_{layer}", "") for layer in (3, 6, 9, 12)})
        rows.append(row)
    return rows


def _write_predictions(path: Path, records: list[dict[str, Any]], config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = prediction_rows(records, config)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_confusion(path: Path, matrix: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *[METRIC_JOINT_NAMES[i] for i in JOINT_LABELS]])
        for index, row in enumerate(matrix):
            writer.writerow([METRIC_JOINT_NAMES[index], *row])


def _write_group_metrics(output_dir: Path, split: str, metrics: dict[str, Any], config: dict[str, Any]) -> None:
    joint_by_snr = list(metrics.get("joint_by_snr", []))
    joint_by_noise = list(metrics.get("joint_by_noise", []))
    snr_values = [str(float(x)) for x in config.get("noise", {}).get("snr_values", [-5, 0, 5, 10, 15])]
    existing = {str(row["snr_db"]): row for row in joint_by_snr}
    joint_by_snr = [existing.get(snr, {"snr_db": snr, "sample_count": 0, "joint_accuracy": 0.0, "joint_macro_f1": 0.0, "joint_uar": 0.0}) for snr in snr_values]
    write_group_csv(output_dir / "predictions" / f"{split}_joint_by_snr.csv", joint_by_snr, ["snr_db", "sample_count", "joint_accuracy", "joint_macro_f1", "joint_uar"])
    noise_names = list(config.get("noise", {}).get("classes", {}).keys())
    existing_noise = {str(row["noise_class"]): row for row in joint_by_noise}
    noise_rows = []
    for index, name in enumerate(noise_names):
        row = existing_noise.get(str(index), {"sample_count": 0, "joint_accuracy": 0.0, "joint_macro_f1": 0.0, "joint_uar": 0.0})
        row = dict(row); row["noise_class"] = name; noise_rows.append(row)
    write_group_csv(output_dir / "predictions" / f"{split}_joint_by_noise.csv", noise_rows, ["noise_class", "sample_count", "joint_accuracy", "joint_macro_f1", "joint_uar"])


def _logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("speech_branch.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream); logger.addHandler(file_handler)
    return logger


def _console_metrics(metrics: dict[str, Any]) -> str:
    """Keep console output compact; detailed matrices and group metrics stay in files."""
    return (
        f"loss={float(metrics.get('loss', 0.0)):.4f} "
        f"J-Acc={float(metrics.get('joint_accuracy', 0.0)):.4f} "
        f"J-F1={float(metrics.get('joint_macro_f1', 0.0)):.4f} "
        f"J-UAR={float(metrics.get('joint_uar', 0.0)):.4f}"
    )


def _load_checkpoint(model, optimizer, scheduler, checkpoint_path: str | Path, device: torch.device, config: dict[str, Any]) -> tuple[int, float, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint.get("state_dict"))
    if state is None:
        raise ValueError("Checkpoint does not contain model_state")
    removed_binary = [key for key in state if key.startswith(("arousal_head.", "valence_head."))]
    if removed_binary:
        raise ValueError("Checkpoint contains removed arousal/valence heads; it is incompatible with the joint-only model. Please retrain.")
    missing_joint = not any(key.startswith("joint_head.") for key in state)
    allow_partial = bool(config.get("checkpoint", {}).get("allow_partial_load", False))
    if missing_joint and not allow_partial:
        raise ValueError("旧checkpoint不包含joint_head，无法完整恢复四分类训练。请重新训练，或显式设置 checkpoint.allow_partial_load=true。")
    result = model.load_state_dict(state, strict=not allow_partial)
    if allow_partial and (result.missing_keys or result.unexpected_keys):
        print(f"Partial checkpoint load; missing parameters: {result.missing_keys}; unexpected: {result.unexpected_keys}")
    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    selection_metric = config.get("checkpoint", {}).get("selection_metric", "val_joint_macro_f1")
    checkpoint_metric = checkpoint.get("selection_metric")
    _, minimize = _selection_spec(selection_metric)
    default_best = float("inf") if minimize else float("-inf")
    if checkpoint_metric is not None and checkpoint_metric != selection_metric:
        print(f"Checkpoint selection_metric={checkpoint_metric} differs from current {selection_metric}; resetting best-model baseline.")
        best_metric = default_best
    else:
        best_metric = float(checkpoint.get("best_metric", default_best))
    return int(checkpoint.get("epoch", -1)) + 1, best_metric, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train noise-condition-aware speech emotion model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--ablation", choices=("A", "B", "C"), help="Run a predefined module ablation: A=full joint-only, B=full+auxiliary, C=post modules without noise conditioning/FiLM")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.ablation:
        train_cfg = config.setdefault("train", {})
        loss_cfg = config.setdefault("loss", {})
        model_cfg = config.setdefault("model", {})
        train_cfg["experiment_tag"] = f"ablation_{args.ablation.lower()}"
        model_cfg["condition_ablation"] = "normal"
        if args.ablation == "A":
            train_cfg["lambda_noise"] = loss_cfg["lambda_noise"] = 0.0
            train_cfg["lambda_snr"] = loss_cfg["lambda_snr"] = 0.0
            model_cfg["use_noise_conditioning"] = True
        elif args.ablation == "B":
            train_cfg["lambda_noise"] = loss_cfg["lambda_noise"] = 0.05
            train_cfg["lambda_snr"] = loss_cfg["lambda_snr"] = 0.02
            model_cfg["use_noise_conditioning"] = True
        else:  # C
            train_cfg["lambda_noise"] = loss_cfg["lambda_noise"] = 0.0
            train_cfg["lambda_snr"] = loss_cfg["lambda_snr"] = 0.0
            model_cfg["use_noise_conditioning"] = False
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "auto"))
    data_cfg = _data_config(config)
    train_set = SpeechDataset(data_cfg["train_csv"], config, "train")
    valid_set = SpeechDataset(data_cfg["valid_csv"], config, "valid")
    test_set = SpeechDataset(data_cfg["test_csv"], config, "test") if Path(data_cfg["test_csv"]).exists() else None
    split_audit = _assert_split_isolation(train_set, valid_set, test_set, config)
    num_workers = int(data_cfg.get("num_workers", 0))
    loader_options: dict[str, Any] = {
        "batch_size": int(data_cfg["batch_size"]),
        "num_workers": num_workers,
        "pin_memory": bool(data_cfg.get("pin_memory", device.type == "cuda")),
    }
    if num_workers > 0:
        loader_options["persistent_workers"] = bool(data_cfg.get("persistent_workers", True))
        loader_options["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_options)
    test_loader = DataLoader(test_set, shuffle=False, **loader_options) if test_set is not None else None

    if config.get("dataset", {}).get("name", "").lower() == "kemocon":
        loss_cfg = config.setdefault("loss", {})
        if bool(loss_cfg.get("use_joint_class_weights", True)):
            counts, weights = _joint_class_weights(train_set.table["joint_label"] if "joint_label" in train_set.table else 2 * train_set.table["arousal"] + train_set.table["valence"])
            loss_cfg["joint_class_weights"] = weights
        else:
            counts = train_set.table.assign(_joint=2 * train_set.table["arousal"] + train_set.table["valence"])["_joint"].value_counts().reindex(JOINT_LABELS, fill_value=0).tolist()
            weights = None
    else:
        counts, weights = [], config.get("loss", {}).get("joint_class_weights")
    output_dir = resolve_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.setdefault("train", {})["resolved_output_dir"] = str(output_dir)
    logger = _logger(output_dir)
    logger.info("output_dir=%s", output_dir)
    with (output_dir / "config_used.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    save_json(output_dir / "environment.json", {"config": config, "device": str(device), "joint_class_counts": counts, "joint_class_weights": weights, "split_audit": split_audit})
    logger.info("joint_label_mapping=%s", JOINT_LABEL_NAMES)
    logger.info("joint_class_counts=%s joint_class_weights=%s", counts, weights)
    logger.info("split_audit=%s", split_audit)

    model = build_model(config, device)
    train_cfg = config["train"]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    new_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.") and p.requires_grad]
    groups = ([{"params": encoder_params, "lr": float(train_cfg.get("lr_encoder", 1e-5))}] if encoder_params else []) + [{"params": new_params, "lr": float(train_cfg.get("lr_new", 1e-4))}]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg.get("epochs", 1)))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    selection_metric = config.get("checkpoint", {}).get("selection_metric", "val_joint_macro_f1")
    selection_key, minimize = _selection_spec(selection_metric)
    early_stopping_patience = int(train_cfg.get("early_stopping_patience", 0))
    early_stopping_min_delta = float(train_cfg.get("early_stopping_min_delta", 0.0))
    if early_stopping_patience < 0:
        raise ValueError("train.early_stopping_patience must be non-negative")
    if early_stopping_min_delta < 0:
        raise ValueError("train.early_stopping_min_delta must be non-negative")
    start_epoch, best_score = 0, float("inf") if minimize else float("-inf")
    resume = train_cfg.get("resume")
    if resume:
        start_epoch, best_score, _ = _load_checkpoint(model, optimizer, scheduler, resume, device, config)
    metrics_path = output_dir / "metrics.csv"
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(output_dir / "tensorboard"))
    except ImportError:
        logger.warning("TensorBoard is unavailable; continuing without SummaryWriter")
    fieldnames = None
    epochs_without_improvement = 0
    for epoch in range(start_epoch, int(train_cfg.get("epochs", 1))):
        train_set.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, config, device, optimizer, scaler, return_records=True, progress_desc=f"Epoch {epoch + 1}/{int(train_cfg.get('epochs', 1))} Train")
        valid_metrics = run_epoch(model, valid_loader, config, device, return_records=True, progress_desc=f"Epoch {epoch + 1}/{int(train_cfg.get('epochs', 1))} Val")
        train_records, valid_records = train_metrics.pop("records"), valid_metrics.pop("records")
        scheduler.step()
        selection_value = float(valid_metrics[selection_key])
        score = selection_value
        logger.info(
            "Epoch %02d/%02d | Train: %s | Val: %s | "
            "selection_%s=%.4f",
            epoch + 1,
            int(train_cfg.get("epochs", 1)),
            _console_metrics(train_metrics),
            _console_metrics(valid_metrics),
            selection_metric,
            selection_value,
        )
        row = {"epoch": epoch + 1, "selection_metric": selection_metric, "selection_score": selection_value}
        row.update({f"train_{k}": v for k, v in train_metrics.items() if isinstance(v, (int, float))})
        row.update({f"val_{k}": v for k, v in valid_metrics.items() if isinstance(v, (int, float))})
        if fieldnames is None:
            fieldnames = list(row.keys())
            with metrics_path.open("w", newline="", encoding="utf-8") as handle: csv.DictWriter(handle, fieldnames=fieldnames).writeheader()
        with metrics_path.open("a", newline="", encoding="utf-8") as handle: csv.DictWriter(handle, fieldnames=fieldnames).writerow(row)
        if writer:
            for key in ("joint_loss", "joint_accuracy", "joint_macro_f1", "joint_uar"):
                metric_name = key[len("joint_"):] if key.startswith("joint_") else key
                writer.add_scalar("Loss/train_joint" if key == "joint_loss" else f"Joint/train_{metric_name}", train_metrics[key], epoch)
                if key == "joint_loss": writer.add_scalar("Loss/val_joint", valid_metrics[key], epoch)
                else: writer.add_scalar(f"Joint/val_{metric_name}", valid_metrics[key], epoch)
            writer.add_scalar(f"Selection/{selection_metric}", selection_value, epoch)
        output = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(), "epoch": epoch, "config": config, "best_metric": best_score, "joint_label_mapping": JOINT_LABEL_NAMES, "joint_class_weights": weights, "lambda_joint": float(_loss_summary(config).get("lambda_joint", 1.0)), "selection_metric": selection_metric, "selection_value": selection_value, "best_joint_loss": float(valid_metrics["joint_loss"]), "best_joint_macro_f1": float(valid_metrics["joint_macro_f1"])}
        torch.save(output, output_dir / "last.pt")
        _write_predictions(output_dir / "predictions" / f"val_predictions_epoch_{epoch + 1:03d}.csv", valid_records, config)
        _write_group_metrics(output_dir, "val", valid_metrics, config)
        if config.get("logging", {}).get("save_confusion_matrices", True): _write_confusion(output_dir / "confusion_matrices" / f"val_joint_epoch_{epoch + 1:03d}.csv", valid_metrics["joint_confusion_matrix"])
        is_better = (
            score < best_score - early_stopping_min_delta
            if minimize
            else score > best_score + early_stopping_min_delta
        )
        if is_better:
            best_score = score
            epochs_without_improvement = 0
            output["best_metric"] = best_score
            torch.save(output, output_dir / "best.pt")
            _write_predictions(output_dir / "predictions" / "val_predictions_best.csv", valid_records, config)
            if config.get("logging", {}).get("save_confusion_matrices", True): _write_confusion(output_dir / "confusion_matrices" / "val_joint_best.csv", valid_metrics["joint_confusion_matrix"])
        else:
            epochs_without_improvement += 1
        if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
            logger.info(
                "Early stopping at epoch %d: %s did not improve by at least %.6f for %d consecutive epoch(s).",
                epoch + 1,
                selection_metric,
                early_stopping_min_delta,
                early_stopping_patience,
            )
            break
    if writer: writer.close()
    if test_loader is not None:
        best_path = output_dir / "best.pt"
        if best_path.exists():
            best_epoch, _, _ = _load_checkpoint(model, None, None, best_path, device, config)
            logger.info("Loaded best checkpoint for test evaluation: epoch=%d metric=%s score=%.4f", best_epoch, selection_metric, best_score)
        test_metrics = run_epoch(model, test_loader, config, device, return_records=True, progress_desc="Test")
        test_records = test_metrics.pop("records")
        logger.info("Test (best checkpoint) | %s", _console_metrics(test_metrics))
        _write_predictions(output_dir / "predictions" / "test_predictions.csv", test_records, config)
        _write_group_metrics(output_dir, "test", test_metrics, config)
        if config.get("logging", {}).get("save_confusion_matrices", True): _write_confusion(output_dir / "confusion_matrices" / "test_joint.csv", test_metrics["joint_confusion_matrix"])


if __name__ == "__main__":
    main()
