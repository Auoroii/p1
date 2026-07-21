from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, mean_absolute_error
from .labels import JOINT_LABEL_NAMES


JOINT_LABELS = [0, 1, 2, 3]


def classification_metrics(targets: Iterable[int], predictions: Iterable[int], labels: list[int] | None = None) -> dict[str, float]:
    targets, predictions = list(targets), list(predictions)
    if not targets:
        return {"accuracy": 0.0, "macro_f1": 0.0, "uar": 0.0}
    kwargs = {"labels": labels} if labels is not None else {}
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0, **kwargs)),
        "uar": float(recall_score(targets, predictions, average="macro", zero_division=0, **kwargs)),
    }


def joint_metrics(targets: Iterable[int], predictions: Iterable[int]) -> dict[str, float | list[list[int]]]:
    targets, predictions = list(targets), list(predictions)
    values = classification_metrics(targets, predictions, labels=JOINT_LABELS)
    values["confusion_matrix"] = confusion_matrix(targets, predictions, labels=JOINT_LABELS).tolist() if targets else np.zeros((4, 4), dtype=int).tolist()
    return values


def _group_joint(records: list[dict], key: str) -> list[dict[str, float | int | str]]:
    groups: dict[str, list[dict]] = {}
    for row in records:
        groups.setdefault(str(row.get(key, "unknown")), []).append(row)
    result = []
    for group, rows in groups.items():
        values = joint_metrics([int(x["joint_target"]) for x in rows], [int(x["joint_prediction"]) for x in rows])
        result.append({"snr_db" if key == "snr_target" else "noise_class": group, "sample_count": len(rows), "joint_accuracy": values["accuracy"], "joint_macro_f1": values["macro_f1"], "joint_uar": values["uar"]})
    return result


def write_group_csv(path: str | Path, rows: list[dict], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_records(records: list[dict[str, float]], snr_mean: float, snr_std: float) -> dict[str, object]:
    def mean_key(key: str) -> float:
        return float(np.mean([float(row[key]) for row in records])) if records else 0.0

    result: dict[str, object] = {"loss": mean_key("loss")}
    for name in ("noise_class", "joint"):
        target_key, prediction_key = f"{name}_target", f"{name}_prediction"
        if not records or target_key not in records[0]:
            continue
        target = [int(row[target_key]) for row in records]
        prediction = [int(row[prediction_key]) for row in records]
        prefix = "noise" if name == "noise_class" else name
        labels = list(range(2 if name in {"arousal", "valence"} else (5 if name == "noise_class" else 4)))
        result.update({f"{prefix}_{key}": value for key, value in classification_metrics(target, prediction, labels=labels).items()})
        result[f"{prefix}_confusion_matrix"] = confusion_matrix(target, prediction, labels=labels).tolist() if records else []
    for loss_name in ("joint_loss", "noise_loss", "snr_loss"):
        if records and loss_name in records[0]:
            result[loss_name] = mean_key(loss_name)
    if records and "joint_prediction" in records[0]:
        result["joint_by_snr"] = _group_joint(records, "snr_target")
        result["joint_by_noise"] = _group_joint(records, "noise_class_target")
    if records and "snr_prediction" in records[0] and "snr_target" in records[0]:
        predicted_snr = [row["snr_prediction"] * snr_std + snr_mean for row in records]
        target_snr = [row["snr_target"] for row in records]
        result["snr_mae_db"] = float(mean_absolute_error(target_snr, predicted_snr))
    return result
