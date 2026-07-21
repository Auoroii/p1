from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .kemocon import DYAD_GROUP_FOLD_METHODS, FIXED_DYAD_FOLD_METHODS, FOLD_NAMES, fixed_dyad_fold_mapping, fold_index
from .metrics import JOINT_LABELS, joint_metrics
from .utils import save_json


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "debate_id",
    "target_pid",
    "partner_pid",
    "joint_label",
    "fold",
}


def validate_fixed_fold_manifest(table: pd.DataFrame, config: dict[str, Any]) -> None:
    """Fail fast if a prepared manifest is not the fixed dyad five-fold split."""
    missing_columns = REQUIRED_MANIFEST_COLUMNS - set(table.columns)
    if missing_columns:
        raise ValueError(f"all.csv is missing required cross-validation columns: {sorted(missing_columns)}")
    if table.empty:
        raise ValueError("all.csv is empty")
    if table["sample_id"].astype(str).duplicated().any():
        duplicates = table.loc[table["sample_id"].astype(str).duplicated(), "sample_id"].astype(str).head(10).tolist()
        raise ValueError(f"all.csv contains duplicate sample_id values: {duplicates}")

    split_cfg = config.get("split", {})
    method = str(split_cfg.get("method", "")).lower()
    if method not in DYAD_GROUP_FOLD_METHODS:
        raise ValueError(
            f"Cross-validation requires a dyad-group five-fold method, got {method!r}. "
            "Regenerate manifests with the recommended config."
        )

    numeric_fold = pd.to_numeric(table["fold"], errors="coerce")
    if numeric_fold.isna().any() or not (numeric_fold == numeric_fold.astype(int)).all() or not numeric_fold.between(0, 4).all():
        raise ValueError("all.csv fold values must be integer indices 0-4")
    actual_pairs = table.assign(_fold=numeric_fold.astype(int)).groupby("debate_id")["_fold"].agg(list)
    errors: list[str] = []
    expected = (
        fixed_dyad_fold_mapping(sorted(table["debate_id"].astype(str).str.lower().unique()), split_cfg)
        if method in FIXED_DYAD_FOLD_METHODS
        else None
    )
    for debate, values in actual_pairs.items():
        unique = sorted(set(int(value) for value in values))
        debate_key = str(debate).lower()
        if len(unique) != 1:
            errors.append(f"{debate_key} appears in folds {unique}")
        elif expected is not None and unique[0] != expected[debate_key]:
            errors.append(f"{debate_key}: expected {expected[debate_key]}, found {unique[0]}")
    if errors:
        raise ValueError("all.csv does not match the expected debate mapping: " + "; ".join(errors[:10]))
    if set(numeric_fold.astype(int)) != set(range(5)):
        raise ValueError("all.csv must contain every fold 0-4 at least once")


def build_fold_tables(
    all_table: pd.DataFrame,
    test_fold: int | str,
    val_fold: int | str | None = None,
    require_all_joint_classes: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Materialize one 3-train/1-validation/1-test rotation from all.csv."""
    test_index = fold_index(test_fold, 5)
    val_index = fold_index((test_index + 1) % 5 if val_fold is None else val_fold, 5)
    if test_index == val_index:
        raise ValueError("Validation and test folds must differ")

    table = all_table.copy()
    table["fold"] = pd.to_numeric(table["fold"], errors="raise").astype(int)
    table["split"] = "train"
    table.loc[table["fold"] == val_index, "split"] = "val"
    table.loc[table["fold"] == test_index, "split"] = "test"
    tables = {
        "all": table.reset_index(drop=True),
        "train": table.loc[table["split"] == "train"].reset_index(drop=True),
        "val": table.loc[table["split"] == "val"].reset_index(drop=True),
        "test": table.loc[table["split"] == "test"].reset_index(drop=True),
    }
    if any(frame.empty for name, frame in tables.items() if name != "all"):
        raise ValueError(f"Fold rotation test={test_index}, val={val_index} produced an empty split")

    def participants(frame: pd.DataFrame) -> set[str]:
        return set(frame["target_pid"].astype(str)) | set(frame["partner_pid"].astype(str))

    debate_sets = {name: set(tables[name]["debate_id"].astype(str)) for name in ("train", "val", "test")}
    participant_sets = {name: participants(tables[name]) for name in ("train", "val", "test")}
    overlaps = {
        "train_val_debates": sorted(debate_sets["train"] & debate_sets["val"]),
        "train_test_debates": sorted(debate_sets["train"] & debate_sets["test"]),
        "val_test_debates": sorted(debate_sets["val"] & debate_sets["test"]),
        "train_val_participants": sorted(participant_sets["train"] & participant_sets["val"]),
        "train_test_participants": sorted(participant_sets["train"] & participant_sets["test"]),
        "val_test_participants": sorted(participant_sets["val"] & participant_sets["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Speaker/session leakage in fold rotation: {overlaps}")

    distributions = {
        name: tables[name]["joint_label"].astype(int).value_counts().reindex(JOINT_LABELS, fill_value=0).astype(int).to_dict()
        for name in ("train", "val", "test")
    }
    if require_all_joint_classes:
        missing = {
            name: [label for label, count in counts.items() if count == 0]
            for name, counts in distributions.items()
        }
        missing = {name: labels for name, labels in missing.items() if labels}
        if missing:
            raise ValueError(f"Every train/val/test split must contain all four classes; missing={missing}")

    summary = {
        "test_fold": FOLD_NAMES[test_index],
        "test_fold_index": test_index,
        "val_fold": FOLD_NAMES[val_index],
        "val_fold_index": val_index,
        "train_folds": [FOLD_NAMES[index] for index in range(5) if index not in {test_index, val_index}],
        "samples": {name: int(len(frame)) for name, frame in tables.items()},
        "debates": {name: sorted(debate_sets[name]) for name in ("train", "val", "test")},
        "participants": {name: sorted(participant_sets[name]) for name in ("train", "val", "test")},
        "overlaps": overlaps,
        "joint_distribution": distributions,
    }
    return tables, summary


def write_fold_manifests(
    all_table: pd.DataFrame,
    output_dir: str | Path,
    test_fold: int | str,
    val_fold: int | str | None = None,
    require_all_joint_classes: bool = True,
) -> dict[str, Any]:
    tables, summary = build_fold_tables(all_table, test_fold, val_fold, require_all_joint_classes)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    save_json(output / "split_summary.json", summary)
    return summary


def metrics_from_prediction_table(table: pd.DataFrame) -> dict[str, Any]:
    required = {"joint_true", "joint_pred"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
    values = joint_metrics(table["joint_true"].astype(int), table["joint_pred"].astype(int))
    return {
        "sample_count": int(len(table)),
        "joint_accuracy": float(values["accuracy"]),
        "joint_macro_f1": float(values["macro_f1"]),
        "joint_uar": float(values["uar"]),
        "joint_confusion_matrix": values["confusion_matrix"],
    }
