from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from speech_branch.cross_validation import (
    metrics_from_prediction_table,
    validate_fixed_fold_manifest,
    write_fold_manifests,
)
from speech_branch.kemocon import FOLD_NAMES, fold_index, write_manifests
from speech_branch.labels import JOINT_LABEL_ORDER
from speech_branch.utils import load_config, save_json


ROOT = Path(__file__).resolve().parent
METRIC_COLUMNS = ("joint_accuracy", "joint_macro_f1", "joint_uar")


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _metric_stats(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for metric in METRIC_COLUMNS:
        values = rows[metric].astype(float).to_numpy()
        result[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1 if len(values) > 1 else 0)),
        }
    return result


def _config_fingerprint(config: dict[str, Any]) -> str:
    payload = yaml.safe_dump(config, allow_unicode=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_confusion(path: Path, matrix: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(matrix, index=JOINT_LABEL_ORDER, columns=JOINT_LABEL_ORDER)
    table.index.name = "true/pred"
    table.to_csv(path)


def _aggregate(
    output_root: Path,
    all_table: pd.DataFrame,
    seeds: list[int],
    folds: list[int],
) -> dict[str, Any]:
    fold_rows: list[dict[str, Any]] = []
    prediction_tables: dict[int, list[pd.DataFrame]] = {seed: [] for seed in seeds}
    speaker_rows: list[dict[str, Any]] = []

    for seed in seeds:
        for fold in folds:
            prediction_path = output_root / f"seed_{seed}" / f"fold_{FOLD_NAMES[fold]}" / "predictions" / "test_predictions.csv"
            if not prediction_path.exists():
                continue
            predictions = pd.read_csv(prediction_path)
            metrics = metrics_from_prediction_table(predictions)
            fold_rows.append({
                "seed": seed,
                "fold": FOLD_NAMES[fold],
                "fold_index": fold,
                "sample_count": metrics["sample_count"],
                "joint_accuracy": metrics["joint_accuracy"],
                "joint_macro_f1": metrics["joint_macro_f1"],
                "joint_uar": metrics["joint_uar"],
                "joint_confusion_matrix": json.dumps(metrics["joint_confusion_matrix"]),
            })
            tagged = predictions.copy()
            tagged.insert(0, "cv_fold", FOLD_NAMES[fold])
            tagged.insert(0, "cv_seed", seed)
            prediction_tables[seed].append(tagged)

            if "target_pid" in predictions:
                for speaker, speaker_table in predictions.groupby("target_pid", dropna=False):
                    speaker_metrics = metrics_from_prediction_table(speaker_table)
                    speaker_rows.append({
                        "seed": seed,
                        "fold": FOLD_NAMES[fold],
                        "target_pid": str(speaker),
                        "sample_count": speaker_metrics["sample_count"],
                        "joint_accuracy": speaker_metrics["joint_accuracy"],
                        "joint_macro_f1": speaker_metrics["joint_macro_f1"],
                        "joint_uar": speaker_metrics["joint_uar"],
                    })

    if not fold_rows:
        raise RuntimeError("No completed test_predictions.csv files were found; cannot aggregate cross-validation results")

    fold_frame = pd.DataFrame(fold_rows).sort_values(["seed", "fold_index"])
    fold_frame.to_csv(output_root / "fold_metrics.csv", index=False)
    if speaker_rows:
        pd.DataFrame(speaker_rows).sort_values(["seed", "target_pid"]).to_csv(output_root / "speaker_metrics.csv", index=False)

    expected_ids = set(all_table["sample_id"].astype(str))
    seed_rows: list[dict[str, Any]] = []
    complete_five_folds = set(folds) == set(range(5))
    for seed, parts in prediction_tables.items():
        if not parts:
            continue
        oof = pd.concat(parts, ignore_index=True)
        if oof["sample_id"].astype(str).duplicated().any():
            duplicates = oof.loc[oof["sample_id"].astype(str).duplicated(), "sample_id"].astype(str).head(10).tolist()
            raise RuntimeError(f"Seed {seed} has duplicate OOF sample_id values: {duplicates}")
        if complete_five_folds:
            actual_ids = set(oof["sample_id"].astype(str))
            missing, unexpected = sorted(expected_ids - actual_ids), sorted(actual_ids - expected_ids)
            if missing or unexpected:
                raise RuntimeError(
                    f"Seed {seed} OOF coverage mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}"
                )
            oof.to_csv(output_root / f"oof_predictions_seed_{seed}.csv", index=False)
            metrics = metrics_from_prediction_table(oof)
            seed_rows.append({
                "seed": seed,
                "sample_count": metrics["sample_count"],
                "joint_accuracy": metrics["joint_accuracy"],
                "joint_macro_f1": metrics["joint_macro_f1"],
                "joint_uar": metrics["joint_uar"],
                "joint_confusion_matrix": json.dumps(metrics["joint_confusion_matrix"]),
            })
            _write_confusion(output_root / f"oof_confusion_matrix_seed_{seed}.csv", metrics["joint_confusion_matrix"])

    seed_frame = pd.DataFrame(seed_rows)
    if not seed_frame.empty:
        seed_frame.to_csv(output_root / "seed_oof_metrics.csv", index=False)

    summary: dict[str, Any] = {
        "protocol": "fixed_dyad_group_5fold",
        "rotation": "test=A..E; validation=next fold; remaining three folds=train",
        "requested_seeds": seeds,
        "requested_folds": [FOLD_NAMES[index] for index in folds],
        "completed_fold_runs": int(len(fold_frame)),
        "fold_run_mean_std": _metric_stats(fold_frame),
        "complete_oof_seeds": seed_frame["seed"].astype(int).tolist() if not seed_frame.empty else [],
        "seed_oof_mean_std": _metric_stats(seed_frame) if not seed_frame.empty else None,
    }
    save_json(output_root / "cv_summary.json", summary)
    return summary


def main() -> None:
    # All project configs use repository-relative paths; make the CLI robust
    # when launched from an IDE or a different working directory.
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(
        description="Run fixed, speaker/session-independent five-fold K-EmoCon cross-validation"
    )
    parser.add_argument("--config", default="configs/kemocon_wavlm_dyad_cv.yaml")
    parser.add_argument("--prepare", action="store_true", help="Regenerate all.csv from the raw dataset before running folds")
    parser.add_argument("--folds", nargs="+", help="Subset of folds to run (A-E or 0-4); defaults to all five")
    parser.add_argument("--seeds", nargs="+", type=int, help="Override cross_validation.seeds")
    parser.add_argument("--ablation", choices=("A", "B", "C"), help="Forward a model ablation to train.py")
    parser.add_argument("--dry-run", action="store_true", help="Only materialize and validate fold manifests/configs")
    parser.add_argument("--force", action="store_true", help="Retrain even when test_predictions.csv already exists")
    args = parser.parse_args()

    config = load_config(_resolve(args.config))
    cv_cfg = config.get("cross_validation", {})
    seeds = args.seeds or [int(value) for value in cv_cfg.get("seeds", [42, 3407, 2026])]
    if not seeds:
        raise ValueError("At least one cross-validation seed is required")
    folds = sorted({fold_index(value, 5) for value in (args.folds or list(range(5)))})

    base_manifest_dir = _resolve(config.get("manifest", {}).get("output_dir", "data/kemocon/manifests"))
    if args.prepare:
        write_manifests(config)
    all_path = base_manifest_dir / "all.csv"
    if not all_path.exists():
        raise FileNotFoundError(f"Missing {all_path}. Run with --prepare or run prepare_kemocon.py first.")
    all_table = pd.read_csv(all_path)
    validate_fixed_fold_manifest(all_table, config)

    manifest_root = _resolve(cv_cfg.get("manifest_root", base_manifest_dir / "cv"))
    output_root = _resolve(cv_cfg.get("output_dir", "checkpoints/kemocon_wavlm_dyad_cv"))
    if args.ablation:
        output_root = output_root.parent / f"{output_root.name}_ablation_{args.ablation.lower()}"
    output_root.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        val_fold = (fold + int(cv_cfg.get("validation_offset", 1))) % 5
        manifest_dir = manifest_root / f"fold_{FOLD_NAMES[fold]}"
        split_summary = write_fold_manifests(
            all_table,
            manifest_dir,
            test_fold=fold,
            val_fold=val_fold,
            require_all_joint_classes=bool(config.get("split", {}).get("require_all_joint_classes", True)),
        )
        print(
            f"Fold {FOLD_NAMES[fold]}: train={split_summary['train_folds']} "
            f"val={split_summary['val_fold']} test={split_summary['test_fold']} samples={split_summary['samples']}"
        )

        for seed in seeds:
            run_output = output_root / f"seed_{seed}" / f"fold_{FOLD_NAMES[fold]}"
            run_output.mkdir(parents=True, exist_ok=True)
            run_config = copy.deepcopy(config)
            run_config["seed"] = int(seed)
            run_config.setdefault("split", {})["test_fold"] = FOLD_NAMES[fold]
            run_config["split"]["val_fold"] = FOLD_NAMES[val_fold]
            run_config.setdefault("manifest", {})["output_dir"] = str(manifest_dir)
            run_config.setdefault("train", {})["auto_output_dir"] = False
            run_config["train"]["output_dir"] = str(run_output)
            run_config["train"]["resume"] = None
            run_config_path = run_output / "cv_run_config.yaml"
            fingerprint = _config_fingerprint(run_config)
            fingerprint_path = run_output / "cv_run_fingerprint.txt"
            prediction_path = run_output / "predictions" / "test_predictions.csv"
            if prediction_path.exists() and not args.force:
                existing_fingerprint = fingerprint_path.read_text(encoding="utf-8").strip() if fingerprint_path.exists() else ""
                if existing_fingerprint != fingerprint:
                    raise RuntimeError(
                        f"Completed output exists but its config fingerprint differs: {run_output}. "
                        "Use --force to retrain or choose a new cross_validation.output_dir."
                    )
                print(f"Skipping completed seed={seed} fold={FOLD_NAMES[fold]}: {prediction_path}")
                continue
            with run_config_path.open("w", encoding="utf-8") as handle:
                yaml.safe_dump(run_config, handle, allow_unicode=True, sort_keys=False)

            if args.dry_run:
                continue
            command = [sys.executable, str(ROOT / "train.py"), "--config", str(run_config_path)]
            if args.ablation:
                command.extend(["--ablation", args.ablation])
            print(f"Running seed={seed} fold={FOLD_NAMES[fold]} ...")
            subprocess.run(command, cwd=ROOT, check=True)
            fingerprint_path.write_text(fingerprint + "\n", encoding="utf-8")

    if args.dry_run:
        print(f"Dry run complete. Fold manifests: {manifest_root}; run configs: {output_root}")
        return

    summary = _aggregate(output_root, all_table, seeds, folds)
    print(f"Cross-validation complete: {output_root / 'cv_summary.json'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
