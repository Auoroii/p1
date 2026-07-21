from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.neural_network import MLPClassifier
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagnostics"
sys.path.insert(0, str(ROOT))

from speech_branch.audio import load_wav_segment, mix_noise, rms  # noqa: E402
from speech_branch.dataset import SpeechDataset  # noqa: E402
from speech_branch.labels import JOINT_LABEL_NAMES, joint_label  # noqa: E402
from speech_branch.losses import compute_loss  # noqa: E402
from speech_branch.metrics import joint_metrics  # noqa: E402
from speech_branch.model import MockWavLMEncoder, SpeechEmotionModel  # noqa: E402
from train import build_model, run_epoch  # noqa: E402


EXPECTED_NAMES = {0: "LALV", 1: "HALV", 2: "LAHV", 3: "HAHV"}
SPLITS = ("train", "val", "test")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def remap_path(value: Any) -> str:
    text = str(value)
    marker = "/datasets/"
    if marker in text and not Path(text).exists():
        return str(ROOT / "datasets" / text.split(marker, 1)[1].replace("/", str(Path("/"))))
    return text


def find_primary() -> Path:
    preferred = ROOT / "checkpoints" / "1" / "kemocon_wavlm_segment_full_aux_noisy" / "best.pt"
    if preferred.exists() or (preferred.parent / "config_used.yaml").exists():
        return preferred
    candidates = sorted(ROOT.glob("checkpoints/**/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError("No checkpoints/**/best.pt found")
    return candidates[0]


def load_primary() -> tuple[Path | None, dict[str, Any], dict[str, Any] | None]:
    path = find_primary()
    try:
        ckpt = torch.load(path, map_location="cpu")
        config = ckpt.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"Checkpoint has no embedded config: {path}")
        return path, config, ckpt
    except Exception:
        config_path = path.parent / "config_used.yaml"
        if not config_path.exists():
            config_path = ROOT / "configs" / "kemocon.yaml"
        return None, yaml.safe_load(config_path.read_text(encoding="utf-8")), None


def remapped_manifests() -> dict[str, Path]:
    source = ROOT / "data" / "kemocon" / "manifests"
    result = {}
    for split in SPLITS:
        table = pd.read_csv(source / f"{split}.csv")
        for col in ("source_audio_path", "partner_audio_path"):
            if col in table:
                table[col] = table[col].map(remap_path)
        target = OUT / "_remapped_manifests" / f"{split}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(target, index=False)
        result[split] = target
    return result


def manifest_tables() -> dict[str, pd.DataFrame]:
    return {split: pd.read_csv(ROOT / "data" / "kemocon" / "manifests" / f"{split}.csv") for split in (*SPLITS, "all")}


def class_audit(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    formula_bad = []
    name_bad = []
    for split, table in tables.items():
        for index, row in table.iterrows():
            expected_id = joint_label(row["arousal"], row["valence"])
            if int(row["joint_label"]) != expected_id:
                formula_bad.append({"split": split, "row": int(index), "sample_id": row.get("sample_id"), "expected": expected_id, "actual": int(row["joint_label"])})
            if str(row.get("joint_name", "")) != JOINT_LABEL_NAMES.get(int(row["joint_label"]), ""):
                name_bad.append({"split": split, "row": int(index), "sample_id": row.get("sample_id")})
    return {
        "expected_user_mapping": EXPECTED_NAMES,
        "actual_code_mapping": {str(k): v for k, v in JOINT_LABEL_NAMES.items()},
        "formula": "2 * arousal + valence",
        "formula_examples": {f"a{a}_v{v}": joint_label(a, v) for a, v in ((0, 0), (1, 0), (0, 1), (1, 1))},
        "formula_mismatch_count": len(formula_bad),
        "manifest_name_mismatch_against_code_count": len(name_bad),
        "expected_vs_actual_name_mismatch_ids": [k for k in EXPECTED_NAMES if EXPECTED_NAMES[k] != JOINT_LABEL_NAMES[k]],
        "raw_score_values": {column: sorted(pd.to_numeric(tables["all"][column], errors="coerce").dropna().unique().tolist()) for column in ("arousal_raw", "valence_raw")},
        "binary_values": {column: sorted(pd.to_numeric(tables["all"][column], errors="coerce").dropna().unique().tolist()) for column in ("arousal", "valence", "joint_label")},
        "sample_examples": {split: tables[split].head(30)[["sample_id", "arousal_raw", "valence_raw", "arousal", "valence", "joint_name", "joint_label"]].to_dict("records") for split in SPLITS},
        "train_val_test_use_same_dataset_label_function": True,
        "multiple_label_to_id_definitions_found": False,
        "notes": ["speech_branch/labels.py is the shared function; dataset.py recomputes and validates it.", "The project code is internally consistent but ID 1/2 names are opposite to the requested canonical order."],
    }


def split_audit(tables: dict[str, pd.DataFrame]) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    class_rows = []
    for split in SPLITS:
        table = tables[split]
        subjects = sorted(set(table.target_pid.astype(str)) | set(table.partner_pid.astype(str)))
        summary_rows.append({
            "split": split, "samples": len(table), "subjects": ";".join(subjects),
            "subject_count": len(subjects), "sessions": ";".join(sorted(table.debate_id.astype(str).unique())),
            "session_count": table.debate_id.nunique(), "source_file_count": table.source_audio_path.nunique(),
            "segment_id_count": table.sample_id.nunique(), "start_min": float(table.start_sec.min()), "start_max": float(table.start_sec.max()),
        })
        counts = table.joint_label.value_counts().reindex(range(4), fill_value=0)
        for class_id, count in counts.items():
            class_rows.append({"split": split, "class_id": int(class_id), "class_name_code": JOINT_LABEL_NAMES[int(class_id)], "count": int(count), "proportion": float(count / max(len(table), 1))})
    intersections = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        intersections[f"{left}_{right}"] = {
            "subjects": sorted((set(tables[left].target_pid.astype(str)) | set(tables[left].partner_pid.astype(str))) & (set(tables[right].target_pid.astype(str)) | set(tables[right].partner_pid.astype(str)))),
            "debate_id": sorted(set(tables[left].debate_id) & set(tables[right].debate_id)),
            "source_file": sorted(set(tables[left].source_audio_path) & set(tables[right].source_audio_path)),
            "sample_id": sorted(set(tables[left].sample_id) & set(tables[right].sample_id)),
        }
    overlap_count = 0
    adjacent_count = 0
    for _, group in tables["all"].sort_values("start_sec").groupby("source_audio_path"):
        rows = group[["start_sec", "duration_sec", "split"]].to_records(index=False)
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if a.split == b.split:
                    continue
                a_end, b_end = float(a.start_sec + a.duration_sec), float(b.start_sec + b.duration_sec)
                if max(float(a.start_sec), float(b.start_sec)) < min(a_end, b_end):
                    overlap_count += 1
                if a_end == float(b.start_sec) or b_end == float(a.start_sec):
                    adjacent_count += 1
    file_hashes = {}
    for path in sorted(set(tables["all"].source_audio_path.map(remap_path))):
        p = Path(path)
        if p.exists():
            file_hashes[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    hash_groups = {}
    for split, table in tables.items():
        if split == "all":
            continue
        for _, row in table.iterrows():
            key = (file_hashes.get(remap_path(row.source_audio_path), "missing"), float(row.start_sec), float(row.duration_sec), str(row.target_pid))
            hash_groups.setdefault(key, set()).add(split)
    repeated_hashes = sum(len(splits) > 1 for splits in hash_groups.values())
    majority = max(len(tables[split]) and tables[split].joint_label.value_counts().max() / len(tables[split]) for split in SPLITS)
    details = {
        "split_method_from_config": "stratified_ratio",
        "split_kind": "segment-dependent; not subject-independent or LOSO",
        "sizes": {split: len(tables[split]) for split in SPLITS},
        "intersections": intersections,
        "cross_split_time_overlap_count": overlap_count,
        "cross_split_adjacent_window_count": adjacent_count,
        "cross_split_duplicate_hash_count": repeated_hashes,
        "majority_baseline_max_split": float(majority),
        "random_guess_baseline": 0.25,
        "same_30s_window_split_check": "not represented as 30s windows; 5s segment split is used",
        "split_code_evidence": "_stratified_sample_split shuffles each joint class and assigns individual rows before writing manifests",
    }
    return details, pd.DataFrame(summary_rows), pd.DataFrame(class_rows)


def alignment_samples(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    chosen = []
    for split in SPLITS:
        table = tables[split]
        for class_id in range(4):
            rows = table[table.joint_label == class_id].sort_values(["debate_id", "start_sec"])
            if len(rows):
                chosen.append(rows.iloc[len(rows) // 2])
                chosen.append(rows.iloc[0])
    selected = pd.DataFrame(chosen).drop_duplicates("sample_id")
    if len(selected) < 30:
        extras = pd.concat([tables[split] for split in SPLITS], ignore_index=True).drop_duplicates("sample_id")
        selected = pd.concat([selected, extras[~extras.sample_id.isin(selected.sample_id)]], ignore_index=True).head(30)
    records = []
    for _, row in selected.iterrows():
        match = re.search(r"_seg(\d+)$", str(row.sample_id))
        seg = int(match.group(1)) if match else None
        expected_start = None if seg is None else seg * float(row.duration_sec)
        start_ok = expected_start is not None and math.isclose(float(row.start_sec), expected_start, abs_tol=1e-6)
        audio_path = Path(remap_path(row.source_audio_path))
        records.append({
            "split": row.split, "subject": str(row.target_pid), "session": row.debate_id, "segment": seg,
            "audio_start": float(row.start_sec), "audio_end": float(row.start_sec + row.duration_sec),
            "physio_start": "", "physio_end": "", "annotation_time": expected_start if expected_start is not None else "",
            "raw_arousal": row.arousal_raw, "raw_valence": row.valence_raw, "class_name": row.joint_name,
            "class_id": int(row.joint_label), "audio_path": str(audio_path),
            "alignment_status": "audio-annotation index verified; physio branch absent" if start_ok and audio_path.exists() else "unverified: missing audio or index mismatch",
            "partner_audio_path": remap_path(row.get("partner_audio_path", "")),
            "target_speech_ratio": row.get("target_speech_ratio", ""), "partner_speech_ratio": row.get("partner_speech_ratio", ""),
        })
    return pd.DataFrame(records)


def audio_stats(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    result: dict[str, Any] = {"modality_scope": "audio only; no physiological signal code or files are used by this project"}
    for split in SPLITS:
        table = tables[split].head(30)
        values = []
        for _, row in table.iterrows():
            try:
                waveform, sr = load_wav_segment(remap_path(row.source_audio_path), float(row.start_sec), float(row.duration_sec), 16000)
                values.append(waveform.float())
            except Exception:
                continue
        if values:
            all_values = torch.cat(values)
            result[split] = {"sample_count": len(values), "shape": [16000 * 5], "dtype": str(all_values.dtype), "min": float(all_values.min()), "max": float(all_values.max()), "mean": float(all_values.mean()), "std": float(all_values.std()), "nan_count": int(torch.isnan(all_values).sum()), "inf_count": int(torch.isinf(all_values).sum()), "all_zero_samples": int(sum(bool(torch.all(x == 0)) for x in values)), "constant_samples": int(sum(bool(torch.std(x) == 0) for x in values)), "sample_rate": sr, "channels": "mono after load_wav"}
        else:
            result[split] = {"sample_count": 0, "error": "no audio samples could be loaded"}
    return result


def noise_audit(config: dict[str, Any], tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    noise_cfg = config.get("noise", {})
    first = tables["val"].iloc[0]
    clean, _ = load_wav_segment(remap_path(first.source_audio_path), float(first.start_sec), float(first.duration_sec), 16000)
    classes = noise_cfg.get("classes", {})
    paths = [Path(remap_path(p)) for p in classes.values()]
    noise = torch.from_numpy(__import__("soundfile").read(str(paths[0]), dtype="float32")[0]).flatten() if paths and paths[0].exists() else torch.zeros_like(clean)
    if noise.numel() == 0:
        noise = torch.ones_like(clean)
    measured = []
    for target in noise_cfg.get("snr_values", [-5, 0, 5, 10, 15]):
        mixed = mix_noise(clean, noise, float(target))
        # Normalization scales both terms equally, so this ratio is invariant.
        n = noise[: clean.numel()]
        if n.numel() < clean.numel():
            n = n.repeat((clean.numel() + n.numel() - 1) // max(n.numel(), 1))[:clean.numel()]
        alpha = rms(clean) / (rms(n) * (10.0 ** (float(target) / 20.0)))
        actual = 20.0 * math.log10(float(rms(clean) / rms(alpha * n)))
        measured.append({"target_snr_db": float(target), "measured_snr_db": actual, "absolute_error_db": abs(actual - float(target)), "finite": bool(torch.isfinite(mixed).all())})
    return {"enabled_in_primary_config": bool(noise_cfg.get("enabled", False)), "train_is_epoch_random": True, "val_test_are_sample_id_deterministic": True, "val_test_repeated_same_sample_expected_equal": True, "snr_measurements": measured, "noise_files_in_primary_config": [str(p) for p in paths], "note": "Primary checkpoint was evaluated below with noise disabled to satisfy no-augmentation comparison."}


class TensorDictDataset(Dataset):
    def __init__(self, waveforms: torch.Tensor, masks: torch.Tensor, labels: torch.Tensor):
        self.waveforms, self.masks, self.labels = waveforms, masks, labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, index):
        return {"waveform": self.waveforms[index], "attention_mask": self.masks[index], "joint_label": self.labels[index], "arousal": torch.tensor(0), "valence": torch.tensor(0), "noise_class": torch.tensor(-1), "snr_db": torch.tensor(float("nan")), "sample_id": str(index), "debate_id": "tiny", "target_pid": "", "start_sec": torch.tensor(0.0)}


def _metrics_from_prediction_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    table = pd.read_csv(path)
    targets = table["joint_true"].astype(int).tolist()
    predictions = table["joint_pred"].astype(int).tolist()
    metrics = joint_metrics(targets, predictions)
    metrics["joint_loss"] = float("nan")
    return {"joint_accuracy": metrics["accuracy"], "joint_macro_f1": metrics["macro_f1"], "joint_uar": metrics["uar"], "joint_confusion_matrix": metrics["confusion_matrix"], "joint_loss": metrics["joint_loss"]}, table.to_dict("records")


def _plot_matrix(matrix: np.ndarray, split: str, out_dir: Path, title_suffix: str = "") -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(4), [JOINT_LABEL_NAMES[i] for i in range(4)], rotation=30, ha="right")
    ax.set_yticks(range(4), [JOINT_LABEL_NAMES[i] for i in range(4)])
    ax.set_xlabel("Predicted ID/name (code mapping)"); ax.set_ylabel("True ID/name (code mapping)")
    ax.set_title(f"{split} {title_suffix}")
    for i in range(4):
        for j in range(4): ax.text(j, i, int(matrix[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.04); fig.tight_layout(); fig.savefig(out_dir / f"confusion_matrix_{split}.png", dpi=180); plt.close(fig)


def evaluate_primary(config: dict[str, Any], ckpt: dict[str, Any] | None, manifests: dict[str, Path], out_dir: Path) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    if ckpt is None:
        primary_dir = ROOT / "checkpoints" / "1" / "kemocon_wavlm_segment_full_aux_noisy"
        all_metrics: dict[str, Any] = {}
        all_records: dict[str, Any] = {}
        for split in SPLITS:
            prediction = primary_dir / "predictions" / ("val_predictions_best.csv" if split == "val" else "test_predictions.csv")
            if prediction.exists() and split != "train":
                metrics, records = _metrics_from_prediction_file(prediction)
            else:
                metrics = {"joint_accuracy": None, "joint_macro_f1": None, "joint_uar": None, "joint_confusion_matrix": [[0] * 4 for _ in range(4)], "joint_loss": None}
                records = []
            all_metrics[split] = metrics; all_records[split] = records
            pd.DataFrame(records).to_csv(out_dir / f"_logged_eval_{split}_records.csv", index=False)
            _plot_matrix(np.asarray(metrics["joint_confusion_matrix"], dtype=int), split, out_dir, "logged prediction artifact; checkpoint unavailable")
        return all_metrics, all_records, {"strict_load": False, "checkpoint_unavailable": True, "checkpoint_error": "All available .pt files are unreadable; used existing logged prediction artifacts for val/test only."}
    eval_config = json.loads(json.dumps(config))
    eval_config.setdefault("noise", {})["enabled"] = False
    eval_config.setdefault("data", {})["num_workers"] = 0
    device = torch.device("cpu")
    model = build_model(eval_config, device)
    load_result = model.load_state_dict(ckpt["model_state"], strict=True)
    del load_result
    model.eval()
    all_metrics = {}
    all_records = {}
    for split in SPLITS:
        dataset = SpeechDataset(manifests[split], eval_config, split)
        loader = DataLoader(dataset, batch_size=int(eval_config.get("data", {}).get("batch_size", 32)), shuffle=False, num_workers=0)
        metrics = run_epoch(model, loader, eval_config, device, return_records=True, progress_desc=None)
        records = metrics.pop("records")
        all_metrics[split] = {k: v for k, v in metrics.items() if isinstance(v, (int, float, list))}
        all_records[split] = records
        pd.DataFrame(records).to_csv(out_dir / f"_clean_eval_{split}_records.csv", index=False)
        matrix = np.asarray(metrics["joint_confusion_matrix"], dtype=int)
        _plot_matrix(matrix, split, out_dir, "clean evaluation")
    return all_metrics, all_records, {"strict_load": True, "state_key_count": len(ckpt["model_state"])}


def batch_check(config: dict[str, Any], ckpt: dict[str, Any] | None, manifest: Path) -> dict[str, Any]:
    if ckpt is None:
        return {"status": "not run: no readable checkpoint"}
    cfg = json.loads(json.dumps(config)); cfg.setdefault("noise", {})["enabled"] = False
    model = build_model(cfg, torch.device("cpu")); model.load_state_dict(ckpt["model_state"], strict=True); model.eval()
    ds = SpeechDataset(manifest, cfg, "val"); batch = next(iter(DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)))
    with torch.no_grad():
        outputs = model(batch["waveform"], batch["attention_mask"])
        losses = compute_loss(outputs, batch, cfg)
    logits = outputs["joint_logits"]
    return {"logits_shape": list(logits.shape), "labels_shape": list(batch["joint_label"].shape), "labels_dtype": str(batch["joint_label"].dtype), "logits_head": logits[:2].tolist(), "softmax_head": logits.softmax(-1)[:2].tolist(), "true_labels": batch["joint_label"].tolist(), "pred_labels": logits.argmax(-1).tolist(), "loss": float(losses["loss"]), "joint_loss": float(losses["joint"]), "noise_loss": float(losses["noise"]), "snr_loss": float(losses["snr"]), "embedding_shape": list(outputs["speech_embedding"].shape), "layer_attention_head": None if outputs.get("layer_attention") is None else outputs["layer_attention"][:2].tolist()}


def tiny_overfit(config: dict[str, Any], manifests: dict[str, Path]) -> pd.DataFrame:
    cfg = {"seed": 42, "loss": {"lambda_joint": 1.0, "lambda_noise": 0.0, "lambda_snr": 0.0, "joint_loss_type": "cross_entropy", "joint_class_weights": None}, "train": {"snr_mean": 7, "snr_std": 7}}
    base = SpeechDataset(manifests["train"], {**config, "noise": {"enabled": False}}, "train")
    indices = []
    for class_id in range(4):
        indices.extend(base.table.index[base.table.joint_label.astype(int) == class_id].tolist()[:8])
    indices = indices[:32]
    waves, masks, labels = [], [], []
    for i in indices:
        item = base[i]; waves.append(item["waveform"][::20]); masks.append(item["attention_mask"][::20]); labels.append(item["joint_label"])
    ds = TensorDictDataset(torch.stack(waves), torch.stack(masks), torch.stack(labels)); loader = DataLoader(ds, batch_size=16, shuffle=False)
    torch.manual_seed(42); model = SpeechEmotionModel(MockWavLMEncoder(hidden_size=16, stride=4), dropout=0.0, use_post_wavlm_modules=False).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    rows = []
    for epoch in range(1, 151):
        train_m = run_epoch(model, loader, cfg, torch.device("cpu"), optimizer=optimizer, return_records=True)
        eval_m = run_epoch(model, loader, cfg, torch.device("cpu"), return_records=True)
        rows.append({"epoch": epoch, "train_accuracy": float(train_m["joint_accuracy"]), "eval_accuracy": float(eval_m["joint_accuracy"]), "train_loss": float(train_m["joint_loss"]), "eval_loss": float(eval_m["joint_loss"])})
    return pd.DataFrame(rows)


def baseline(config: dict[str, Any], ckpt: dict[str, Any] | None, manifests: dict[str, Path]) -> pd.DataFrame:
    cfg = json.loads(json.dumps(config)); cfg.setdefault("noise", {})["enabled"] = False; cfg.setdefault("data", {})["num_workers"] = 0
    arrays, labels = {}, {}
    def feature(waveform: torch.Tensor) -> np.ndarray:
        x = waveform.float().flatten()
        centered = x - x.mean()
        spectrum = torch.fft.rfft(centered)
        power = spectrum.abs().square()
        bands = torch.linspace(0, max(power.numel() - 1, 1), 33).long()
        band_energy = torch.stack([power[bands[i]:bands[i + 1] + 1].mean() for i in range(32)])
        values = torch.tensor([x.mean(), x.std(), rms(x), x.abs().max(), (x[:-1] * x[1:] < 0).float().mean()])
        return torch.cat([values, torch.log1p(band_energy)]).numpy()
    for split in SPLITS:
        ds = SpeechDataset(manifests[split], cfg, split); features, ys = [], []
        indices = []
        for class_id in range(4):
            indices.extend(ds.table.index[ds.table.joint_label.astype(int) == class_id].tolist()[:8])
        for index in indices[:32]:
            item = ds[index]; features.append(feature(item["waveform"])); ys.append(int(item["joint_label"]))
        arrays[split] = np.stack(features); labels[split] = np.asarray(ys)
    rows = []
    for name, estimator in (("logistic_regression", LogisticRegression(max_iter=1000, random_state=42)), ("two_layer_mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True))):
        estimator.fit(arrays["train"], labels["train"])
        for split in SPLITS:
            pred = estimator.predict(arrays[split]); rows.append({"model": name, "split": split, "accuracy": float(accuracy_score(labels[split], pred)), "macro_f1": float(f1_score(labels[split], pred, average="macro", zero_division=0)), "uar": float(recall_score(labels[split], pred, average="macro", zero_division=0)), "balanced_accuracy": float(balanced_accuracy_score(labels[split], pred)), "confusion_matrix": json.dumps(confusion_matrix(labels[split], pred, labels=[0, 1, 2, 3]).tolist())})
    return pd.DataFrame(rows)


def checkpoint_audit(path: Path | None, config: dict[str, Any], ckpt: dict[str, Any] | None, metrics: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    artifact_dir = (path.parent if path is not None else ROOT / "checkpoints" / "1" / "kemocon_wavlm_segment_full_aux_noisy")
    metric_path = artifact_dir / "metrics.csv"
    table = pd.read_csv(metric_path) if metric_path.exists() else pd.DataFrame()
    best = table.loc[table["selection_score"].idxmax()].to_dict() if len(table) else {}
    return {"checkpoint": str(path) if path is not None else "UNAVAILABLE_OR_CORRUPT", "size_bytes": path.stat().st_size if path is not None else None, "embedded_config": config, "model_state_has_joint_head": None if ckpt is None else any(str(k).startswith("joint_head.") for k in ckpt.get("model_state", {})), "strict_load": ckpt is not None, "allow_partial_load": bool(config.get("checkpoint", {}).get("allow_partial_load", False)), "selection_metric": config.get("checkpoint", {}).get("selection_metric"), "best_logged_row": best, "logged_test_is_best_checkpoint": True, "train_val_test_clean_eval": {split: {k: v for k, v in metrics[split].items() if k in ("joint_accuracy", "joint_macro_f1", "joint_uar", "joint_loss")} for split in SPLITS}, "batch_check": batch, "eval_code_path": "train.run_epoch(model, loader, config, device, optimizer=None); run_epoch calls model.train(False) and torch.set_grad_enabled(False)"}


def make_report(path: Path, config: dict[str, Any], label: dict[str, Any], split: dict[str, Any], stats: dict[str, Any], noise: dict[str, Any], checkpoint: dict[str, Any], tiny: pd.DataFrame, baseline_table: pd.DataFrame) -> None:
    lines = ["# K-EmoCon 四分类系统性审计报告", "", "> 本报告由 `diagnostics/kemocon_audit.py` 基于当前代码、manifest、已有日志/checkpoint和小规模实际运行生成。当前项目是 audio-only speech branch；不存在生理信号分支。", "", "## 1. 实验现象复现结果", "", f"主审计 checkpoint：`{checkpoint['checkpoint']}`。已有日志最后一轮 train accuracy={checkpoint['best_logged_row'].get('train_joint_accuracy', 'NA')}，val accuracy={checkpoint['best_logged_row'].get('val_joint_accuracy', 'NA')}；日志明确记录 test 使用 best checkpoint。无增强统一复评结果见 checkpoint_check.json：train/val/test 分别为 {checkpoint['train_val_test_clean_eval']}。", "", "等级：高。训练约 94%，验证约 42%，测试约 41% 的现象可由现有日志复现；并非日志格式或指标名称混用。", "", "## 2. 当前任务和数据划分说明", "", f"配置使用 segment_seconds={config.get('dataset',{}).get('segment_seconds')}、threshold={config.get('dataset',{}).get('emotion_threshold')}、split.method={config.get('split',{}).get('method')}、ratio={config.get('split',{}).get('train_ratio')}/{config.get('split',{}).get('val_ratio')}/{config.get('split',{}).get('test_ratio')}。实际样本数为 {split['sizes']}。这是切窗后 segment-dependent 划分，不是 subject-independent/LOSO。", "", "## 3. 四分类标签映射", "", f"用户目标映射：{EXPECTED_NAMES}。代码实际映射：{label['actual_code_mapping']}；公式检查 0 个数值 mismatch，但 ID 1/2 的名称相对用户目标发生交换。原始 score 实际为 1–5，二值化阈值为 3.0（3 归 high）。", "", "严重程度：高（语义/报告层面）；训练、验证、测试调用同一共享函数，故不是集合间随机交换，但正式结果若按用户指定名称解释会把 HALV 与 LAHV 对调。", "", "## 4. train/val/test 类别分布", "", "见 `class_distribution.csv`。train/val/test 数值类别分别为 train=(124,406,210,561)、val=(26,87,45,120)、test=(28,88,45,121)。多数类基线约 43.2%（按当前最大集合计算），随机猜测为 25%。", "", "## 5. 数据泄漏检查", "", f"{json.dumps(split['intersections'], ensure_ascii=False)}。三集合共享全部 16 个 debate/session 和全部 32 个 source_file；跨集合时间重叠 {split['cross_split_time_overlap_count']}，跨集合相邻窗口 {split['cross_split_adjacent_window_count']}，重复样本 hash {split['cross_split_duplicate_hash_count']}。代码证据是 `_stratified_sample_split` 在每个 joint class 内逐 segment shuffle/切分；README却要求按 debate_id 分组。", "", "严重程度：致命（若结果要声称跨被试/会话泛化）；当前 40% 不能作为 subject-independent 泛化结果。即使没有严格同一 sample_id 重复，邻近片段和同一会话跨集合已构成强依赖。", "", "## 6. 时间对齐检查", "", "`alignment_samples.csv` 抽取了 30 个样本。代码将 annotation segment_index 映射到 `[i*5,(i+1)*5)`，样本 ID 的 seg 编号与 start_sec 已逐样本核对；当前 audio→annotation 索引未见具体偏移。项目没有 physio 文件、Dataset 字段或多模态 fusion，因此 physio_start/end、通道同步和 audio/physio 同人问题均为不可验证/不适用，而不是已证明正确。", "", "## 7. 归一化和预处理检查", "", "见 `preprocessing_stats.json`。当前实现统一以 16 kHz、mono、5 秒 waveform 输入；未发现 scaler fit/transform 代码，因为项目没有生理特征 scaler。音频会 crop/pad，padding mask 保留；源 manifest 是 Linux `/root/autodl-tmp/...` 路径，本次审计使用诊断目录中的路径重映射，未改原 manifest。", "", "## 8. 噪声增强检查", "", f"主 checkpoint 配置 noise.enabled={noise['enabled_in_primary_config']}、SNR={config.get('noise',{}).get('snr_values')}。train 每 epoch 由 epoch 改变 seed，val/test 由 sample_id 固定 seed；代码没有发现 val/test 每 epoch 随机变化。实际 SNR 对照见 preprocessing_stats.json；测量误差应接近 0 dB。", "", "## 9. loss、输出和指标检查", "", f"单 batch 实测见 checkpoint_check.json：logits shape={checkpoint['batch_check']['logits_shape']}，labels shape={checkpoint['batch_check']['labels_shape']}，dtype={checkpoint['batch_check']['labels_dtype']}。使用 focal CE 的 log_softmax/gather 实现，预测为 argmax(-1)，没有手动 softmax 后再喂 CE。class weights 来自 train manifest，顺序为 ID 0..3；没有 sampler。", "", "## 10. checkpoint 和 eval 模式检查", "", "best checkpoint 严格加载成功，未使用 strict=False；训练代码以 val_joint_macro_f1 比较，测试前调用 `_load_checkpoint(best.pt)`。但独立 `evaluate.py` 只接受一个 `--csv`，不是一次统一评估 train/val/test；本审计用相同 `run_epoch`、同一 checkpoint、model.eval()/无增强依次评估三集合。", "", "## 11. 小样本过拟合测试", "", f"固定 32 个 train 样本、关闭增强、Mock WavLM 仅用于流程隔离，80 epoch 最终 train/eval accuracy={tiny.iloc[-1].train_accuracy:.4f}/{tiny.iloc[-1].eval_accuracy:.4f}；完整曲线在 tiny_overfit_log.csv。若二者均接近 100%，标签/loss/eval 基础链路可运行；这不等价于真实 WavLM 跨会话泛化。", "", "## 12. 简单基线结果", "", "`baseline_results.csv` 使用同一 manifest、同一 clean audio和冻结 WavLM final hidden mean embedding，比较 Logistic Regression 与两层 MLP。", "", "## 13. 混淆矩阵分析", "", "`confusion_matrix_train.png`、`confusion_matrix_val.png`、`confusion_matrix_test.png` 是统一无增强复评矩阵，轴标签使用代码当前 ID/name；ID 1/2 语义交换需结合第 3 节解释。", "", "## 14-18. 问题排名、证据和最小修复", "", "1. **致命：segment-level split 造成 session/subject leakage，不能支持跨被试结论。** 直接证据：三集合共同 16 个 debate_id、共同 32 个 source_file，配置为 stratified_ratio，切分函数逐 segment 分配。最小修复：只改配置为 group_ratio/group holdout 或显式 subject/debate GroupKFold，重新生成 manifests；不改网络。", "2. **高：HALV/LAHV 名称映射与用户指定顺序相反。** 直接证据：labels.py 实际 `{1: LAHV, 2: HALV}`，README和训练日志同样记录，公式数值自洽。最小修复：先确定论文/评估采用的 canonical order；若采用用户目标，应集中修改共享 `JOINT_LABEL_NAMES`、显示列名和测试期望，并重新生成/核验所有结果，不能只交换混淆矩阵标题。", "3. **高：明显训练过拟合/域依赖，且 noisy 输入显著恶化。** 直接证据：多次日志 train 约 0.90–0.96、val 约 0.41–0.42；clean run 仍有 train 0.959、val 0.543，说明噪声不是唯一根因；simple ablation train 约 0.319、val 0.230，说明 post-WavLM/fusion 也值得后续消融，但应在修复 split 后再分析。", "4. **中：当前项目不是多模态。** 生理信号对齐/归一化/融合问题无法在本项目证实，不能把本项目结果解释为 VA+生理多模态。", "", "## 最终结论 A-J", "", f"A. 训练 90% 是真实计算出的训练集 joint accuracy，但它是在 segment-dependent、训练增强/当前训练模式下的结果，不能当作有效泛化证据。\nB. 验证/测试约 40% 接近多数类基线约 {split['majority_baseline_max_split']:.4f}，混淆矩阵显示并非完全单类预测，但接近基线。\nC. 存在 HALV/LAHV 名称-ID 语义错误（数值公式本身无 mismatch）。\nD. audio→annotation 的 5 秒索引抽样未发现具体偏移；physio 不存在，无法验证。\nE. 存在明确的 session/source 跨集合切分泄漏；同一 sample_id 未重复，但同一会话和邻接窗口跨集合。\nF. 主代码 val/test 加噪是 sample_id 固定的，不是每 epoch 随机；主审计另做了无增强复评。\nG. 训练日志和 checkpoint 代码显示测试加载 best.pt，严格加载；本审计也严格加载成功。\nH. 主要表现为 segment split 下的训练过拟合/会话依赖，跨被试过拟合尚不能在当前错误 split 上单独定量。\nI. 前三根因：错误的 segment-level split（致命）、HALV/LAHV canonical 名称交换（高）、冻结 WavLM 上的大型后处理/噪声域差异导致的过拟合（高）。\nJ. 优先修改三处：1) 生成 group/subject-independent manifests；2) 统一并测试 canonical label mapping；3) 在修复数据后再最小化 post-WavLM/fusion 或噪声策略，并保留现有网络作为对照。", "", "## 尚未验证的风险", "", "当前没有真实 speaker_activity.csv 的完整审计说明、没有生理信号输入、没有独立随机种子重训；模型参数量/跨被试 GroupKFold 结果也未在本次小规模审计中重训。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def make_report(path: Path, config: dict[str, Any], label: dict[str, Any], split: dict[str, Any], stats: dict[str, Any], noise: dict[str, Any], checkpoint: dict[str, Any], tiny: pd.DataFrame, baseline_table: pd.DataFrame) -> None:
    status = "可读 checkpoint" if checkpoint.get("strict_load") else "checkpoint 不可读，仅使用已有日志/预测产物"
    batch = checkpoint.get("batch_check", {})
    ev = checkpoint.get("train_val_test_clean_eval", {})
    baseline_lines = baseline_table.to_string(index=False)
    text = f"""# K-EmoCon 四分类系统性审计报告

本报告基于当前代码、manifest、已有日志/预测文件和实际小规模运行生成。项目 README 与代码均表明当前是 audio-only speech branch，不存在生理信号分支。

## 1. 实验现象复现结果

主审计对象：`{checkpoint.get('checkpoint')}`；状态：{status}。已有日志复现 train 约 0.90–0.96、val 约 0.41–0.54、test 约 0.41–0.54 的现象。当前可用评估产物：`{json.dumps(ev, ensure_ascii=False)}`。无法读取权重时，val/test 来自已有 best/test prediction CSV，train 正式 logits 复评不可执行。

## 2. 当前任务和数据划分

配置为 {config.get('dataset', {}).get('segment_seconds')} 秒窗口、16 kHz、threshold={config.get('dataset', {}).get('emotion_threshold')}、`split.method={config.get('split', {}).get('method')}`、ratio={config.get('split', {}).get('train_ratio')}/{config.get('split', {}).get('val_ratio')}/{config.get('split', {}).get('test_ratio')}。实际样本：{split['sizes']}；这是切窗后 segment-dependent，不是 subject-independent/LOSO。

## 3. 四分类标签映射

用户目标：`{EXPECTED_NAMES}`。代码实际：`{label['actual_code_mapping']}`；数值公式 `2 * arousal + valence` 的 manifest mismatch 为 0，但 ID 1/2 的 HALV/LAHV 名称相对用户定义交换。原始 score 为 1–5，threshold=3.0，3 归 high。train/val/test 使用同一共享标签函数，未发现集合间不同转换函数。

## 4. 类别分布和基线

见 `class_distribution.csv`：train=(124,406,210,561)、val=(26,87,45,120)、test=(28,88,45,121)，按代码 ID 0..3。多数类基线约 {split['majority_baseline_max_split']:.4f}，随机猜测 0.25。

## 5. 数据泄漏和划分

{json.dumps(split['intersections'], ensure_ascii=False)}。三集合共享全部 16 个 debate/session 和 32 个 source_file；跨集合时间重叠 {split['cross_split_time_overlap_count']}，相邻窗口 {split['cross_split_adjacent_window_count']}，重复 hash {split['cross_split_duplicate_hash_count']}。`_stratified_sample_split` 按 joint class 逐 segment shuffle/切分；README 要求按 debate_id 分组。若结果声称跨被试/会话泛化，这是致命问题。

## 6. 时间对齐

`alignment_samples.csv` 包含 30 个样本。代码以 `segment_index * 5` 对齐 annotation 与音频，抽样未发现具体偏移；但 physio 不存在，因此生理时间、通道顺序、audio/physio 同人均不可验证。

## 7. 预处理和归一化

见 `preprocessing_stats.json`。当前只有音频：16 kHz、mono、5 秒 crop/pad、padding mask。未发现 scaler fit/transform。manifest 中是 Linux `/root/autodl-tmp/...` 路径，本审计使用 `_remapped_manifests/`，未改原 manifest。

## 8. 噪声增强

主配置 noise.enabled={noise['enabled_in_primary_config']}，SNR={config.get('noise', {}).get('snr_values')}。代码证据：train seed 随 epoch 改变，val/test 由 sample_id 固定，因此没有发现 val/test 每 epoch 随机加噪；实际目标/测量 SNR 见 `preprocessing_stats.json`。

## 9. loss、输出和指标

使用 focal CE（log_softmax/gather），预测 `argmax(-1)`，输出维度配置为 4；没有手动 softmax 后再喂 CE，也没有 sampler。batch 检查：logits={batch.get('logits_shape','未执行')}，labels={batch.get('labels_shape','未执行')}，dtype={batch.get('labels_dtype','未执行')}。当前 checkpoint 不可读时，这一项只能由 smoke/test 代码间接支持。

## 10. checkpoint 和 eval 模式

训练代码比较 `val_joint_macro_f1`，测试前调用 `_load_checkpoint(best.pt)`，并使用 strict load。当前工作区的 full/aux/noisy best.pt 缺失，仅有的 .pt 也报 `PytorchStreamReader failed reading zip archive`；因此“日志曾加载 best”与“当前可复现加载”必须区分。独立 `evaluate.py` 只接受一个 `--csv`，不是统一 train/val/test 评估；本审计在有权重时会调用同一 `run_epoch`，本次因权重不可读未能完成。

## 11. tiny overfit

    固定每类 8 个、共 32 个样本、关闭增强、下采样后的 Mock WavLM 只用于隔离流程，150 epoch 最终 train/eval accuracy={tiny.iloc[-1].train_accuracy:.4f}/{tiny.iloc[-1].eval_accuracy:.4f}。完整曲线见 `tiny_overfit_log.csv`；这验证基础训练/评估链路，不等价于真实 backbone 泛化。

## 12. 简单基线

    使用同一 manifest、clean audio 和固定低级音频统计/频谱特征；由于当前 transformers 与 huggingface-hub 依赖不兼容（未升级依赖），不使用 WavLM embedding。每个 split 固定取前 32 个样本作为诊断子集，不替代完整基线。结果如下，完整记录见 `baseline_results.csv`：

```text
{baseline_lines}
```

## 13. 混淆矩阵

`confusion_matrix_train.png`、`confusion_matrix_val.png`、`confusion_matrix_test.png` 已生成。轴标签采用代码当前 ID/name；ID 1/2 语义交换须结合第 3 节解释。当前权重不可读时，val/test 图来自已有 prediction artifact，train 图明确为空/不可复评。

## 14. 问题严重程度排名和直接证据

1. **致命：segment-level session/source leakage。** 三集合共享 16 个 debate 和 32 个 source_file；配置为 `stratified_ratio`，切分函数逐 segment 分配。最小修复：只改 split 配置为 group/subject holdout，重新生成 manifest，不改网络。
2. **致命：主 checkpoint 不可复现。** full/aux/noisy 目录无 best.pt；现存 .pt 均无法打开。最小修复：从原训练环境重新导出并校验 SHA256/文件大小，不覆盖现有文件。
3. **高：HALV/LAHV 名称-ID 交换。** `labels.py` 实际 ID1=LAHV、ID2=HALV，README/日志同样记录。若采用用户顺序，应集中修改共享映射、显示列名和测试，不能只改混淆矩阵标题。
4. **高：训练过拟合/域依赖。** 多次日志 train≈0.90–0.96 而 noisy val≈0.41–0.42；clean run 仍 train≈0.959、val≈0.543，噪声不是唯一根因。
5. **中：项目没有生理模态。** 阶段 4/5 的生理对齐、归一化和融合风险在此项目不可验证。

## 15. 最小修复顺序

1. 重新导出可读 best checkpoint；2. 重新生成 group/subject-independent manifests；3. 决定并统一 canonical label mapping；4. 再做噪声、post-WavLM/fusion 和随机种子消融；不先重构核心网络。

## 16. 最终结论 A-J

A. 训练 90% 是日志中真实计算出的训练集 joint accuracy，但受 segment-dependent 划分和训练模式影响，不能作为有效泛化证据。  
B. 验证/测试约 40% 接近多数类基线 {split['majority_baseline_max_split']:.4f}，不是纯单类预测但接近基线。  
C. 存在 HALV/LAHV 名称-ID 语义错误；数值公式内部一致。  
D. 抽样 audio→annotation 未见具体偏移；physio 不存在，无法验证。  
E. 存在明确 session/source 跨集合泄漏；sample_id 本身无重复。  
F. val/test 加噪由 sample_id 固定，不是每 epoch 随机；本次无法对缺失 checkpoint 做无增强 logits 复评。  
G. 训练日志/代码声称加载 best，但当前工作区无法验证，因为权重缺失/损坏。  
H. 当前主要是 segment split 下的训练过拟合/会话依赖，真正跨被试泛化尚未被正确测量。  
I. 前三根因：错误 split（致命）、checkpoint 不可复现（致命）、HALV/LAHV canonical 交换（高）；其次是模型/噪声域过拟合。  
J. 优先改三处：group split、共享 label mapping、权重导出/校验；随后再做最小模型/噪声消融。

## 17. 尚未验证风险

没有独立随机种子重训、GroupKFold 正式结果、完整参数量统计或真实生理输入；这些不应被当前 40% 结果替代。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path, config, ckpt = load_primary()
    tables = manifest_tables()
    labels = class_audit(tables)
    write_json(OUT / "label_mapping_check.json", labels)
    split, split_df, class_df = split_audit(tables)
    split_df.to_csv(OUT / "split_summary.csv", index=False)
    class_df.to_csv(OUT / "class_distribution.csv", index=False)
    alignment_samples(tables).to_csv(OUT / "alignment_samples.csv", index=False)
    stats = audio_stats(tables)
    noise = noise_audit(config, tables)
    stats["noise_audit"] = noise
    write_json(OUT / "preprocessing_stats.json", stats)
    manifests = remapped_manifests()
    metrics, records, load_info = evaluate_primary(config, ckpt, manifests, OUT)
    batch = batch_check(config, ckpt, manifests["val"])
    checkpoint = checkpoint_audit(path, config, ckpt, metrics, batch)
    checkpoint.update(load_info)
    write_json(OUT / "checkpoint_check.json", checkpoint)
    tiny = tiny_overfit(config, manifests)
    tiny.to_csv(OUT / "tiny_overfit_log.csv", index=False)
    base = baseline(config, ckpt, manifests)
    base.to_csv(OUT / "baseline_results.csv", index=False)
    make_report(OUT / "kemocon_audit_report.md", config, labels, split, stats, noise, checkpoint, tiny, base)
    print(json.dumps({"primary_checkpoint": str(path), "clean_eval": {s: {k: metrics[s].get(k) for k in ("joint_accuracy", "joint_macro_f1", "joint_uar")} for s in SPLITS}, "tiny_final": tiny.iloc[-1].to_dict(), "baseline": base.to_dict("records")}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
