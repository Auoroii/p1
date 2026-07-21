from __future__ import annotations

import math
import re
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .audio import load_wav_segment, wav_info
from .labels import JOINT_LABEL_NAMES, joint_label as make_joint_label
from .utils import save_json


AUDIO_RE = re.compile(r"^p(?P<x>[^.]+)\.p(?P<y>[^.]+)\.wav$", re.IGNORECASE)
PERSPECTIVE_DIR = {"self": "self_annotations", "partner": "partner_annotations", "external": "external_annotations"}
PERSPECTIVE_SUFFIX = {"self": "self", "partner": "partner", "external": "external"}
THREE_WAY_PERSPECTIVES = {"mean_three", "three_mean", "all_mean", "three"}
REQUIRED_ANNOTATION_COLUMNS = {"seconds", "arousal", "valence"}
FOLD_NAMES = ("A", "B", "C", "D", "E")
FIXED_DYAD_FOLD_METHODS = {
    "fixed_dyad_group_5fold",
    "fixed_dyad_5fold",
    "dyad_group_5fold",
}
BALANCED_DYAD_FOLD_METHODS = {
    "balanced_dyad_group_5fold",
    "balanced_dyad_5fold",
}
DYAD_GROUP_FOLD_METHODS = FIXED_DYAD_FOLD_METHODS | BALANCED_DYAD_FOLD_METHODS

# Fixed once from the current 16-debate manifest.  A debate and both of its
# speakers always stay in one fold.  Do not silently regenerate this mapping
# between models or ablations: comparability depends on reusing it unchanged.
KEMOCON_RECOMMENDED_DYAD_FOLDS: dict[int, tuple[str, ...]] = {
    0: ("p1.p2", "p23.p24", "p27.p28", "p5.p6"),
    1: ("p13.p14", "p25.p26", "p9.p10"),
    2: ("p15.p16", "p17.p18", "p29.p30"),
    3: ("p11.p12", "p3.p4", "p7.p8"),
    4: ("p19.p20", "p21.p22", "p31.p32"),
}


def _path(value: str | Path, base: Path | None = None) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base or Path.cwd()) / p


def resolve_dataset_paths(config: dict[str, Any]) -> dict[str, Path]:
    cfg = config["dataset"]
    root = _path(cfg["root"])
    paths = {key: _path(cfg[key]) for key in ("audio_dir", "annotation_root", "metadata_dir") if key in cfg}
    fallback = {"audio_dir": root / "raw" / "debate_audios", "annotation_root": root / "raw" / "emotion_annotations", "metadata_dir": root / "raw" / "metadata"}
    for key, candidate in fallback.items():
        if key not in paths or not paths[key].exists():
            if candidate.exists():
                paths[key] = candidate
    return paths


def parse_debate_filename(path: str | Path) -> dict[str, Any]:
    name = Path(path).name
    match = AUDIO_RE.match(name)
    if not match:
        raise ValueError(f"Invalid K-EmoCon debate filename {name!r}; expected p<X>.p<Y>.wav")
    x, y = match.group("x"), match.group("y")
    if x.isdigit():
        x = str(int(x))
    if y.isdigit():
        y = str(int(y))
    return {"debate_id": f"p{x}.p{y}".lower(), "participant_x": x, "participant_y": y}


def list_audio_files(audio_dir: str | Path) -> list[Path]:
    root = Path(audio_dir)
    if not root.exists():
        raise FileNotFoundError(f"K-EmoCon audio directory does not exist: {root}")
    files = sorted(root.glob("*.wav"))
    bad = [p.name for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".wav" and AUDIO_RE.match(p.name) is None]
    if bad:
        raise ValueError(f"Unexpected K-EmoCon wav filename(s): {bad}")
    return files


def _columns_case_insensitive(table: pd.DataFrame, path: Path) -> dict[str, str]:
    return {str(column).strip().lower(): column for column in table.columns}


def annotation_path(annotation_root: str | Path, pid: str, perspective: str) -> Path:
    perspective = perspective.lower()
    if perspective not in PERSPECTIVE_DIR:
        raise ValueError(f"annotation_perspective must be self, partner, or external, got {perspective!r}")
    return Path(annotation_root) / PERSPECTIVE_DIR[perspective] / f"P{pid}.{PERSPECTIVE_SUFFIX[perspective]}.csv"


def annotation_paths(annotation_root: str | Path, pid: str, perspective: str) -> list[Path]:
    """Resolve both the requested layout and the released K-EmoCon external layout."""
    root = Path(annotation_root)
    perspective = perspective.lower()
    if perspective != "external":
        return [annotation_path(root, pid, perspective)]
    aggregated = root / "aggregated_external_annotations" / f"P{pid}.external.csv"
    if aggregated.exists():
        return [aggregated]
    canonical = root / "external_annotations" / f"P{pid}.external.csv"
    if canonical.exists():
        return [canonical]
    reviewer_files = sorted((root / "external_annotations").glob(f"P{pid}.R*.csv"))
    return reviewer_files


def _records_from_table(table: pd.DataFrame, label: str, n_audio: int | None = None, emotion_threshold: float = 3.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    columns = _columns_case_insensitive(table, Path(label))
    missing = REQUIRED_ANNOTATION_COLUMNS - set(columns)
    if missing:
        raise ValueError(f"{label} is missing required column(s), case-insensitive: {sorted(missing)}; found {list(table.columns)}")
    original_rows = len(table)
    if n_audio is not None and n_audio <= 0:
        table = table.iloc[0:0].copy()
    elif n_audio is not None and original_rows > n_audio:
        table = table.iloc[-n_audio:].reset_index(drop=True)
    missing_values = int(table.isna().sum().sum())
    records: list[dict[str, Any]] = []
    arousal_dist: dict[str, int] = {}
    valence_dist: dict[str, int] = {}
    for _, row in table.iterrows():
        raw_a = row[columns["arousal"]]
        raw_v = row[columns["valence"]]
        arousal_dist[str(raw_a)] = arousal_dist.get(str(raw_a), 0) + 1
        valence_dist[str(raw_v)] = valence_dist.get(str(raw_v), 0) + 1
        try:
            if pd.isna(raw_a) or pd.isna(raw_v) or str(raw_a).strip().lower() == "x" or str(raw_v).strip().lower() == "x":
                continue
            score_a, score_v = float(raw_a), float(raw_v)
            if not (np.isfinite(score_a) and np.isfinite(score_v) and 1 <= score_a <= 5 and 1 <= score_v <= 5):
                continue
        except (TypeError, ValueError):
            continue
        records.append({
            "seconds": row[columns["seconds"]],
            "arousal_raw": float(score_a),
            "valence_raw": float(score_v),
            "arousal": int(score_a >= emotion_threshold),
            "valence": int(score_v >= emotion_threshold),
            "segment_index": len(records),
        })
    audit = {"path": label, "columns": [str(x) for x in table.columns], "rows": original_rows, "rows_after_alignment": len(table), "missing_values": missing_values, "arousal_distribution": arousal_dist, "valence_distribution": valence_dist, "emotion_threshold": emotion_threshold}
    return records, audit


def read_annotation(path: str | Path, n_audio: int | None = None, emotion_threshold: float = 3.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing annotation file: {path}")
    return _records_from_table(pd.read_csv(path), str(path), n_audio, emotion_threshold)


def read_three_perspective_annotation(annotation_root: str | Path, pid: str, n_audio: int | None = None, emotion_threshold: float = 3.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Average self, partner and external scores before binary thresholding.

    The released annotation files use slightly different time ranges (for
    example, external files may contain an extra ``seconds=0`` row). Align by
    the common ``seconds`` value so that the three scores describe the same
    segment. Samples missing from any view are excluded.
    """
    self_records, self_audit = read_annotation(annotation_path(annotation_root, pid, "self"), n_audio, emotion_threshold)
    partner_records, partner_audit = read_annotation(annotation_path(annotation_root, pid, "partner"), n_audio, emotion_threshold)
    external_records, external_audit = read_perspective_annotation(annotation_root, pid, "external", n_audio, emotion_threshold)
    lengths = {"self": len(self_records), "partner": len(partner_records), "external": len(external_records)}
    def _seconds_key(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    by_view = {
        "self": {_seconds_key(record["seconds"]): record for record in self_records if _seconds_key(record["seconds"]) is not None},
        "partner": {_seconds_key(record["seconds"]): record for record in partner_records if _seconds_key(record["seconds"]) is not None},
        "external": {_seconds_key(record["seconds"]): record for record in external_records if _seconds_key(record["seconds"]) is not None},
    }
    common_seconds = [
        key for key in (_seconds_key(record["seconds"]) for record in self_records)
        if key is not None and all(key in by_view[view] for view in ("partner", "external"))
    ]
    records: list[dict[str, Any]] = []
    for index, seconds in enumerate(common_seconds):
        views = [by_view[view][seconds] for view in ("self", "partner", "external")]
        scores_a = [record["arousal_raw"] for record in views]
        scores_v = [record["valence_raw"] for record in views]
        mean_a, mean_v = float(np.mean(scores_a)), float(np.mean(scores_v))
        records.append({
            "seconds": views[0]["seconds"],
            "arousal_raw": mean_a,
            "valence_raw": mean_v,
            "arousal": int(mean_a >= emotion_threshold),
            "valence": int(mean_v >= emotion_threshold),
            "segment_index": index,
        })
    audit = {
        "path": f"mean(self,partner,external):P{pid}",
        "perspectives": {"self": self_audit, "partner": partner_audit, "external": external_audit},
        "available_records": lengths,
        "common_seconds_count": len(common_seconds),
        "alignment": "common_seconds",
        "averaged_records": len(records),
        "emotion_threshold": emotion_threshold,
    }
    return records, audit


def read_perspective_annotation(annotation_root: str | Path, pid: str, perspective: str, n_audio: int | None = None, emotion_threshold: float = 3.0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if perspective.lower() in THREE_WAY_PERSPECTIVES:
        return read_three_perspective_annotation(annotation_root, pid, n_audio, emotion_threshold)
    paths = annotation_paths(annotation_root, pid, perspective)
    if not paths:
        expected = annotation_path(annotation_root, pid, perspective)
        raise FileNotFoundError(f"Missing annotation file(s) for participant {pid}: expected {expected}, external reviewer files P{pid}.R*.csv, or all three self/partner/external files for mean_three")
    if perspective.lower() != "external" or len(paths) == 1:
        return read_annotation(paths[0], n_audio, emotion_threshold)
    frames = []
    for path in paths:
        table = pd.read_csv(path)
        columns = _columns_case_insensitive(table, path)
        missing = REQUIRED_ANNOTATION_COLUMNS - set(columns)
        if missing:
            raise ValueError(f"{path} is missing required column(s): {sorted(missing)}")
        frame = pd.DataFrame({"seconds": pd.to_numeric(table[columns["seconds"]], errors="coerce"), "arousal": pd.to_numeric(table[columns["arousal"]], errors="coerce"), "valence": pd.to_numeric(table[columns["valence"]], errors="coerce")}).dropna()
        frame = frame[frame["arousal"].between(1, 5) & frame["valence"].between(1, 5)]
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    aggregated = combined.groupby("seconds", as_index=False)[["arousal", "valence"]].mean().sort_values("seconds")
    # Preserve reviewer means as continuous scores; binarization happens only
    # after applying the configured threshold.
    records, audit = _records_from_table(aggregated, ";".join(str(path) for path in paths), n_audio, emotion_threshold)
    audit["external_files_aggregated"] = [str(path) for path in paths]
    return records, audit


def _interval_ratio(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    clipped = sorted((max(start, a), min(end, b)) for a, b in intervals if b > start and a < end)
    merged: list[list[float]] = []
    for a, b in clipped:
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged) / max(end - start, 1e-8)


def load_speaker_activity(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Speaker activity file does not exist: {path}")
    table = pd.read_csv(path)
    columns = _columns_case_insensitive(table, path)
    required = {"debate_id", "start_sec", "end_sec", "speaker_pid"}
    missing = required - set(columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s): {sorted(missing)}; found {list(table.columns)}")
    result: dict[str, list[dict[str, Any]]] = {}
    for _, row in table.iterrows():
        debate = str(row[columns["debate_id"]]).strip().lower()
        try:
            start, end = float(row[columns["start_sec"]]), float(row[columns["end_sec"]])
            speaker = str(int(float(row[columns["speaker_pid"]])))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid speaker activity row in {path}: {row.to_dict()}") from exc
        if end <= start:
            raise ValueError(f"speaker_activity end_sec must be greater than start_sec: {row.to_dict()}")
        result.setdefault(debate, []).append({"start": start, "end": end, "speaker_pid": speaker})
    return result


def window_speaker_ratios(activity: dict[str, list[dict[str, Any]]], debate_id: str, target_pid: str, partner_pid: str, start: float, end: float) -> tuple[float, float]:
    rows = activity.get(debate_id.lower(), [])
    target = [(x["start"], x["end"]) for x in rows if x["speaker_pid"] == str(target_pid)]
    partner = [(x["start"], x["end"]) for x in rows if x["speaker_pid"] == str(partner_pid)]
    return _interval_ratio(target, start, end), _interval_ratio(partner, start, end)


def separated_audio_ratios(target_path: str | Path, partner_path: str | Path, start: float, duration: float, sample_rate: int, energy_threshold: float = 1e-4, frame_seconds: float = 0.1) -> tuple[float, float]:
    """Estimate activity from already separated, time-aligned participant tracks."""
    frame_length = max(1, int(round(sample_rate * frame_seconds)))

    def ratio(path: str | Path) -> float:
        waveform, _ = load_wav_segment(path, start, duration, sample_rate)
        waveform = waveform[: int(round(duration * sample_rate))]
        if waveform.numel() == 0:
            return 0.0
        n_frames = max(1, (waveform.numel() + frame_length - 1) // frame_length)
        padded = torch.nn.functional.pad(waveform, (0, n_frames * frame_length - waveform.numel()))
        rms = padded.reshape(n_frames, frame_length).square().mean(dim=1).sqrt()
        return float((rms >= energy_threshold).float().mean())

    import torch
    return ratio(target_path), ratio(partner_path)


def separated_audio_dir(config: dict[str, Any]) -> Path | None:
    speaker_cfg = config.get("speaker_filter", {})
    if not speaker_cfg.get("use_separated_audio", False):
        return None
    directory = _path(speaker_cfg.get("separated_audio_dir", config.get("dataset", {}).get("root", "")))
    return directory if directory.exists() else None


def _choose_group_subset(groups: list[str], counts: dict[str, int], target: float, seed: int) -> set[str]:
    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    states: dict[int, tuple[str, ...]] = {0: ()}
    for group in ordered:
        amount = counts[group]
        for total, selected in list(states.items()):
            candidate = total + amount
            if candidate not in states:
                states[candidate] = selected + (group,)
    best_total = min(states, key=lambda total: (abs(total - target), len(states[total]) == 0, len(states[total])))
    selected = set(states[best_total])
    if not selected and ordered:
        selected.add(min(ordered, key=lambda group: abs(counts[group] - target)))
    return selected


def _balanced_group_split(group_stats: dict[str, dict[str, int]], ratios: tuple[float, float, float], seed: int) -> dict[str, int]:
    groups = sorted(group_stats)
    total = {key: sum(stats[key] for stats in group_stats.values()) for key in ("n", "a0", "a1", "v0", "v1")}
    targets = [{key: total[key] * ratio for key in total} for ratio in ratios]

    def cost(assignment: dict[str, int]) -> float:
        sums = [{key: 0 for key in total} for _ in ratios]
        for group, split in assignment.items():
            for key in total:
                sums[split][key] += group_stats[group][key]
        value = 0.0
        for split, current in enumerate(sums):
            if current["n"] == 0:
                value += 100.0
            value += 20.0 * ((current["n"] - targets[split]["n"]) / max(total["n"], 1)) ** 2
            for key in ("a0", "a1", "v0", "v1"):
                value += 3.0 * ((current[key] - targets[split][key]) / max(total[key], 1)) ** 2
        return value

    rng = random.Random(seed)
    best_assignment: dict[str, int] | None = None
    best_cost = float("inf")
    for _ in range(300):
        order = groups[:]
        rng.shuffle(order)
        assignment = {group: index for index, group in enumerate(order[:3])}
        for group in order[3:]:
            assignment[group] = rng.choices([0, 1, 2], weights=ratios, k=1)[0]
        for _ in range(40):
            current_cost = cost(assignment)
            candidate_assignment = assignment
            candidate_cost = current_cost
            for group in groups:
                old_split = assignment[group]
                for new_split in (0, 1, 2):
                    if new_split == old_split or sum(value == old_split for value in assignment.values()) <= 1:
                        continue
                    trial = assignment.copy()
                    trial[group] = new_split
                    trial_cost = cost(trial)
                    if trial_cost < candidate_cost:
                        candidate_assignment, candidate_cost = trial, trial_cost
            if candidate_assignment is assignment:
                for index, first in enumerate(groups):
                    for second in groups[index + 1:]:
                        if assignment[first] == assignment[second]:
                            continue
                        trial = assignment.copy()
                        trial[first], trial[second] = trial[second], trial[first]
                        trial_cost = cost(trial)
                        if trial_cost < candidate_cost:
                            candidate_assignment, candidate_cost = trial, trial_cost
            if candidate_assignment is assignment:
                break
            assignment = candidate_assignment
        final_cost = cost(assignment)
        if final_cost < best_cost:
            best_assignment, best_cost = assignment, final_cost
    if best_assignment is None:
        raise RuntimeError("Unable to create a non-empty balanced group split")
    return best_assignment


def _stratified_sample_split(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, tuple[str, int]]:
    """Split individual segments within each joint class, matching project2."""
    split_cfg = config.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.7))
    val_ratio = float(split_cfg.get("val_ratio", 0.15))
    test_ratio = float(split_cfg.get("test_ratio", 0.15))
    if min(train_ratio, val_ratio, test_ratio) <= 0 or abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio, and test_ratio must be positive and sum to 1")

    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id values must be unique for segment-level splitting")

    by_label: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        label = int(row["joint_label"])
        by_label.setdefault(label, []).append(row)

    seed = int(split_cfg.get("seed", 42))
    assignment: dict[str, tuple[str, int]] = {}
    for label, samples in sorted(by_label.items()):
        random.Random(seed + label).shuffle(samples)
        total = len(samples)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        for row in samples[:train_end]:
            assignment[str(row["sample_id"])] = ("train", -1)
        for row in samples[train_end:val_end]:
            assignment[str(row["sample_id"])] = ("val", -1)
        for row in samples[val_end:]:
            assignment[str(row["sample_id"])] = ("test", -1)

    if len(assignment) != len(rows):
        raise RuntimeError("Segment-level split did not assign every sample")
    return assignment


def fold_index(value: Any, n_splits: int = 5) -> int:
    """Normalize either an integer fold or an A-E fold name."""
    text = str(value).strip().upper()
    if text in FOLD_NAMES[:n_splits]:
        return FOLD_NAMES.index(text)
    try:
        index = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Fold must be an integer in [0, {n_splits - 1}] or one of {FOLD_NAMES[:n_splits]}, got {value!r}") from exc
    if not 0 <= index < n_splits:
        raise ValueError(f"Fold index must be in [0, {n_splits - 1}], got {index}")
    return index


def fixed_dyad_fold_mapping(groups: list[str], split_cfg: dict[str, Any]) -> dict[str, int]:
    """Resolve and strictly validate the fixed debate-to-fold mapping."""
    n_splits = int(split_cfg.get("n_splits", 5))
    if n_splits != 5:
        raise ValueError(f"fixed_dyad_group_5fold requires split.n_splits=5, got {n_splits}")

    configured = split_cfg.get("fold_mapping")
    if configured is None:
        fold_groups = KEMOCON_RECOMMENDED_DYAD_FOLDS
    else:
        if not isinstance(configured, dict):
            raise ValueError("split.fold_mapping must be a mapping from A-E (or 0-4) to debate_id lists")
        fold_groups: dict[int, tuple[str, ...]] = {}
        for raw_fold, raw_groups in configured.items():
            index = fold_index(raw_fold, n_splits)
            if index in fold_groups:
                raise ValueError(f"split.fold_mapping defines fold {FOLD_NAMES[index]} more than once")
            if not isinstance(raw_groups, (list, tuple)):
                raise ValueError(f"split.fold_mapping[{raw_fold!r}] must be a list of debate_id values")
            fold_groups[index] = tuple(str(group).strip().lower() for group in raw_groups)

    if set(fold_groups) != set(range(n_splits)):
        missing_folds = [FOLD_NAMES[index] for index in range(n_splits) if index not in fold_groups]
        raise ValueError(f"split.fold_mapping must define all five folds; missing {missing_folds}")

    fold_for: dict[str, int] = {}
    duplicates: set[str] = set()
    for index in range(n_splits):
        if not fold_groups[index]:
            raise ValueError(f"Fixed fold {FOLD_NAMES[index]} is empty")
        for group in fold_groups[index]:
            if group in fold_for:
                duplicates.add(group)
            fold_for[group] = index
    if duplicates:
        raise ValueError(f"debate_id values assigned to multiple folds: {sorted(duplicates)}")

    available = {str(group).strip().lower() for group in groups}
    configured_groups = set(fold_for)
    missing = sorted(available - configured_groups)
    unexpected = sorted(configured_groups - available)
    if missing or unexpected:
        raise ValueError(
            "The fixed dyad fold mapping does not match the generated manifest: "
            f"unassigned debates={missing}, configured-but-absent debates={unexpected}. "
            "Regenerate and version a new mapping instead of silently falling back to random folds."
        )
    return fold_for


def _balanced_dyad_kfold_assignment(
    group_stats: dict[str, dict[str, int]],
    n_splits: int,
    seed: int,
    restarts: int = 300,
    max_iterations: int = 40,
) -> dict[str, int]:
    """Assign complete debates to folds while balancing samples and joint labels.

    This is deliberately performed at the *debate* level.  It is used only
    when a fixed mapping was not supplied for the current annotation view;
    the resulting fold values are written into all.csv and then reused by the
    cross-validation runner for every model and seed.
    """
    groups = sorted(group_stats)
    if len(groups) < n_splits:
        raise ValueError(f"Need at least {n_splits} debate groups, found {len(groups)}")
    keys = ("n", "j0", "j1", "j2", "j3")
    total = {key: sum(int(stats.get(key, 0)) for stats in group_stats.values()) for key in keys}
    if any(total[f"j{label}"] == 0 for label in range(4)):
        raise ValueError(f"Cannot build four-class dyad folds; global joint counts are {total}")
    targets = {key: total[key] / float(n_splits) for key in keys}
    target_groups = len(groups) / float(n_splits)

    def cost(assignment: dict[str, int]) -> float:
        sums = [{key: 0 for key in keys} for _ in range(n_splits)]
        group_counts = [0] * n_splits
        for group, fold in assignment.items():
            group_counts[fold] += 1
            for key in keys:
                sums[fold][key] += int(group_stats[group].get(key, 0))
        value = 0.0
        for fold, current in enumerate(sums):
            if group_counts[fold] == 0:
                value += 1_000_000.0
            value += 2.0 * ((group_counts[fold] - target_groups) / max(target_groups, 1.0)) ** 2
            value += 20.0 * ((current["n"] - targets["n"]) / max(total["n"], 1)) ** 2
            for label in range(4):
                key = f"j{label}"
                # A missing test/validation class makes Macro-F1/UAR
                # ill-defined for that fold, so make it non-negotiable.
                if current[key] == 0:
                    value += 100_000.0
                value += 6.0 * ((current[key] - targets[key]) / max(total[key], 1)) ** 2
        return value

    rng = random.Random(seed)
    best_assignment: dict[str, int] | None = None
    best_cost = float("inf")
    for _ in range(max(1, restarts)):
        order = groups[:]
        rng.shuffle(order)
        assignment = {group: index for index, group in enumerate(order[:n_splits])}
        for group in order[n_splits:]:
            # Prefer the currently smallest group-count fold, retaining a
            # seeded tie-break to avoid a lexicographic assignment bias.
            counts = [sum(value == fold for value in assignment.values()) for fold in range(n_splits)]
            minimum = min(counts)
            candidates = [fold for fold, count in enumerate(counts) if count == minimum]
            assignment[group] = rng.choice(candidates)

        for _ in range(max_iterations):
            current_cost = cost(assignment)
            candidate_assignment = assignment
            candidate_cost = current_cost
            for group in groups:
                old_fold = assignment[group]
                if sum(value == old_fold for value in assignment.values()) <= 1:
                    continue
                for new_fold in range(n_splits):
                    if new_fold == old_fold:
                        continue
                    trial = assignment.copy()
                    trial[group] = new_fold
                    trial_cost = cost(trial)
                    if trial_cost < candidate_cost:
                        candidate_assignment, candidate_cost = trial, trial_cost
            if candidate_assignment is assignment:
                for index, first in enumerate(groups):
                    for second in groups[index + 1:]:
                        if assignment[first] == assignment[second]:
                            continue
                        trial = assignment.copy()
                        trial[first], trial[second] = trial[second], trial[first]
                        trial_cost = cost(trial)
                        if trial_cost < candidate_cost:
                            candidate_assignment, candidate_cost = trial, trial_cost
            if candidate_assignment is assignment:
                break
            assignment = candidate_assignment
        final_cost = cost(assignment)
        if final_cost < best_cost:
            best_assignment, best_cost = assignment, final_cost

    if best_assignment is None:
        raise RuntimeError("Unable to create a balanced dyad five-fold assignment")
    missing = {
        FOLD_NAMES[fold]: [label for label in range(4) if sum(int(group_stats[group].get(f"j{label}", 0)) for group, group_fold in best_assignment.items() if group_fold == fold) == 0]
        for fold in range(n_splits)
    }
    missing = {fold: labels for fold, labels in missing.items() if labels}
    if missing:
        raise ValueError(
            "Unable to create a five-fold debate assignment with all four joint classes in every fold; "
            f"missing={missing}. Consider changing the label definition or reducing the number of folds."
        )
    return best_assignment


def _group_split(debates: list[str], config: dict[str, Any], sample_counts: dict[str, int] | None = None, group_stats: dict[str, dict[str, int]] | None = None) -> dict[str, tuple[str, int]]:
    split_cfg = config.get("split", {})
    split_method = str(split_cfg.get("method", "group_kfold")).lower()
    groups = sorted(set(debates))
    if split_method in FIXED_DYAD_FOLD_METHODS:
        fold_for = fixed_dyad_fold_mapping(groups, split_cfg)
        test_fold = fold_index(split_cfg.get("test_fold", 0), 5)
        val_fold = fold_index(split_cfg.get("val_fold", (test_fold + 1) % 5), 5)
        if test_fold == val_fold:
            raise ValueError("split.test_fold and split.val_fold must differ")
        return {
            debate: ("test" if fold == test_fold else "val" if fold == val_fold else "train", fold)
            for debate, fold in fold_for.items()
        }
    if split_method in BALANCED_DYAD_FOLD_METHODS:
        if int(split_cfg.get("n_splits", 5)) != 5:
            raise ValueError("balanced_dyad_group_5fold requires split.n_splits=5")
        if group_stats is None:
            raise ValueError("balanced_dyad_group_5fold requires per-debate label statistics")
        fold_for = _balanced_dyad_kfold_assignment(
            group_stats,
            n_splits=5,
            seed=int(split_cfg.get("seed", 42)),
            restarts=int(split_cfg.get("balance_restarts", 300)),
            max_iterations=int(split_cfg.get("balance_max_iterations", 40)),
        )
        test_fold = fold_index(split_cfg.get("test_fold", 0), 5)
        val_fold = fold_index(split_cfg.get("val_fold", (test_fold + 1) % 5), 5)
        if test_fold == val_fold:
            raise ValueError("split.test_fold and split.val_fold must differ")
        return {
            debate: ("test" if fold == test_fold else "val" if fold == val_fold else "train", fold)
            for debate, fold in fold_for.items()
        }
    if split_method in {"group_ratio", "ratio", "group_holdout"}:
        train_ratio = float(split_cfg.get("train_ratio", 0.7))
        val_ratio = float(split_cfg.get("val_ratio", 0.2))
        test_ratio = float(split_cfg.get("test_ratio", 0.1))
        if min(train_ratio, val_ratio, test_ratio) <= 0 or abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio, val_ratio, and test_ratio must be positive and sum to 1")
        counts = sample_counts or Counter(debates)
        if group_stats is None:
            group_stats = {group: {"n": counts[group], "a0": 0, "a1": 0, "v0": 0, "v1": 0} for group in groups}
        assignment = _balanced_group_split(group_stats, (train_ratio, val_ratio, test_ratio), int(split_cfg.get("seed", 42)))
        return {group: ("test", 0) if assignment[group] == 2 else ("val", 1) if assignment[group] == 1 else ("train", 2) for group in groups}
    n_splits = int(split_cfg.get("n_splits", 5))
    if len(groups) < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} distinct debates, found {len(groups)}")
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=int(split_cfg.get("seed", 42)))
    fold_for: dict[str, int] = {}
    for fold, (_, test_indices) in enumerate(folds.split(groups)):
        for index in test_indices:
            fold_for[groups[index]] = fold
    test_fold = fold_index(split_cfg.get("test_fold", 0), n_splits)
    val_fold = fold_index(split_cfg.get("val_fold", 1), n_splits)
    if test_fold == val_fold:
        raise ValueError("split.test_fold and split.val_fold must differ")
    return {debate: ("test" if fold == test_fold else "val" if fold == val_fold else "train", fold) for debate, fold in fold_for.items()}


def build_manifests(config: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    paths = resolve_dataset_paths(config)
    audio_files = list_audio_files(paths["audio_dir"])
    perspective = config["dataset"].get("annotation_perspective", "self").lower()
    emotion_threshold = float(config["dataset"].get("emotion_threshold", 3.0))
    if not 1.0 <= emotion_threshold <= 5.0:
        raise ValueError(f"dataset.emotion_threshold must be in [1, 5], got {emotion_threshold}")
    segment_seconds = float(config["dataset"].get("segment_seconds", 5))
    speaker_cfg = config.get("speaker_filter", {})
    activity: dict[str, list[dict[str, Any]]] = {}
    unsafe = 0
    separated_dir = separated_audio_dir(config)
    use_separated = separated_dir is not None
    if use_separated:
        print(f"Using separated participant audio from {separated_dir}; speaker_activity.csv is not required.")
    elif speaker_cfg.get("enabled", True):
        activity_path = _path(speaker_cfg.get("activity_csv", "data/kemocon/speaker_activity.csv"))
        if not activity_path.exists():
            if not speaker_cfg.get("allow_unfiltered_debug", False):
                raise FileNotFoundError(f"Missing {activity_path}. Run prepare_kemocon.py after filling speaker_activity_template.csv, or explicitly set speaker_filter.allow_unfiltered_debug=true for unsafe debug mode.")
            unsafe = 1
            print("WARNING: allow_unfiltered_debug=true; manifest is unsafe_mixed_speaker_debug=1 and is not valid for a target-speaker experiment.")
        else:
            activity = load_speaker_activity(activity_path)
    else:
        if not speaker_cfg.get("allow_unfiltered_debug", False):
            raise ValueError("speaker_filter.enabled=false requires speaker_filter.allow_unfiltered_debug=true")
        unsafe = 1
        print("WARNING: speaker filtering disabled; manifest is unsafe_mixed_speaker_debug=1 and is not valid for a target-speaker experiment.")

    rows: list[dict[str, Any]] = []
    filtered = 0
    annotation_audits: list[dict[str, Any]] = []
    separated_ratio_cache: dict[tuple[str, str, float], tuple[float, float]] = {}
    for audio in audio_files:
        parsed = parse_debate_filename(audio)
        source_sr, num_frames, _ = wav_info(audio)
        audio_duration = float(num_frames) / float(source_sr)
        n_audio = int(math.floor(audio_duration / segment_seconds))
        for target_pid, partner_pid in ((parsed["participant_x"], parsed["participant_y"]), (parsed["participant_y"], parsed["participant_x"])):
            annotations, audit = read_perspective_annotation(paths["annotation_root"], target_pid, perspective, n_audio, emotion_threshold)
            annotation_audits.append(audit)
            for annotation in annotations:
                start = annotation["segment_index"] * segment_seconds
                target_audio = separated_dir / f"P{target_pid}.wav" if use_separated else audio
                partner_audio = separated_dir / f"P{partner_pid}.wav" if use_separated else None
                if use_separated:
                    if not target_audio.exists() or not partner_audio.exists():
                        raise FileNotFoundError(f"Separated audio is missing for debate {parsed['debate_id']}: {target_audio} or {partner_audio}")
                    first_audio, second_audio = sorted((str(target_audio), str(partner_audio)))
                    cache_key = (first_audio, second_audio, start)
                    if cache_key not in separated_ratio_cache:
                        separated_ratio_cache[cache_key] = separated_audio_ratios(first_audio, second_audio, start, segment_seconds, int(config["dataset"].get("sample_rate", 16000)), float(speaker_cfg.get("energy_threshold", 1e-4)), float(speaker_cfg.get("frame_seconds", 0.1)))
                    pair_ratios = separated_ratio_cache[cache_key]
                    target_ratio, partner_ratio = pair_ratios if str(target_audio) == first_audio else (pair_ratios[1], pair_ratios[0])
                else:
                    target_ratio, partner_ratio = (1.0, 0.0) if unsafe else window_speaker_ratios(activity, parsed["debate_id"], target_pid, partner_pid, start, start + segment_seconds)
                if not unsafe and (target_ratio < float(speaker_cfg.get("min_target_ratio", 0.60)) or partner_ratio > float(speaker_cfg.get("max_partner_ratio", 0.20))):
                    filtered += 1
                    continue
                rows.append({
                    "sample_id": f"{parsed['debate_id']}_pid{target_pid}_seg{annotation['segment_index']:03d}",
                    "source_audio_path": str(target_audio), "partner_audio_path": str(partner_audio) if partner_audio is not None else "", "start_sec": start, "duration_sec": segment_seconds,
                    "debate_id": parsed["debate_id"], "target_pid": str(target_pid), "partner_pid": str(partner_pid),
                    "annotation_perspective": perspective, "arousal_raw": annotation["arousal_raw"], "valence_raw": annotation["valence_raw"],
                    "arousal": annotation["arousal"], "valence": annotation["valence"], "target_speech_ratio": target_ratio,
                    "partner_speech_ratio": partner_ratio, "unsafe_mixed_speaker_debug": unsafe,
                    "joint_label": make_joint_label(annotation["arousal"], annotation["valence"]),
                    "joint_name": JOINT_LABEL_NAMES[make_joint_label(annotation["arousal"], annotation["valence"])],
                    # Noise is sampled online by SpeechDataset; these columns make the manifest schema explicit.
                    "noise_class": "", "snr_db": "",
                })
    if not rows:
        raise ValueError("No usable K-EmoCon samples were generated. Check annotations and speaker_activity.csv thresholds.")
    sample_counts = Counter(row["debate_id"] for row in rows)
    group_stats = {
        group: {"n": 0, "a0": 0, "a1": 0, "v0": 0, "v1": 0, "j0": 0, "j1": 0, "j2": 0, "j3": 0}
        for group in sample_counts
    }
    for row in rows:
        stats = group_stats[row["debate_id"]]
        stats["n"] += 1
        stats["a0"] += int(row["arousal"] == 0)
        stats["a1"] += int(row["arousal"] == 1)
        stats["v0"] += int(row["valence"] == 0)
        stats["v1"] += int(row["valence"] == 1)
        stats[f"j{int(row['joint_label'])}"] += 1
    split_method = str(config.get("split", {}).get("method", "group_kfold")).lower()
    if split_method in {"stratified_ratio", "sample_ratio", "segment_ratio", "sample_stratified"}:
        split_for = _stratified_sample_split(rows, config)
        for row in rows:
            row["split"], row["fold"] = split_for[row["sample_id"]]
    else:
        split_for = _group_split(list(sample_counts.elements()), config, dict(sample_counts), group_stats)
        for row in rows:
            row["split"], row["fold"] = split_for[row["debate_id"]]
    manifest_columns = list(rows[0].keys())
    tables = {name: pd.DataFrame(rows if name == "all" else [row for row in rows if row["split"] == name], columns=manifest_columns).reset_index(drop=True) for name in ("all", "train", "val", "test")}
    train_debates = set(tables["train"]["debate_id"]) if len(tables["train"]) else set()
    val_debates = set(tables["val"]["debate_id"]) if len(tables["val"]) else set()
    test_debates = set(tables["test"]["debate_id"]) if len(tables["test"]) else set()
    debate_overlaps = {
        "train_val": sorted(train_debates & val_debates),
        "train_test": sorted(train_debates & test_debates),
        "val_test": sorted(val_debates & test_debates),
    }
    participants = {
        key: sorted({str(value) for value in table["target_pid"]} | {str(value) for value in table["partner_pid"]}) if len(table) else []
        for key, table in tables.items() if key != "all"
    }
    participant_sets = {key: set(values) for key, values in participants.items()}
    participant_overlaps = {
        "train_val": sorted(participant_sets["train"] & participant_sets["val"]),
        "train_test": sorted(participant_sets["train"] & participant_sets["test"]),
        "val_test": sorted(participant_sets["val"] & participant_sets["test"]),
    }
    segment_methods = {"stratified_ratio", "sample_ratio", "segment_ratio", "sample_stratified"}
    if split_method not in segment_methods and (any(debate_overlaps.values()) or any(participant_overlaps.values())):
        raise RuntimeError(
            "Speaker/session leakage detected between train, val, and test: "
            f"debate_overlaps={debate_overlaps}, participant_overlaps={participant_overlaps}"
        )

    split_cfg = config.get("split", {})
    require_all_joint_classes = bool(split_cfg.get("require_all_joint_classes", split_method in DYAD_GROUP_FOLD_METHODS))
    joint_distribution = {
        key: table["joint_label"].value_counts().reindex([0, 1, 2, 3], fill_value=0).to_dict()
        for key, table in tables.items()
    }
    if require_all_joint_classes:
        missing_by_split = {
            key: [int(label) for label, count in distribution.items() if int(count) == 0]
            for key, distribution in joint_distribution.items() if key != "all"
        }
        missing_by_split = {key: labels for key, labels in missing_by_split.items() if labels}
        if missing_by_split:
            raise ValueError(f"Every fixed train/val/test split must contain all four joint classes; missing={missing_by_split}")

    folds = {
        FOLD_NAMES[int(fold)]: sorted(set(table["debate_id"]))
        for fold, table in tables["all"].groupby("fold")
        if 0 <= int(fold) < len(FOLD_NAMES)
    }
    summary = {
        "split_method": split_method,
        "test_fold": split_cfg.get("test_fold"),
        "val_fold": split_cfg.get("val_fold"),
        "folds": folds,
        "debates": {key: len(set(table["debate_id"])) if len(table) else 0 for key, table in tables.items() if key != "all"},
        "debate_overlaps": debate_overlaps,
        "samples": {key: len(table) for key, table in tables.items()},
        "participants": participants,
        "participant_overlaps": participant_overlaps,
        "arousal_distribution": {key: table["arousal"].value_counts().sort_index().to_dict() for key, table in tables.items()},
        "valence_distribution": {key: table["valence"].value_counts().sort_index().to_dict() for key, table in tables.items()},
        "joint_distribution": joint_distribution,
        "emotion_threshold": emotion_threshold,
        "filtered_by_speaker_activity": filtered,
        "unsafe_mixed_speaker_debug": unsafe,
        "annotation_perspective": perspective,
        "annotation_audits": annotation_audits,
    }
    return tables, summary


def write_manifests(config: dict[str, Any]) -> dict[str, Any]:
    tables, summary = build_manifests(config)
    output_dir = _path(config.get("manifest", {}).get("output_dir", "data/kemocon/manifests"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    if summary["split_method"] in DYAD_GROUP_FOLD_METHODS:
        save_json(
            output_dir / "resolved_dyad_fold_mapping.json",
            {
                "method": summary["split_method"],
                "seed": int(config.get("split", {}).get("seed", 42)),
                "fold_mapping": summary["folds"],
                "annotation_perspective": summary["annotation_perspective"],
                "emotion_threshold": summary["emotion_threshold"],
                "joint_distribution": summary["joint_distribution"]["all"],
            },
        )
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    save_json(report_dir / "kemocon_split_summary.json", summary)
    return summary
