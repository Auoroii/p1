from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from speech_branch.kemocon import list_audio_files, parse_debate_filename, resolve_dataset_paths, separated_audio_dir, write_manifests
from speech_branch.utils import load_config


def write_activity_template(config: dict) -> Path:
    paths = resolve_dataset_paths(config)
    rows = []
    for audio in list_audio_files(paths["audio_dir"]):
        parsed = parse_debate_filename(audio)
        rows.append({"debate_id": parsed["debate_id"], "start_sec": "", "end_sec": "", "speaker_pid": parsed["participant_x"]})
        rows.append({"debate_id": parsed["debate_id"], "start_sec": "", "end_sec": "", "speaker_pid": parsed["participant_y"]})
    activity_path = Path(config.get("speaker_filter", {}).get("activity_csv", "data/kemocon/speaker_activity.csv"))
    template = activity_path.with_name("speaker_activity_template.csv")
    template.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["debate_id", "start_sec", "end_sec", "speaker_pid"]).to_csv(template, index=False)
    return template


def main() -> None:
    parser = argparse.ArgumentParser(description="Create K-EmoCon lazy manifests")
    parser.add_argument("--config", default="configs/kemocon_wavlm_dyad_cv.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    speaker_cfg = config.get("speaker_filter", {})
    activity_path = Path(speaker_cfg.get("activity_csv", "data/kemocon/speaker_activity.csv"))
    if speaker_cfg.get("enabled", True) and separated_audio_dir(config) is None and not activity_path.exists() and not speaker_cfg.get("allow_unfiltered_debug", False):
        template = write_activity_template(config)
        print(f"speaker_activity.csv not found: {activity_path}")
        print(f"Generated template: {template}")
        print("Fill the template with real speaker intervals, save it as speaker_activity.csv, then rerun. No formal manifest was generated.")
        return
    summary = write_manifests(config)
    print("Generated data/kemocon/manifests/all.csv, train.csv, val.csv, and test.csv")
    print(f"Split summary: {summary['samples']}; filtered by speaker activity: {summary['filtered_by_speaker_activity']}")


if __name__ == "__main__":
    main()
