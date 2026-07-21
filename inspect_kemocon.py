from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torchaudio

from speech_branch.audio import _load_audio, wav_info
from speech_branch.kemocon import annotation_paths, list_audio_files, parse_debate_filename, read_annotation, resolve_dataset_paths
from speech_branch.utils import save_json, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit K-EmoCon audio and annotation files")
    parser.add_argument("--config", default="configs/kemocon_wavlm_dyad_cv.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = resolve_dataset_paths(config)
    if not paths["metadata_dir"].exists():
        print(f"ERROR: metadata directory does not exist: {paths['metadata_dir']}")
    audio_rows, annotation_rows, annotations_json = [], [], []
    for audio in list_audio_files(paths["audio_dir"]):
        parsed = parse_debate_filename(audio)
        try:
            waveform, _ = _load_audio(str(audio))
            sample_rate, num_frames, channels = wav_info(audio)
            audio_rows.append({"path": str(audio), **parsed, "sample_rate": sample_rate, "channels": channels, "duration_sec": float(num_frames / sample_rate), "readable": True, "error": ""})
        except Exception as exc:
            audio_rows.append({"path": str(audio), **parsed, "sample_rate": None, "channels": None, "duration_sec": None, "readable": False, "error": str(exc)})
            print(f"ERROR: cannot read {audio}: {exc}")
    perspective = config["dataset"].get("annotation_perspective", "self")
    seen: set[Path] = set()
    for folder_name in ("self_annotations", "partner_annotations", "aggregated_external_annotations", "external_annotations"):
        folder = paths["annotation_root"] / folder_name
        if not folder.exists():
            print(f"ERROR: annotation directory does not exist: {folder}")
            continue
        for path in sorted(folder.glob("*.csv")):
            if path in seen:
                continue
            seen.add(path)
            try:
                table = pd.read_csv(path)
                records, audit = read_annotation(path)
                audit["annotation_folder"] = folder_name
                annotations_json.append(audit)
                annotation_rows.append(audit)
            except Exception as exc:
                print(f"ERROR: {path}: {exc}")
                annotation_rows.append({"path": str(path), "error": str(exc)})
    # Explicitly report files expected for the selected perspective, even if a directory scan found none.
    for audio in list_audio_files(paths["audio_dir"]):
        parsed = parse_debate_filename(audio)
        for pid in (parsed["participant_x"], parsed["participant_y"]):
            expected = annotation_paths(paths["annotation_root"], pid, perspective)
            if not any(path.exists() for path in expected):
                print(f"ERROR: missing selected-perspective annotation for P{pid}: expected P{pid}.external.csv or P{pid}.R*.csv")
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audio_rows).to_csv(report_dir / "kemocon_audio.csv", index=False)
    pd.DataFrame(annotation_rows).to_csv(report_dir / "kemocon_annotations.csv", index=False)
    save_json(report_dir / "kemocon_audit.json", {"audio": audio_rows, "annotations": annotations_json, "dataset_paths": {key: str(value) for key, value in paths.items()}})
    print(f"Wrote {report_dir / 'kemocon_audit.json'}")
    print(f"Wrote {report_dir / 'kemocon_audio.csv'}")
    print(f"Wrote {report_dir / 'kemocon_annotations.csv'}")


if __name__ == "__main__":
    main()
