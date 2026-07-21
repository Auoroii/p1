from __future__ import annotations


JOINT_LABEL_NAMES = {
    0: "LALV",
    1: "LAHV",
    2: "HALV",
    3: "HAHV",
}
JOINT_LABEL_ORDER = [JOINT_LABEL_NAMES[index] for index in range(4)]


def joint_label(arousal: int, valence: int) -> int:
    arousal, valence = int(arousal), int(valence)
    if arousal not in (0, 1) or valence not in (0, 1):
        raise ValueError(f"joint labels require binary arousal and valence, got {arousal}, {valence}")
    # Canonical order: LALV, LAHV, HALV, HAHV.
    return 2 * arousal + valence
