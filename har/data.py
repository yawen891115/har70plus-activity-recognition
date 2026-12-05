"""Load the HAR70+ recordings and build the features used in the study."""

from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"]
SENSORS = {"back": [0, 1, 2], "thigh": [3, 4, 5], "both": [0, 1, 2, 3, 4, 5]}
SUBJECTS = tuple(range(501, 519))
ACTIVITIES = {1: "walking", 3: "shuffling", 4: "ascending stairs", 5: "descending stairs",
              6: "standing", 7: "sitting", 8: "lying"}
WINDOW = 5  # the study smooths every channel with a trailing mean over 5 readings (0.1 s at 50 Hz)


def load_subject(data_dir, subject):
    """Smoothed features and labels of one recording.

    The first WINDOW - 1 readings have no complete window and are dropped. Each reading keeps the
    label of the last reading in its window.
    """
    frame = pd.read_csv(Path(data_dir) / f"{subject}.csv", usecols=CHANNELS + ["label"])
    features = frame[CHANNELS].rolling(WINDOW).mean().iloc[WINDOW - 1:].to_numpy()
    labels = frame["label"].iloc[WINDOW - 1:].to_numpy()
    return features, labels


def load_all(data_dir, subjects=SUBJECTS):
    """Features, labels and participant ids of the given participants, one row per smoothed reading."""
    parts = [load_subject(data_dir, subject) for subject in subjects]
    features = np.concatenate([x for x, _ in parts])
    labels = np.concatenate([y for _, y in parts])
    ids = np.concatenate([np.full(len(y), s, dtype=np.int16) for s, (_, y) in zip(subjects, parts)])
    return features, labels, ids
