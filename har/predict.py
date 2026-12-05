"""Classify one HAR70+ recording with the INT8 student and print one activity per reading.

    python -m har.predict data/raw/504.csv --limit 8
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from har.data import ACTIVITIES, WINDOW, load_subject


def predict(model_dir, features):
    """Activity ids for smoothed six-channel features, from the INT8 graph in `model_dir`."""
    model_dir = Path(model_dir)
    classes = np.array(json.loads((model_dir / "labels.json").read_text()))
    session = ort.InferenceSession(str(model_dir / "student_int8.onnx"),
                                   providers=["CPUExecutionProvider"])
    scores = session.run(["scores"], {"features": np.asarray(features, dtype=np.float32)})[0]
    return classes[scores.argmax(axis=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="a participant CSV such as data/raw/504.csv")
    parser.add_argument("--model-dir", type=Path, default=Path("models/subjects"))
    parser.add_argument("--limit", type=int, help="print only the first N readings")
    args = parser.parse_args()

    features, labels = load_subject(args.recording.parent, args.recording.stem)
    predicted = predict(args.model_dir, features[:args.limit])
    print("row,activity")
    for row, activity in enumerate(predicted, start=WINDOW - 1):  # readings are numbered from the CSV's row 0
        print(f"{row},{ACTIVITIES[int(activity)]}")
    shown = len(predicted)
    accuracy = (predicted == labels[:shown]).mean()
    print(f"accuracy on these {shown:,} readings: {accuracy:.2%}", file=sys.stderr)


if __name__ == "__main__":
    main()
