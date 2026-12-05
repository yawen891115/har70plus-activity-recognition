"""Train the study's three Keras models on a 70/30 split of smoothed readings.

The split is by reading, as in the study, so a person's readings are on both sides. Layers, epochs, batch
sizes and split seeds follow the archived notebook (archive/notebooks/neural-models.ipynb).

    python -m har.neural mlp cnn lstm
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

from har.classical import summarize  # noqa: E402
from har.data import SUBJECTS, load_all  # noqa: E402

SPLIT_SEEDS = {"mlp": 42, "cnn": 15, "lstm": 42}
BATCH_SIZES = {"mlp": 32, "cnn": 64, "lstm": 64}


def build(name, n_classes):
    """The architecture of one model, as in the notebook."""
    from tensorflow import keras
    from tensorflow.keras import layers

    if name == "mlp":
        stack = [keras.Input((6,)), layers.Dense(64, activation="relu"),
                 layers.Dense(64, activation="relu")]
    elif name == "cnn":  # each reading is laid out as 2 sensors x 3 axes
        stack = [keras.Input((2, 3, 1)), layers.ZeroPadding2D((1, 1)),
                 layers.Conv2D(32, (2, 2), activation="relu"), layers.MaxPooling2D((1, 1)),
                 layers.Flatten(), layers.Dense(64, activation="relu")]
    else:  # lstm: one time step per reading
        stack = [keras.Input((1, 6)), layers.LSTM(128, return_sequences=True), layers.Dropout(0.5),
                 layers.LSTM(64), layers.Dropout(0.5)]
    model = keras.Sequential(stack + [layers.Dense(n_classes, activation="softmax")])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def reshape(name, features):
    if name == "cnn":
        return features.reshape(-1, 2, 3, 1)
    return features[:, None, :] if name == "lstm" else features


def train_and_score(name, features, labels, epochs=10):
    from tensorflow import keras
    from tensorflow.keras.utils import to_categorical

    encoder = LabelEncoder().fit(labels)
    encoded = encoder.transform(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        features, encoded, test_size=0.3, random_state=SPLIT_SEEDS[name])
    model = build(name, len(encoder.classes_))
    fit_options = {"epochs": epochs, "batch_size": BATCH_SIZES[name], "verbose": 2}
    if name == "mlp":
        fit_options["validation_split"] = 0.2
    if name == "lstm":
        fit_options.update(validation_split=0.2,
                           callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5)])
    history = model.fit(reshape(name, x_train), to_categorical(y_train), **fit_options)
    predicted = model.predict(reshape(name, x_test), batch_size=4096, verbose=0).argmax(axis=1)
    epochs_run = len(history.history["loss"])
    return encoder.classes_[y_test], encoder.classes_[predicted], epochs_run, model.count_params()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("models", nargs="+", choices=SPLIT_SEEDS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    import tensorflow as tf

    features, labels, _ = load_all(args.data_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        print(f"holdout | {name}", flush=True)
        started = time.time()
        actual, predicted, epochs_run, parameters = train_and_score(name, features, labels, args.epochs)
        record = {
            "protocol": "holdout", "model": name, "sensors": "both", "participants": list(SUBJECTS),
            "readings": int(len(labels)), "test_readings": int(len(actual)), "split_seed": SPLIT_SEEDS[name],
            "epochs_run": epochs_run, "parameters": parameters, "seconds": round(time.time() - started),
            "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                         "numpy": np.__version__},
            **summarize(actual, predicted, []),
        }
        path = args.out / f"holdout-{name}-both.json"
        path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"  accuracy {record['accuracy']:.4f}, macro F1 {record['macro_f1']:.4f} -> {path}", flush=True)


if __name__ == "__main__":
    main()
