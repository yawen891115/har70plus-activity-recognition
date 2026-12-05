"""Fast checks on synthetic recordings; the real HAR70+ files are not needed."""

import json

import numpy as np
import onnx
import pandas as pd
import pytest

from har.classical import cross_validate, make_folds, summarize
from har.data import CHANNELS, SUBJECTS, WINDOW, load_all, load_subject
from har.distill import distill
from har.predict import predict

SYNTHETIC_SUBJECTS = tuple(range(501, 508))
CLASS_MEANS = {1: 1.0, 6: 3.0, 7: 5.0}


def write_recordings(directory, subjects=SYNTHETIC_SUBJECTS, rows_per_class=100, seed=0):
    """One CSV per participant: three activities in blocks, each with its own mean acceleration."""
    rng = np.random.default_rng(seed)
    for subject in subjects:
        labels = np.repeat(list(CLASS_MEANS), rows_per_class)
        values = np.array([CLASS_MEANS[c] for c in labels])[:, None] * np.linspace(0.5, 1.5, len(CHANNELS))
        frame = pd.DataFrame(values + rng.normal(0, 0.05, values.shape), columns=CHANNELS)
        frame.insert(0, "timestamp", np.arange(len(labels)))
        frame["label"] = labels
        frame.to_csv(directory / f"{subject}.csv", index=False)


@pytest.fixture
def recordings(tmp_path):
    write_recordings(tmp_path)
    return tmp_path


def test_smoothing_is_a_trailing_mean_that_drops_the_first_readings(tmp_path):
    frame = pd.DataFrame({c: np.arange(10.0) for c in CHANNELS})
    frame.insert(0, "timestamp", np.arange(10))
    frame["label"] = [1] * 6 + [6] * 4
    frame.to_csv(tmp_path / "501.csv", index=False)
    features, labels = load_subject(tmp_path, 501)
    assert len(features) == 10 - (WINDOW - 1)
    assert features[0, 0] == pytest.approx(2.0)      # mean of readings 0..4
    assert features[-1, 0] == pytest.approx(7.0)     # mean of readings 5..9
    assert labels.tolist() == [1, 1] + [6] * 4       # the label of each window's last reading


def test_load_all_keeps_participants_apart(recordings):
    features, labels, ids = load_all(recordings, SYNTHETIC_SUBJECTS)
    per_subject = 300 - (WINDOW - 1)
    assert len(labels) == len(SYNTHETIC_SUBJECTS) * per_subject
    assert np.bincount(ids)[501:508].tolist() == [per_subject] * 7
    assert features.shape[1] == 6


def test_row_folds_cover_every_reading_once(recordings):
    _, labels, ids = load_all(recordings, SYNTHETIC_SUBJECTS)
    folds = make_folds("rows", labels, ids)
    assert len(folds) == 10
    tested = np.concatenate([test for _, test in folds])
    assert sorted(tested) == list(range(len(labels)))


def test_subject_folds_never_split_a_participant(recordings):
    _, labels, ids = load_all(recordings, SYNTHETIC_SUBJECTS)
    folds = make_folds("subjects", labels, ids)
    assert len(folds) == 6
    for train, test in folds:
        assert not set(ids[train]) & set(ids[test])


@pytest.mark.parametrize("protocol", ["rows", "subjects"])
def test_cross_validation_learns_separable_activities(recordings, protocol):
    features, labels, ids = load_all(recordings, SYNTHETIC_SUBJECTS)
    predicted, fold_accuracy = cross_validate("nb", features, labels, ids, protocol)
    summary = summarize(labels, predicted, fold_accuracy)
    assert summary["accuracy"] > 0.95
    assert set(summary["recall_by_activity"]) == {"walking", "standing", "sitting"}
    assert np.array(summary["confusion_matrix"]).sum() == len(labels)


def test_distilled_int8_model_is_small_and_matches_the_teacher(recordings, tmp_path):
    features, labels, ids = load_all(recordings, SYNTHETIC_SUBJECTS)
    train = ids < 505
    out = tmp_path / "model"
    metrics = distill((features[train], labels[train], ids[train]),
                      (features[~train], labels[~train], ids[~train]), out, epochs=300)

    sizes = metrics["model_bytes"]
    assert 0 < sizes["student_int8_onnx"] < sizes["student_fp32_onnx"]
    assert metrics["student_int8"]["accuracy"] > 0.9
    assert metrics["int8_agrees_with_teacher"] > 0.9
    graph = onnx.load(out / "student_int8.onnx").graph
    assert sum(node.op_type == "MatMulInteger" for node in graph.node) == 3
    assert json.loads((out / "labels.json").read_text()) == list(CLASS_MEANS)
    assert (predict(out, features[~train]) == labels[~train]).mean() > 0.9


def test_real_participant_ids():
    assert SUBJECTS == tuple(range(501, 519))
