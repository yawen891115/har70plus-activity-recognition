"""Distill the six-tree random forest into a small MLP and export it as an INT8 ONNX graph.

The student is trained to reproduce the forest's class probabilities. Two ways to hold out data:

  subjects  four participants (504, 508, 512, 516) are never used for training
  rows      fold 1 of the study's shuffled 10-fold split (a person's readings are on both sides)

    python -m har.distill --protocol subjects --out models/subjects
"""

import argparse
import json
import platform
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import sklearn
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from har.data import CHANNELS, load_all

TEST_SUBJECTS = (504, 508, 512, 516)
BATCH = 4096


def split(protocol, labels, subject_ids):
    """Indices of the training and the test readings."""
    if protocol == "rows":
        return next(iter(KFold(n_splits=10, shuffle=True, random_state=42).split(labels)))
    held_out = np.isin(subject_ids, TEST_SUBJECTS)
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


def fit_student(features, probabilities, epochs, seed):
    """A (64, 32) ReLU MLP that regresses the teacher's class probabilities on standardized features."""
    scaler = StandardScaler().fit(features)
    student = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                           batch_size=1024, learning_rate_init=0.001, max_iter=epochs, tol=0.0,
                           n_iter_no_change=epochs, random_state=seed)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # every run stops at max_iter on purpose
        student.fit(scaler.transform(features), probabilities)
    return scaler, student


def export_onnx(path, scaler, student):
    """Standardization followed by the affine layers, written as a plain ONNX graph."""
    initializers, nodes = [], []

    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name))
        return name

    nodes.append(helper.make_node("Sub", ["features", constant("mean", scaler.mean_)], ["centered"]))
    nodes.append(helper.make_node("Div", ["centered", constant("scale", scaler.scale_)], ["standardized"]))
    current = "standardized"
    layers = list(zip(student.coefs_, student.intercepts_))
    for i, (weight, bias) in enumerate(layers):
        last = i == len(layers) - 1
        affine = "scores" if last else f"affine_{i}"
        nodes.append(helper.make_node("MatMul", [current, constant(f"w{i}", weight)], [f"matmul_{i}"]))
        nodes.append(helper.make_node("Add", [f"matmul_{i}", constant(f"b{i}", bias)], [affine]))
        if not last:
            current = f"hidden_{i}"
            nodes.append(helper.make_node("Relu", [affine], [current]))
    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, len(CHANNELS)])]
    outputs = [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [None, layers[-1][0].shape[1]])]
    graph = helper.make_graph(nodes, "har70_mlp", inputs, outputs, initializers)
    model = helper.make_model(graph, producer_name="har70plus-activity-recognition",
                              opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def quantize_int8(fp32_path, int8_path, expected_layers):
    """Dynamic INT8 quantization of every matrix multiplication."""
    quantize_dynamic(str(fp32_path), str(int8_path), op_types_to_quantize=["MatMul"],
                     weight_type=QuantType.QInt8, per_channel=True)
    quantized = onnx.load(int8_path)
    onnx.checker.check_model(quantized)
    integer_layers = sum(node.op_type == "MatMulInteger" for node in quantized.graph.node)
    if integer_layers != expected_layers:
        raise RuntimeError("Quantization did not cover every matrix multiplication")


def onnx_scores(path, features):
    """Class scores from ONNX Runtime on one CPU thread."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    features = features.astype(np.float32)
    return np.vstack([session.run(["scores"], {"features": features[i:i + BATCH]})[0]
                      for i in range(0, len(features), BATCH)])


def evaluate(labels, predicted, classes, subject_ids):
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", labels=classes, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
        "accuracy_by_participant": {str(s): float(accuracy_score(labels[subject_ids == s],
                                                                 predicted[subject_ids == s]))
                                    for s in np.unique(subject_ids)},
    }


def distill(train, test, out, epochs=12, seed=42):
    """Fit teacher and student on `train`, export both ONNX graphs and evaluate everything on `test`.

    `train` and `test` are (features, labels, participant ids). Writes student_int8.onnx, labels.json
    and metrics.json to `out` and returns the metrics.
    """
    started = time.time()
    (x_train, y_train, _), (x_test, y_test, test_ids) = train, test
    teacher = RandomForestClassifier(n_estimators=6, criterion="gini", random_state=seed, n_jobs=2)
    teacher.fit(x_train, y_train)
    classes = teacher.classes_
    if not np.isin(y_test, classes).all():
        raise ValueError("A test label never occurs in the training data")
    teacher_predicted = teacher.predict(x_test)
    scaler, student = fit_student(x_train, teacher.predict_proba(x_train), epochs, seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    int8_path = out / "student_int8.onnx"
    with tempfile.TemporaryDirectory() as tmp:
        fp32_path, teacher_path = Path(tmp) / "student_fp32.onnx", Path(tmp) / "teacher.joblib"
        export_onnx(fp32_path, scaler, student)
        quantize_int8(fp32_path, int8_path, expected_layers=len(student.coefs_))
        joblib.dump(teacher, teacher_path, compress=0)
        sizes = {"teacher_joblib": teacher_path.stat().st_size,
                 "student_fp32_onnx": fp32_path.stat().st_size,
                 "student_int8_onnx": int8_path.stat().st_size}
        fp32_scores = onnx_scores(fp32_path, x_test)
    with threadpool_limits(limits=1):
        reference = student.predict(scaler.transform(x_test))
    np.testing.assert_allclose(fp32_scores, reference, atol=1e-3)  # the export reproduces the student
    fp32_predicted = classes[fp32_scores.argmax(axis=1)]
    int8_predicted = classes[onnx_scores(int8_path, x_test).argmax(axis=1)]

    (out / "labels.json").write_text(json.dumps(classes.tolist()) + "\n")
    metrics = {
        "train_readings": int(len(y_train)), "test_readings": int(len(y_test)),
        "test_participants": np.unique(test_ids).tolist(), "epochs": epochs, "seed": seed,
        "model_bytes": sizes,
        "teacher_to_int8_size_ratio": sizes["teacher_joblib"] / sizes["student_int8_onnx"],
        "teacher": evaluate(y_test, teacher_predicted, classes, test_ids),
        "student_fp32": evaluate(y_test, fp32_predicted, classes, test_ids),
        "student_int8": evaluate(y_test, int8_predicted, classes, test_ids),
        "int8_agrees_with_teacher": float((int8_predicted == teacher_predicted).mean()),
        "seconds": round(time.time() - started),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--protocol", choices=("subjects", "rows"), default="subjects")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    features, labels, subject_ids = load_all(args.data_dir)
    train_idx, test_idx = split(args.protocol, labels, subject_ids)
    print(f"{len(train_idx):,} training and {len(test_idx):,} test readings ({args.protocol})", flush=True)
    metrics = distill((features[train_idx], labels[train_idx], subject_ids[train_idx]),
                      (features[test_idx], labels[test_idx], subject_ids[test_idx]),
                      args.out or Path("models") / args.protocol, args.epochs, args.seed)
    sizes = metrics["model_bytes"]
    print(f"teacher {metrics['teacher']['accuracy']:.4f} ({sizes['teacher_joblib']:,} B) | "
          f"INT8 student {metrics['student_int8']['accuracy']:.4f} ({sizes['student_int8_onnx']:,} B)")


if __name__ == "__main__":
    main()
