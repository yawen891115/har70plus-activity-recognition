"""Print the results tables from results/ and models/, and draw the per-activity recall chart.

    python -m har.report
"""

import json
from pathlib import Path

RESULTS = Path("results")
MODEL_NAMES = {"rf": "Random forest (6 trees)", "logistic": "Logistic regression",
               "nb": "Gaussian naive Bayes", "qda": "Quadratic discriminant analysis",
               "mlp": "MLP", "cnn": "CNN", "lstm": "LSTM"}
SENSOR_NAMES = {"back": "Back only", "thigh": "Thigh only", "both": "Back + thigh"}


def load(protocol, model, sensors="both"):
    path = RESULTS / f"{protocol}-{model}-{sensors}.json"
    return json.loads(path.read_text()) if path.exists() else None


def percent(record, key="accuracy"):
    return f"{100 * record[key]:.2f}%" if record else "n/a"


def models_table():
    lines = ["| Model | Readings held out (10-fold CV or 70/30) | Whole participants held out (6-fold) |",
             "|---|---:|---:|"]
    for model, name in MODEL_NAMES.items():
        rows = load("holdout", model) if model in ("mlp", "cnn", "lstm") else load("rows", model)
        lines.append(f"| {name} | {percent(rows)} | {percent(load('subjects', model))} |")
    return "\n".join(lines)


def sensors_table():
    lines = ["| Input | Readings held out | Macro F1 | Whole participants held out |",
             "|---|---:|---:|---:|"]
    for sensors, name in SENSOR_NAMES.items():
        rows, subjects = load("rows", "rf", sensors), load("subjects", "rf", sensors)
        f1 = f"{rows['macro_f1']:.3f}" if rows else "n/a"
        lines.append(f"| {name} | {percent(rows)} | {f1} | {percent(subjects)} |")
    return "\n".join(lines)


def recall_table():
    rows, subjects = load("rows", "rf"), load("subjects", "rf")
    lines = ["| Activity | Readings held out | Whole participants held out |", "|---|---:|---:|"]
    for activity, value in rows["recall_by_activity"].items():
        other = f"{100 * subjects['recall_by_activity'][activity]:.1f}%" if subjects else "n/a"
        lines.append(f"| {activity} | {100 * value:.1f}% | {other} |")
    return "\n".join(lines)


def distillation_table():
    lines = ["| Held out | Teacher RF | Student INT8 | Teacher size | INT8 size |",
             "|---|---:|---:|---:|---:|"]
    for protocol, name in (("rows", "Readings (fold 1 of 10)"), ("subjects", "Four participants")):
        path = Path("models") / protocol / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        sizes = m["model_bytes"]
        lines.append(f"| {name} | {percent(m['teacher'])} | {percent(m['student_int8'])} | "
                     f"{sizes['teacher_joblib'] / 1e6:.1f} MB | {sizes['student_int8_onnx'] / 1e3:.1f} KB |")
    return "\n".join(lines)


def plot_recall(path=RESULTS / "sensor-recall.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    records = {s: load("rows", "rf", s) for s in SENSOR_NAMES}
    if not all(records.values()):
        return
    activities = list(records["both"]["recall_by_activity"])
    x, width = np.arange(len(activities)), 0.27
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (sensors, record) in enumerate(records.items()):
        ax.bar(x + (i - 1) * width, [100 * record["recall_by_activity"][a] for a in activities], width,
               label=SENSOR_NAMES[sensors])
    ax.set_xticks(x, activities, rotation=20, ha="right")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="center", bbox_to_anchor=(0.37, 0.62))   # the empty middle of the chart
    ax.set_title("Random forest, per-activity recall (readings held out)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    for title, table in (("Models", models_table()), ("Sensors", sensors_table()),
                         ("Per-activity recall (random forest, both sensors)", recall_table()),
                         ("Distillation", distillation_table())):
        print(f"### {title}\n\n{table}\n")
    plot_recall()


if __name__ == "__main__":
    main()
