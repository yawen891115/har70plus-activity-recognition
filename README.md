# HAR70+ activity recognition

Code for **Tri-axial Accelerometer Data-driven Senior Activity Recognition: Multi-class Machine Learning
Approaches** (Zheng & Wei, IEEE ICID 2024, [paper](https://doi.org/10.1109/ICID64166.2024.11024862)). It classifies
seven activities from two accelerometers, lower back and right thigh, worn by 18 adults aged 70–95
([HAR70+](https://doi.org/10.24432/C5CW3D): 2,259,597 readings at 50 Hz).

## Results

Rerun on 2026-12-05 with all 18 participants; every channel is smoothed with a trailing mean over five readings.
**Readings held out** is the study's protocol: shuffled 10-fold CV (70/30 split for the neural models), so one
person's readings sit on both sides of the split. **Participants held out** keeps whole people apart (6 folds, three
people each).

| Model | Readings held out | Participants held out |
|---|---:|---:|
| Random forest (6 trees) | 94.27% | 80.18% |
| Logistic regression | 76.73% | 75.76% |
| Gaussian naive Bayes | 82.90% | 81.82% |
| Quadratic discriminant analysis | 84.30% | 83.69% |
| MLP | 92.92% | not run |
| CNN | 92.73% | not run |
| LSTM | 92.03% | not run |

| Random forest input | Readings held out | Macro F1 | Participants held out |
|---|---:|---:|---:|
| Back only | 85.21% | 0.526 | 67.43% |
| Thigh only | 87.70% | 0.534 | 73.78% |
| Back + thigh | 94.27% | 0.677 | 80.18% |

![Per-activity recall of the random forest for back, thigh and both sensors](results/sensor-recall.png)

- **Shuffled CV flatters flexible models.** The forest loses 14 points when it meets new people; the low-capacity
  models lose about one.
- **Two sensors beat either alone** under both protocols.
- **Sitting and lying are easy; shuffling and stairs are not.** Recall is about 99.9% for sitting and lying, but only
  13–24% for shuffling and stairs, which are mostly labeled walking; with new people, shuffling recall is 4%.
  Walking is nearly half of all readings, so accuracy hides this: macro F1 is 0.68.

## Distilled model for CPU

A small MLP trained to reproduce the forest's class probabilities, quantized to INT8 and run with ONNX Runtime.

| Held out | Teacher forest | INT8 student | Forest size | Student size |
|---|---:|---:|---:|---:|
| 1 of 10 reading folds | 94.23% | 92.68% | 134.4 MB | 6.2 KB |
| Four whole participants | 77.34% | 79.52% | 97.8 MB | 6.2 KB |

```bash
pip install -e ".[onnx]"
python -m har.predict data/raw/504.csv --limit 8     # classify the first readings of one recording
```

## Reproduce

```bash
pip install -e ".[onnx,dev]"                     # add ",neural" for TensorFlow, ",report" for the chart
python data/prepare.py                           # downloads HAR70+ (CC BY 4.0) and checks every file's hash
python -m har.classical --models rf logistic nb qda --protocol rows
python -m har.classical --models rf logistic nb qda --protocol subjects
python -m har.classical --models rf --sensors back thigh --protocol rows
python -m har.classical --models rf --sensors back thigh --protocol subjects
python -m har.neural mlp cnn lstm
python -m har.distill --protocol subjects --out models/subjects
python -m har.report                             # prints the tables above
pytest                                           # 8 tests on synthetic recordings, no dataset needed
```

The forest takes about 2.5 minutes per 10-fold run and the LSTM about 11 minutes on two CPU cores. Each run writes
one JSON to `results/` with its accuracies, per-activity recall, confusion matrix, fold scores and library versions.

## Layout

| Path | Contents |
|---|---|
| `har/` | Data loading, classical CV, neural models, distillation, prediction, report |
| `results/`, `models/` | Experiment records and the INT8 ONNX students |
| `data/` | Download script, per-participant SHA-256 manifest, [dataset notes](data/README.md) |
| `tests/` | Smoothing, fold splits, metrics and the distillation round trip |
| `archive/` | The original 2023–24 scripts and notebooks, unchanged; see [archive/README.md](archive/README.md) |

HAR70+ was provided by Aleksej Logacjov and Astrid Ustad under CC BY 4.0. Cite the study with [CITATION.cff](CITATION.cff).
