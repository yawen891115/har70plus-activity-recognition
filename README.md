# HAR70+ activity recognition

Code for **Tri-axial Accelerometer Data-driven Senior Activity Recognition: Multi-class Machine Learning
Approaches** (Zheng & Wei, IEEE ICID 2024, [paper](https://doi.org/10.1109/ICID64166.2024.11024862)): seven
activities from two accelerometers, lower back and right thigh, worn by 18 adults aged 70–95
([HAR70+](https://doi.org/10.24432/C5CW3D), 2,259,597 readings at 50 Hz).

## Results

Rerun on 2026-12-05, all 18 participants, channels smoothed with a trailing mean over five readings.
**Readings held out** is the study's protocol (shuffled 10-fold CV; 70/30 split for the neural models): one person's
readings land on both sides. **Participants held out** keeps people apart (6 folds, three people each).

| Model | Readings held out | Participants held out |
|---|---:|---:|
| Random forest (6 trees) | 94.27% | 80.18% |
| Logistic regression | 76.73% | 75.76% |
| Gaussian naive Bayes | 82.90% | 81.82% |
| Quadratic discriminant analysis | 84.30% | 83.69% |
| MLP / CNN / LSTM | 92.92% / 92.73% / 92.03% | not run |

| Random forest input | Readings held out | Macro F1 | Participants held out |
|---|---:|---:|---:|
| Back only | 85.21% | 0.526 | 67.43% |
| Thigh only | 87.70% | 0.534 | 73.78% |
| Back + thigh | 94.27% | 0.677 | 80.18% |

![Per-activity recall of the random forest for back, thigh and both sensors](results/sensor-recall.png)

- **Shuffled CV flatters flexible models:** the forest loses 14 points on new people, the simple models about one.
- **Two sensors beat either alone** under both protocols.
- **Sitting and lying are easy, shuffling and stairs are not.** Recall is 13–24% for those three (mostly labeled
  walking) and 2–4% on new people. Walking is nearly half of all readings, so accuracy hides it; macro F1 is 0.68.

## Distilled model for CPU

An MLP trained to reproduce the forest's class probabilities, quantized to INT8 and run with ONNX Runtime.

| Held out | Teacher forest | INT8 student | Forest size | Student size |
|---|---:|---:|---:|---:|
| 1 of 10 reading folds | 94.23% | 92.68% | 134.4 MB | 6.2 KB |
| Four whole participants | 77.34% | 79.52% | 97.8 MB | 6.2 KB |

`python -m har.predict data/raw/504.csv --limit 8` classifies the first readings of one recording (needs `pip install -e ".[onnx]"`).

## Reproduce

```bash
pip install -e ".[onnx,dev]"                     # add ",neural" for TensorFlow, ",report" for the chart
python data/prepare.py                           # downloads HAR70+ (CC BY 4.0), checks every file's hash
python -m har.classical --models rf logistic nb qda --protocol rows        # or --protocol subjects
python -m har.classical --models rf --sensors back thigh --protocol rows   # or --protocol subjects
python -m har.neural mlp cnn lstm
python -m har.distill --protocol subjects --out models/subjects
python -m har.report                             # prints the tables above
pytest                                           # 8 tests on synthetic recordings
```

On two CPU cores the forest takes about 2.5 minutes per run and the LSTM about 11. Each run writes a JSON to
`results/` (accuracies, per-activity recall, confusion matrix, fold scores, library versions).

`har/` is the package, `data/` the download script with a per-participant SHA-256 [manifest](data/README.md), and
[`archive/`](archive/README.md) the original 2023–24 scripts and notebooks, unchanged.
HAR70+ was provided by Aleksej Logacjov and Astrid Ustad under CC BY 4.0; cite the study with [CITATION.cff](CITATION.cff).
