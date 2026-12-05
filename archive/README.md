# Archive: the original study code

Scripts and notebooks from the 2023–24 study, kept as written (Chinese comments included) so that every figure in the
paper can be traced to code. Nothing here is imported by `har/`, which reruns the main experiments. These files
point at the research machine's local paths and were not rerun for this repository.

| Path | Contents |
|---|---|
| `scripts/classical/` | One script per classical model (logistic regression, naive Bayes, QDA, LDA, KNN, SVM, decision tree, random forest) |
| `scripts/neural/` | MLP, CNN, LSTM and CNN-LSTM |
| `scripts/preprocessing/`, `scripts/exploratory/` | Feature engineering, filtering, box-plot outlier checks, VIF and descriptive statistics |
| `notebooks/` | Six notebooks; saved outputs that contain individual readings were removed |
| `notes/` | Metric formulas (Chinese) |
| `source-manifest.tsv` | Original file name, file here, and SHA-256 before and after |

`har/` uses only the five-reading moving average from this code. The outlier checks, filtering and VIF analysis were
exploratory and do not feed the reported models.
