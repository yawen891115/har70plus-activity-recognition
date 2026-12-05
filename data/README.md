# HAR70+ recordings

[HAR70+](https://doi.org/10.24432/C5CW3D) (Logacjov and Ustad, CC BY 4.0): two synchronized triaxial Axivity AX3
accelerometers, lower back and right thigh, on 18 older adults at a nominal 50 Hz. One CSV per participant (IDs 501–518)
with columns `timestamp`, `back_x/y/z`, `thigh_x/y/z` (in g) and `label`.

```sh
python data/prepare.py                              # download the UCI archive (42 MiB), install and verify 18 CSVs
python data/prepare.py --archive /path/to/HAR.zip   # offline, from the original or the UCI ZIP
python data/prepare.py --verify --output data/raw   # check an existing folder
```

[`manifest.csv`](manifest.csv) records each file's size, SHA-256, row count, class counts and timing gaps. All 18 files
match the UCI download byte for byte; across the 2,259,597 rows every field is present, every channel finite and
timestamps strictly increase within each participant. Timing keeps its original jitter and gaps.

| Label | Activity | Readings |
|---:|---|---:|
| 1 | Walking | 1,079,312 |
| 3 | Shuffling | 66,058 |
| 4 | Ascending stairs | 4,560 |
| 5 | Descending stairs | 4,978 |
| 6 | Standing | 418,055 |
| 7 | Sitting | 483,452 |
| 8 | Lying | 203,182 |
