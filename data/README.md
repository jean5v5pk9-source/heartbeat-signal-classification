# Dataset placement

The raw dataset is intentionally not committed because `train.csv` is about 259 MB and exceeds GitHub's 100 MB per-file limit.

Place the supplied files here before running the project:

```text
data/train.csv
data/testA.csv
data/sample_submit.csv
```

Expected shapes:

- `train.csv`: 100,000 rows and 205 columns;
- `testA.csv`: 20,000 rows and 205 columns;
- four target classes: 0, 1, 2 and 3.

Feature arrays under `data/cache/` are generated automatically and are also excluded from Git.
