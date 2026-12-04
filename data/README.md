# `data/` — measured dataset (not tracked in git)

The raw measurement files are **not** committed to the repository because they are
too large for GitHub (the trace set alone is ~1.2 GB). The `.gitignore` excludes
`*.npy` / `*.npz` here.

To run the experiments and regenerate the caches, place the following files in this
folder:

| File | Shape / format | Description |
|------|----------------|-------------|
| `trace_set_10k.npy` | `(10000, 15000)` float64 | 10,000 measured power traces (round 0 ARK + round 1 + start of round 2) |
| `overview_trace.npy` | 1-D float | full ten-round overview capture (≈ averaged) |
| `plaintext_new.txt`  | 10,000 lines of 32 hex chars | the plaintext used for each trace |

Fixed AES-128 key for this dataset:

```
CAFEBABEDEADBEAFCAFEBABEDEADBEAF
```

Without these files the library code still imports, but the scripts that read the
dataset (profiling, demo pre-compute, the data-augmentation experiment) cannot run.
The small pre-trained device profiles in [`../profiles/`](../profiles) are committed,
so parts of the pipeline that only need the learned model can run without the raw data.
