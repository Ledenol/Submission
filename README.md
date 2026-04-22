# MLOps Batch Signal Pipeline

A minimal, production-style batch job that ingests OHLCV data, computes a
rolling-mean signal, and emits structured metrics — all fully reproducible and
Dockerized.

---

## Project layout

```
.
├── run.py            ← pipeline entry point
├── config.yaml       ← all tuneable knobs (seed, window, column names)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── generate_data.py  ← helper: generate synthetic data.csv
└── README.md
```

---

## Quick start (local)

```bash
# 1. Install deps (Python 3.10+)
pip install -r requirements.txt

# 2. Generate synthetic data (10 000-row OHLCV CSV)
python generate_data.py        # → data.csv

# 3. Run the pipeline
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

Outputs:
| File | Contents |
|------|----------|
| `metrics.json` | Machine-readable metrics (signal stats, strategy return, Sharpe) |
| `run.log`      | Structured timestamped log of every pipeline stage |

---

## Quick start (Docker — one command)

```bash
# Build + run
docker compose up --build

# Outputs land in ./out/
cat out/metrics.json
cat out/run.log
```

Or without Compose:
```bash
mkdir -p out
docker build -t signal-pipeline .
docker run --rm \
  -v "$(pwd):/data:ro" \
  -v "$(pwd)/out:/out" \
  signal-pipeline
```

---

## Configuration (`config.yaml`)

| Key | Default | Description |
|-----|---------|-------------|
| `seed` | `42` | Global RNG seed for reproducibility |
| `close_column` | `close` | CSV column used for price |
| `signal_column` | `signal` | Name of the generated binary column |
| `rolling_window` | `20` | Look-back bars for the rolling mean |

All knobs live in `config.yaml` — **no hard-coded values in code**.

---

## Signal logic

```
rolling_mean[t] = mean(close[t-window+1 : t])
signal[t]       = 1  if close[t] > rolling_mean[t]  (long)
                  0  otherwise                        (flat)
                  NaN for the first (window-1) warm-up rows
```

---

## Metrics schema (`metrics.json`)

```jsonc
{
  "run_metadata": { "config": {...}, "elapsed_seconds": 0.42 },
  "data":         { "total_rows": 10000, "valid_signal_rows": 9981, "warmup_rows": 19 },
  "close_stats":  { "mean": ..., "std": ..., "min": ..., "max": ... },
  "rolling_mean_stats": { "window": 20, "mean": ..., "std": ... },
  "signal":       { "n_long": 5012, "n_flat": 4969, "long_fraction": 0.502 },
  "strategy":     { "cumulative_return": 0.084, "annualized_sharpe": 1.23 }
}
```

---

## Reproducibility guarantee

Every run with the same `config.yaml` and `data.csv` produces **bit-for-bit
identical** `metrics.json`.  The seed controls all NumPy/random operations;
no other randomness is introduced.

---

## Extending

* **Different signal**: swap `generate_signal()` in `run.py`.
* **More features**: add new `compute_*` functions, each accepting `(df, cfg, logger)`.
* **CI**: `python run.py ...` exits `0` on success, `1` on any error — CI-friendly.
