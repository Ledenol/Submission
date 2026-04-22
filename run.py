#!/usr/bin/env python3
"""
MLOps-style batch job: rolling-mean signal pipeline for OHLCV data.
Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ── logging ──────────────────────────────────────────────────────────────────

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # file handler – captures everything
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    # console handler – INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ── config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def validate_config(cfg: dict, logger: logging.Logger) -> None:
    required = ["seed", "rolling_window", "signal_column", "close_column"]
    for key in required:
        if key not in cfg:
            logger.error("Missing required config key: %s", key)
            raise KeyError(f"Config missing key: {key}")
    if cfg["rolling_window"] < 2:
        raise ValueError("rolling_window must be >= 2")
    logger.info("Config validated: %s", json.dumps(cfg))


# ── reproducibility ───────────────────────────────────────────────────────────

def set_seeds(seed: int, logger: logging.Logger) -> None:
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global seed set to %d", seed)


# ── data loading ──────────────────────────────────────────────────────────────

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Loading data from: %s", input_path)
    df = pd.read_csv(input_path)
    logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))
    logger.debug("Columns: %s", list(df.columns))
    return df


def validate_data(df: pd.DataFrame, cfg: dict, logger: logging.Logger) -> None:
    close_col = cfg["close_column"]
    if close_col not in df.columns:
        raise ValueError(f"Close column '{close_col}' not found. Available: {list(df.columns)}")
    null_count = df[close_col].isnull().sum()
    if null_count > 0:
        logger.warning("%d null values found in '%s'; they will be skipped in rolling calc.", null_count, close_col)
    logger.info("Data validation passed.")


# ── feature engineering ───────────────────────────────────────────────────────

def compute_rolling_mean(df: pd.DataFrame, cfg: dict, logger: logging.Logger) -> pd.DataFrame:
    close_col = cfg["close_column"]
    window = cfg["rolling_window"]
    col_name = f"rolling_mean_{window}"
    logger.info("Computing rolling mean: window=%d on column='%s'", window, close_col)
    df = df.copy()
    df[col_name] = df[close_col].rolling(window=window, min_periods=window).mean()
    valid = df[col_name].notna().sum()
    logger.info("Rolling mean computed — %d valid rows (first %d are NaN warm-up).", valid, window - 1)
    return df, col_name


# ── signal generation ─────────────────────────────────────────────────────────

def generate_signal(df: pd.DataFrame, cfg: dict, rolling_col: str, logger: logging.Logger) -> pd.DataFrame:
    close_col = cfg["close_column"]
    signal_col = cfg["signal_column"]
    logger.info("Generating binary signal: 1 if %s > %s else 0", close_col, rolling_col)
    df = df.copy()
    df[signal_col] = np.where(
        df[rolling_col].isna(),
        np.nan,
        (df[close_col] > df[rolling_col]).astype(int),
    )
    counts = df[signal_col].value_counts(dropna=True).to_dict()
    logger.info("Signal distribution: %s", counts)
    return df


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame, cfg: dict, rolling_col: str, start_ts: float) -> dict:
    close_col = cfg["close_column"]
    signal_col = cfg["signal_column"]
    signal_series = df[signal_col].dropna()
    close_series = df[close_col].dropna()

    n_total = len(df)
    n_valid = int(signal_series.notna().sum())
    n_signal_1 = int((signal_series == 1).sum())
    n_signal_0 = int((signal_series == 0).sum())

    # simple strategy return: hold when signal==1
    df_valid = df.dropna(subset=[signal_col, close_col]).copy()
    if len(df_valid) > 1:
        df_valid["ret"] = df_valid[close_col].pct_change()
        df_valid["strat_ret"] = df_valid["ret"] * df_valid[signal_col].shift(1)
        cumulative_return = float((1 + df_valid["strat_ret"].fillna(0)).prod() - 1)
        sharpe = float(
            df_valid["strat_ret"].mean() / df_valid["strat_ret"].std() * np.sqrt(252)
            if df_valid["strat_ret"].std() > 0 else 0.0
        )
    else:
        cumulative_return = 0.0
        sharpe = 0.0

    return {
        "run_metadata": {
            "config": cfg,
            "elapsed_seconds": round(time.time() - start_ts, 4),
        },
        "data": {
            "total_rows": n_total,
            "valid_signal_rows": n_valid,
            "warmup_rows": n_total - n_valid,
        },
        "close_stats": {
            "mean": round(float(close_series.mean()), 6),
            "std": round(float(close_series.std()), 6),
            "min": round(float(close_series.min()), 6),
            "max": round(float(close_series.max()), 6),
        },
        "rolling_mean_stats": {
            "window": cfg["rolling_window"],
            "mean": round(float(df[rolling_col].dropna().mean()), 6),
            "std": round(float(df[rolling_col].dropna().std()), 6),
        },
        "signal": {
            "column": signal_col,
            "n_long": n_signal_1,
            "n_flat": n_signal_0,
            "long_fraction": round(n_signal_1 / n_valid, 6) if n_valid else None,
        },
        "strategy": {
            "cumulative_return": round(cumulative_return, 6),
            "annualized_sharpe": round(sharpe, 6),
        },
    }


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLOps rolling-mean signal pipeline")
    p.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    p.add_argument("--config",   required=True, help="Path to YAML config file")
    p.add_argument("--output",   required=True, help="Path for output metrics JSON")
    p.add_argument("--log-file", required=True, help="Path for log file")
    return p.parse_args()


def main() -> None:
    start_ts = time.time()
    args = parse_args()

    # Ensure output directories exist
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(args.log_file)
    logger.info("=== Pipeline START ===")
    logger.info("Args: input=%s | config=%s | output=%s | log=%s",
                args.input, args.config, args.output, args.log_file)

    try:
        # 1. Load & validate config
        cfg = load_config(args.config)
        validate_config(cfg, logger)

        # 2. Reproducibility
        set_seeds(cfg["seed"], logger)

        # 3. Load & validate data
        df = load_data(args.input, logger)
        validate_data(df, cfg, logger)

        # 4. Feature engineering
        df, rolling_col = compute_rolling_mean(df, cfg, logger)

        # 5. Signal generation
        df = generate_signal(df, cfg, rolling_col, logger)

        # 6. Compute metrics
        metrics = compute_metrics(df, cfg, rolling_col, start_ts)

        # 7. Write metrics JSON
        with open(args.output, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Metrics written to: %s", args.output)

        logger.info("=== Pipeline SUCCESS === elapsed=%.3fs", time.time() - start_ts)
        sys.exit(0)

    except Exception as exc:
        logger.exception("Pipeline FAILED: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
