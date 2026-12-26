"""Orchestrator to build and validate the integrated XAU/USD + GDELT M15 dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_CONFIG,
    PipelineConfig,
    decay_factor_per_step,
    sentiment_col_name,
)
from .time_decay import merge_xau_with_time_decay
from .xau_preprocess import load_and_preprocess_xau


def _compute_split_boundaries(
    df: pd.DataFrame,
    train_ratio: float = DEFAULT_CONFIG.train_ratio,
    val_ratio: float = DEFAULT_CONFIG.val_ratio,
) -> dict[str, dict[str, Any]]:
    """Compute informational chronological 80/10/10 split bounds (no scaler fit)."""
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    splits: dict[str, dict[str, Any]] = {}
    for name, sl in (
        ("train", slice(0, train_end)),
        ("val", slice(train_end, val_end)),
        ("test", slice(val_end, n)),
    ):
        part = df.iloc[sl]
        splits[name] = {
            "rows": int(len(part)),
            "ratio_pct": round(len(part) / n * 100.0, 2) if n > 0 else 0.0,
            "start_utc": part["Timestamp"].min().isoformat() if len(part) else None,
            "end_utc": part["Timestamp"].max().isoformat() if len(part) else None,
        }
    return splits


def _extract_sample_table(df: pd.DataFrame, n_rows: int = 5) -> list[dict[str, Any]]:
    """Extract a Bab 3 Table 3.10 sample starting from the first candle with news."""
    news_indices = df.index[df["news_count"] > 0]
    if len(news_indices) == 0:
        sample = df.head(n_rows)
    else:
        start_pos = int(news_indices[0])
        sample = df.iloc[start_pos : start_pos + n_rows]

    cols = [
        "Timestamp",
        "rtO",
        "rtH",
        "rtL",
        "rtC",
        "vt",
        "news_count",
        "sum_si_new",
        "S_total_1h",
        "S_total_4h",
        "S_total_12h",
        "target_rt_plus_1",
    ]
    available = [c for c in cols if c in sample.columns]
    records: list[dict[str, Any]] = []
    for row in sample.loc[:, available].to_dict(orient="records"):
        rec = dict(row)
        if "Timestamp" in rec and hasattr(rec["Timestamp"], "isoformat"):
            rec["Timestamp"] = rec["Timestamp"].isoformat()
        records.append(rec)
    return records


def validate_integrated_dataset(
    df: pd.DataFrame,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    """Run strict post-build assertions on the integrated dataset."""
    if df.empty:
        raise AssertionError("Integrated dataset is empty.")

    numeric_cols = [c for c in df.columns if c not in ("Timestamp", "segment_id")]
    if df.isna().any().any():
        bad = df.isna().sum()
        bad = bad[bad > 0].to_dict()
        raise AssertionError(f"NaN values detected in integrated dataset: {bad}")

    if not np.isfinite(df.loc[:, numeric_cols].to_numpy(dtype=np.float64)).all():
        raise AssertionError("Inf values detected in integrated dataset.")

    if not df["Timestamp"].is_monotonic_increasing or df["Timestamp"].duplicated().any():
        raise AssertionError("Timestamps must be strictly increasing without duplicates.")

    gap_td = pd.Timedelta(hours=cfg.gap_threshold_hours)
    intra_diffs = df.groupby("segment_id")["Timestamp"].diff().dropna()
    if (intra_diffs > gap_td).any():
        raise AssertionError(
            f"Found intra-segment gap {intra_diffs.max()} > {gap_td}."
        )

    reconstructed = df["Close"].to_numpy(dtype=np.float64) * np.exp(
        df["target_rt_plus_1"].to_numpy(dtype=np.float64)
    )
    if not np.allclose(
        reconstructed,
        df["Close_next"].to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    ):
        raise AssertionError("Target log-return reconstruction failed Close_next check.")

    for h in cfg.half_lives_hours:
        col = sentiment_col_name(h)
        if col not in df.columns:
            raise AssertionError(f"Missing expected sentiment column '{col}'.")
        _, decay = decay_factor_per_step(h, dt_minutes=cfg.dt_minutes)
        if not (0.0 < decay < 1.0):
            raise AssertionError(f"Invalid decay factor {decay} for H={h}h.")


def build_and_save_dataset(
    data_dir: str | Path = DEFAULT_CONFIG.drive_data_dir,
    xau_filename: str = DEFAULT_CONFIG.xau_filename,
    sentiment_filename: str = DEFAULT_CONFIG.gdelt_sentiment_filename,
    output_dataset_filename: str = DEFAULT_CONFIG.output_dataset_filename,
    output_summary_filename: str = DEFAULT_CONFIG.output_summary_filename,
    start_utc: str | None = DEFAULT_CONFIG.start_utc,
    end_utc: str | None = DEFAULT_CONFIG.end_utc,
    cfg: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build, validate, and save the integrated XAU/USD + GDELT M15 dataset."""
    root = Path(data_dir)
    xau_path = root / xau_filename
    sentiment_path = root / sentiment_filename
    out_parquet = root / output_dataset_filename
    out_summary = root / output_summary_filename

    if not sentiment_path.exists():
        raise FileNotFoundError(
            f"FinBERT sentiment parquet not found: {sentiment_path}. "
            "Run finbert_scoring.py first."
        )

    print(f"[1/4] Preprocessing XAU/USD M15 from: {xau_path}")
    df_xau, xau_stats = load_and_preprocess_xau(
        xau_path=xau_path,
        gap_threshold_hours=cfg.gap_threshold_hours,
        start_utc=start_utc,
        end_utc=end_utc,
        window_candidates=cfg.window_candidates,
    )
    print(
        f"      Raw: {xau_stats['raw_rows']:,} | Flat dropped: {xau_stats['flat_candles_dropped']} | "
        f"Gap breaks >{cfg.gap_threshold_hours:g}h: {xau_stats['gap_breaks_gt_threshold_full_data']:,} | "
        f"Final: {xau_stats['final_rows']:,} rows ({xau_stats['segment_count']:,} segments)"
    )

    print(f"[2/4] Loading GDELT FinBERT sentiment from: {sentiment_path}")
    df_news = pd.read_parquet(sentiment_path, columns=["TIMESTAMP_UTC", "Skor_Si"])
    print(f"      Loaded {len(df_news):,} scored news records.")

    print("[3/4] Running strictly causal time-decay aggregation (Bab 3.5 Eq. 3.4)...")
    df_final, decay_stats = merge_xau_with_time_decay(
        df_xau=df_xau,
        df_news=df_news,
        half_lives_hours=cfg.half_lives_hours,
        dt_minutes=cfg.dt_minutes,
        timestamp_col="TIMESTAMP_UTC",
        score_col="Skor_Si",
        zero_eps=cfg.decay_zero_eps,
    )

    print("[4/4] Validating and saving integrated dataset...")
    validate_integrated_dataset(df_final, cfg=cfg)

    splits = _compute_split_boundaries(
        df_final, train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio
    )
    summary: dict[str, Any] = {
        "xau_preprocessing": xau_stats,
        "time_decay_merge": decay_stats,
        "chronological_splits_info_only": splits,
        "columns": list(df_final.columns),
        "table_3_10_sample": _extract_sample_table(df_final, n_rows=5),
    }

    root.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_parquet.with_suffix(".parquet.tmp")
    df_final.to_parquet(tmp_parquet, index=False)
    os.replace(tmp_parquet, out_parquet)

    tmp_summary = out_summary.with_suffix(".json.tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_summary, out_summary)

    print(f"\nSaved integrated dataset: {out_parquet} ({len(df_final):,} rows x {df_final.shape[1]} cols)")
    print(f"Saved summary report    : {out_summary}")
    print("\n--- Informational Chronological Splits (NO scaler fitted here) ---")
    for name, info in splits.items():
        print(
            f"  {name.upper():<5}: {info['rows']:>7,} rows ({info['ratio_pct']:5.2f}%) | "
            f"{info['start_utc']} -> {info['end_utc']}"
        )
    print("\n--- Sentiment Coverage per Half-Life ---")
    for col, cov in decay_stats["sentiment_coverage"].items():
        print(
            f"  {col:<12}: active={cov['active_candle_pct']:5.1f}% | "
            f"mean={cov['mean']:+.4f} | std={cov['std']:.4f} | "
            f"range=[{cov['min']:+.3f}, {cov['max']:+.3f}]"
        )

    return df_final, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build integrated XAU/USD M15 + GDELT FinBERT time-decay dataset."
    )
    parser.add_argument("--data-dir", default=DEFAULT_CONFIG.drive_data_dir)
    parser.add_argument("--xau-file", default=DEFAULT_CONFIG.xau_filename)
    parser.add_argument("--sentiment-file", default=DEFAULT_CONFIG.gdelt_sentiment_filename)
    parser.add_argument("--output-file", default=DEFAULT_CONFIG.output_dataset_filename)
    parser.add_argument("--summary-file", default=DEFAULT_CONFIG.output_summary_filename)
    parser.add_argument("--start-utc", default=DEFAULT_CONFIG.start_utc)
    parser.add_argument("--end-utc", default=DEFAULT_CONFIG.end_utc)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    build_and_save_dataset(
        data_dir=args.data_dir,
        xau_filename=args.xau_file,
        sentiment_filename=args.sentiment_file,
        output_dataset_filename=args.output_file,
        output_summary_filename=args.summary_file,
        start_utc=args.start_utc,
        end_utc=args.end_utc,
    )


if __name__ == "__main__":
    main()
