"""XAU/USD M15 OHLCV cleaning, log-return features, and gap segmentation (Bab 3.3.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")
PREPROCESSED_XAU_COLUMNS: tuple[str, ...] = (
    "Timestamp",
    "Open",
    "High",
    "Low",
    "Close",
    "Close_next",
    "Volume",
    "rtO",
    "rtH",
    "rtL",
    "rtC",
    "vt",
    "target_rt_plus_1",
    "segment_id",
)


def _compute_valid_window_counts(
    df: pd.DataFrame,
    window_candidates: tuple[int, ...],
) -> dict[str, int]:
    """Compute valid sliding-window sample counts that do not cross segment boundaries."""
    seg_sizes = df.groupby("segment_id").size().to_numpy(dtype=np.int64)
    return {
        f"T_{w}": int(np.clip(seg_sizes - w + 1, 0, None).sum())
        for w in window_candidates
    }


def preprocess_xau_dataframe(
    df_raw: pd.DataFrame,
    gap_threshold_hours: float = DEFAULT_CONFIG.gap_threshold_hours,
    start_utc: str | None = DEFAULT_CONFIG.start_utc,
    end_utc: str | None = DEFAULT_CONFIG.end_utc,
    datetime_col: str = "DateTime",
    window_candidates: tuple[int, ...] = DEFAULT_CONFIG.window_candidates,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw XAU/USD M15 OHLCV data and compute Bab 3.3.1 features & segments.

    Key anti-leakage and continuity guarantees:
    1. All timestamps are parsed to UTC and sorted chronologically ascending.
    2. Flat candles (``High == Low``) are removed before feature computation.
    3. Gaps ``> gap_threshold_hours`` break time-series continuity into separate
       ``segment_id`` groups; both the closing candle before a break and the
       opening candle after a break are dropped.
    4. Date trimming (``start_utc``, ``end_utc``) is applied AFTER computing
       ``rtO``, ``rtC``, and ``target_rt_plus_1`` so the first kept row retains
       valid non-gap returns whenever the preceding candle exists.
    """
    required_cols = (datetime_col, *REQUIRED_OHLCV_COLUMNS)
    missing = [col for col in required_cols if col not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Missing required XAU columns {missing}. Available: {list(df_raw.columns)}"
        )

    df = df_raw.loc[:, list(required_cols)].copy()
    raw_rows = int(len(df))

    # 1. Parse UTC timestamps & sort chronologically
    df["Timestamp"] = pd.to_datetime(df[datetime_col], utc=True)
    if df["Timestamp"].isna().any():
        n_null_ts = int(df["Timestamp"].isna().sum())
        raise ValueError(f"Found {n_null_ts} null/unparseable timestamps in '{datetime_col}'.")

    df = df.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
    duplicates_dropped = int(df.duplicated(subset=["Timestamp"]).sum())
    if duplicates_dropped > 0:
        df = df.drop_duplicates(subset=["Timestamp"], keep="first").reset_index(drop=True)

    # 2. Enforce float64 numeric columns and validate integrity
    for col in REQUIRED_OHLCV_COLUMNS:
        df[col] = df[col].astype(np.float64)

    ohlcv_vals = df.loc[:, list(REQUIRED_OHLCV_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(ohlcv_vals).all():
        raise ValueError("OHLCV data contains NaN or Inf values.")

    for price_col in ("Open", "High", "Low", "Close"):
        if (df[price_col] <= 0).any():
            bad = int((df[price_col] <= 0).sum())
            raise ValueError(f"Column '{price_col}' has {bad} non-positive values.")

    if (df["High"] < df["Low"]).any():
        bad = int((df["High"] < df["Low"]).sum())
        raise ValueError(f"Found {bad} candles with High < Low.")

    if (df["Volume"] < 0).any():
        bad = int((df["Volume"] < 0).sum())
        raise ValueError(f"Found {bad} candles with negative Volume.")

    # 3. Remove flat candles (High == Low) per Bab 3.3.1
    flat_mask = df["High"] == df["Low"]
    flat_candles_dropped = int(flat_mask.sum())
    df = df.loc[~flat_mask].reset_index(drop=True)

    if len(df) < 3:
        raise ValueError("Not enough candles remaining after flat-candle removal.")

    # 4. Identify continuity gaps > gap_threshold_hours (default 2 hours)
    gap_td = pd.Timedelta(hours=gap_threshold_hours)
    dt_prev = df["Timestamp"].diff()
    dt_next = df["Timestamp"].shift(-1) - df["Timestamp"]
    is_gap_break = dt_prev > gap_td
    gap_breaks_count = int(is_gap_break.sum())
    df["segment_id"] = is_gap_break.cumsum().astype(np.int64)

    # 5. Compute Bab 3 Tabel 3.5 features & Persamaan (3.1) target
    df["rtO"] = np.log(df["Open"] / df["Close"].shift(1))
    df["rtH"] = np.log(df["High"] / df["Open"])
    df["rtL"] = np.log(df["Low"] / df["Open"])
    df["rtC"] = np.log(df["Close"] / df["Close"].shift(1))
    df["vt"] = np.log1p(df["Volume"])
    df["Close_next"] = df["Close"].shift(-1)
    df["target_rt_plus_1"] = np.log(df["Close_next"] / df["Close"])

    # 6. Drop boundary rows (first/last row of dataset + rows immediately flanking gaps > 2h)
    drop_post_gap = dt_prev.isna() | (dt_prev > gap_td)
    drop_pre_gap = dt_next.isna() | (dt_next > gap_td)
    boundary_mask = drop_post_gap | drop_pre_gap
    boundary_rows_dropped = int(boundary_mask.sum())

    df = df.loc[~boundary_mask].copy()
    rows_after_gap_clean = int(len(df))

    # 7. Trim to overlapping date range AFTER computing lag/lead features
    if start_utc is not None:
        start_ts = pd.Timestamp(start_utc)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize("UTC")
        else:
            start_ts = start_ts.tz_convert("UTC")
        df = df.loc[df["Timestamp"] >= start_ts]

    if end_utc is not None:
        end_ts = pd.Timestamp(end_utc)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        else:
            end_ts = end_ts.tz_convert("UTC")
        df = df.loc[df["Timestamp"] <= end_ts]

    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError("No XAU candles remain after date-range trimming.")

    # 8. Re-index segment_id monotonically 0..K-1
    df["segment_id"] = pd.factorize(df["segment_id"])[0].astype(np.int64)

    out_df = df.loc[:, list(PREPROCESSED_XAU_COLUMNS)].copy()

    # 9. Strict post-condition assertions
    numeric_cols = [c for c in PREPROCESSED_XAU_COLUMNS if c not in ("Timestamp", "segment_id")]
    if not np.isfinite(out_df.loc[:, numeric_cols].to_numpy(dtype=np.float64)).all():
        raise AssertionError("Preprocessed XAU data contains NaN or Inf values.")

    if not out_df["Timestamp"].is_monotonic_increasing or out_df["Timestamp"].duplicated().any():
        raise AssertionError("Preprocessed XAU timestamps are not strictly increasing.")

    intra_seg_diffs = out_df.groupby("segment_id")["Timestamp"].diff().dropna()
    if (intra_seg_diffs > gap_td).any():
        max_bad = intra_seg_diffs.max()
        raise AssertionError(
            f"Found intra-segment gap {max_bad} exceeding threshold {gap_td}."
        )

    seg_sizes = out_df.groupby("segment_id").size()
    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "duplicates_dropped": duplicates_dropped,
        "flat_candles_dropped": flat_candles_dropped,
        "gap_threshold_hours": float(gap_threshold_hours),
        "gap_breaks_gt_threshold_full_data": gap_breaks_count,
        "boundary_rows_dropped_full_data": boundary_rows_dropped,
        "rows_after_gap_clean_full_data": rows_after_gap_clean,
        "start_utc_filter": start_utc,
        "end_utc_filter": end_utc,
        "final_rows": int(len(out_df)),
        "final_start_utc": out_df["Timestamp"].min().isoformat(),
        "final_end_utc": out_df["Timestamp"].max().isoformat(),
        "segment_count": int(seg_sizes.shape[0]),
        "segment_len_min": int(seg_sizes.min()),
        "segment_len_median": float(seg_sizes.median()),
        "segment_len_mean": float(seg_sizes.mean()),
        "segment_len_max": int(seg_sizes.max()),
        "segments_lt_32": int((seg_sizes < 32).sum()),
        "segments_lt_64": int((seg_sizes < 64).sum()),
        "valid_sliding_windows": _compute_valid_window_counts(out_df, window_candidates),
    }

    return out_df, stats


def load_and_preprocess_xau(
    xau_path: str | Path,
    gap_threshold_hours: float = DEFAULT_CONFIG.gap_threshold_hours,
    start_utc: str | None = DEFAULT_CONFIG.start_utc,
    end_utc: str | None = DEFAULT_CONFIG.end_utc,
    datetime_col: str = "DateTime",
    window_candidates: tuple[int, ...] = DEFAULT_CONFIG.window_candidates,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw XAU/USD M15 CSV and run ``preprocess_xau_dataframe``."""
    path = Path(xau_path)
    if not path.exists():
        raise FileNotFoundError(f"XAU CSV file not found: {path}")
    df_raw = pd.read_csv(path)
    return preprocess_xau_dataframe(
        df_raw=df_raw,
        gap_threshold_hours=gap_threshold_hours,
        start_utc=start_utc,
        end_utc=end_utc,
        datetime_col=datetime_col,
        window_candidates=window_candidates,
    )
