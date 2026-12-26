"""Strictly causal exponential time-decay aggregation on a continuous M15 grid (Bab 3.5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .config import (
    DEFAULT_CONFIG,
    PRICE_FEATURE_COLUMNS,
    decay_factor_per_step,
    sentiment_col_name,
)


def _to_utc_timestamp(ts: pd.Timestamp | str) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


def compute_time_decay_grid(
    df_news: pd.DataFrame,
    grid_start: pd.Timestamp | str,
    grid_end: pd.Timestamp | str,
    half_lives_hours: tuple[int, ...] = DEFAULT_CONFIG.half_lives_hours,
    dt_minutes: int = DEFAULT_CONFIG.dt_minutes,
    timestamp_col: str = "TIMESTAMP_UTC",
    score_col: str = "Skor_Si",
    zero_eps: float = DEFAULT_CONFIG.decay_zero_eps,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute causal recursive time-decay sentiment (Bab 3.5 Eq. 3.4) on a continuous UTC grid.

    Causality rule (T_i < t + Δt):
      Every article timestamp ``T_i`` is floored to the start of its containing
      ``dt_minutes`` interval ``floor(T_i, Δt)``. Thus an article published in
      ``[t, t + Δt)`` contributes to candle ``t``, while an article published at or
      after ``t + Δt`` never affects candle ``t`` and enters at candle ``t + Δt`` or later.

    Market-closed decay:
      The recursion runs over a continuous UTC grid spanning from
      ``min(grid_start, earliest_news)`` through ``grid_end`` (including weekends and
      holidays), so off-market news continues to decay by ``e^(-λΔt)`` each step.
    """
    missing = [col for col in (timestamp_col, score_col) if col not in df_news.columns]
    if missing:
        raise ValueError(
            f"Missing required news columns {missing}. Available: {list(df_news.columns)}"
        )

    freq = f"{dt_minutes}min"
    start_ts = _to_utc_timestamp(grid_start).floor(freq)
    end_ts = _to_utc_timestamp(grid_end).floor(freq)
    if end_ts < start_ts:
        raise ValueError(f"grid_end ({end_ts}) must be >= grid_start ({start_ts}).")

    # Strict causal upper bound: T_i < end_ts + Δt
    causal_cutoff = end_ts + pd.Timedelta(minutes=dt_minutes)

    ts = pd.to_datetime(df_news[timestamp_col], utc=True, errors="coerce")
    scores = pd.to_numeric(df_news[score_col], errors="coerce")
    valid_mask = ts.notna() & scores.notna() & np.isfinite(scores.to_numpy(dtype=np.float64, na_value=np.nan))
    dropped_invalid = int((~valid_mask).sum())

    ts_valid = ts.loc[valid_mask]
    scores_valid = scores.loc[valid_mask].astype(np.float64)

    in_causal_range = ts_valid < causal_cutoff
    dropped_after_cutoff = int((~in_causal_range).sum())
    ts_valid = ts_valid.loc[in_causal_range]
    scores_valid = scores_valid.loc[in_causal_range]

    if len(ts_valid) > 0:
        news_df = pd.DataFrame(
            {
                "ts_m15": ts_valid.dt.floor(freq),
                "score": scores_valid.to_numpy(dtype=np.float64),
            }
        )
        effective_start = min(start_ts, news_df["ts_m15"].min())
        grouped = news_df.groupby("ts_m15", sort=True).agg(
            news_count=("score", "count"),
            sum_si_new=("score", "sum"),
        )
    else:
        effective_start = start_ts
        grouped = pd.DataFrame(
            {
                "news_count": pd.Series(dtype=np.int32),
                "sum_si_new": pd.Series(dtype=np.float64),
            }
        )

    grid = pd.date_range(effective_start, end_ts, freq=freq, tz="UTC")
    agg = grouped.reindex(grid)
    agg["news_count"] = agg["news_count"].fillna(0).astype(np.int32)
    agg["sum_si_new"] = agg["sum_si_new"].fillna(0.0).astype(np.float64)

    sum_si_arr = agg["sum_si_new"].to_numpy(dtype=np.float64)
    decay_params: dict[str, dict[str, float]] = {}

    for h in half_lives_hours:
        lam, decay = decay_factor_per_step(h, dt_minutes=dt_minutes)
        col = sentiment_col_name(h)
        s_total = lfilter([1.0], [1.0, -decay], sum_si_arr)
        s_total = np.where(np.abs(s_total) < zero_eps, 0.0, s_total)
        agg[col] = s_total.astype(np.float64)
        decay_params[f"{h}h"] = {
            "half_life_hours": float(h),
            "half_life_minutes": float(h * 60),
            "lambda_per_min": float(lam),
            "decay_per_candle": float(decay),
        }

    # Slice back to requested [start_ts, end_ts] after pre-start news has decayed in
    agg = agg.loc[start_ts:end_ts].copy()
    agg.index.name = "Timestamp"
    out_grid = agg.reset_index()

    stats: dict[str, Any] = {
        "dt_minutes": int(dt_minutes),
        "grid_start_utc": start_ts.isoformat(),
        "grid_end_utc": end_ts.isoformat(),
        "effective_grid_start_utc": effective_start.isoformat(),
        "total_grid_steps": int(len(out_grid)),
        "news_rows_input": int(len(df_news)),
        "news_rows_dropped_invalid": dropped_invalid,
        "news_rows_dropped_after_cutoff": dropped_after_cutoff,
        "news_rows_used_in_grid": int(len(ts_valid)),
        "news_rows_in_requested_window": int(out_grid["news_count"].sum()),
        "decay_params": decay_params,
    }
    return out_grid, stats


def merge_xau_with_time_decay(
    df_xau: pd.DataFrame,
    df_news: pd.DataFrame,
    half_lives_hours: tuple[int, ...] = DEFAULT_CONFIG.half_lives_hours,
    dt_minutes: int = DEFAULT_CONFIG.dt_minutes,
    timestamp_col: str = "TIMESTAMP_UTC",
    score_col: str = "Skor_Si",
    zero_eps: float = DEFAULT_CONFIG.decay_zero_eps,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge preprocessed XAU/USD M15 candles with causal time-decay sentiment grid."""
    if df_xau.empty:
        raise ValueError("df_xau must not be empty.")
    if "Timestamp" not in df_xau.columns:
        raise ValueError("df_xau must contain a UTC 'Timestamp' column.")

    xau = df_xau.copy()
    xau["Timestamp"] = pd.to_datetime(xau["Timestamp"], utc=True)

    df_grid, grid_stats = compute_time_decay_grid(
        df_news=df_news,
        grid_start=xau["Timestamp"].min(),
        grid_end=xau["Timestamp"].max(),
        half_lives_hours=half_lives_hours,
        dt_minutes=dt_minutes,
        timestamp_col=timestamp_col,
        score_col=score_col,
        zero_eps=zero_eps,
    )

    merged = xau.merge(df_grid, on="Timestamp", how="left", validate="one_to_one")
    if len(merged) != len(xau):
        raise AssertionError(
            f"Row count changed after merge: {len(merged)} != {len(xau)}"
        )

    sent_cols = [sentiment_col_name(h) for h in half_lives_hours]
    check_cols = ["news_count", "sum_si_new", *sent_cols]
    if merged.loc[:, check_cols].isna().any().any():
        raise AssertionError("NaN detected in sentiment columns after left merge.")
    if not np.isfinite(
        merged.loc[:, ["sum_si_new", *sent_cols]].to_numpy(dtype=np.float64)
    ).all():
        raise AssertionError("Inf detected in sentiment columns after left merge.")

    ordered_cols = [
        "Timestamp",
        "Open",
        "High",
        "Low",
        "Close",
        "Close_next",
        "Volume",
        *PRICE_FEATURE_COLUMNS,
        "news_count",
        "sum_si_new",
        *sent_cols,
        "target_rt_plus_1",
        "segment_id",
    ]
    merged = merged.loc[:, ordered_cols].copy()

    news_on_candles = int(merged["news_count"].sum())
    news_total_used = int(grid_stats["news_rows_used_in_grid"])
    sentiment_coverage: dict[str, dict[str, float]] = {}
    for col in sent_cols:
        vals = merged[col].to_numpy(dtype=np.float64)
        sentiment_coverage[col] = {
            "active_candle_pct": float((np.abs(vals) > 1e-9).mean() * 100.0),
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    merge_stats: dict[str, Any] = {
        **grid_stats,
        "merged_rows": int(len(merged)),
        "candles_with_direct_news": int((merged["news_count"] > 0).sum()),
        "candles_with_direct_news_pct": float((merged["news_count"] > 0).mean() * 100.0),
        "news_landing_on_trading_candles": news_on_candles,
        "news_off_market_or_pre_window": int(news_total_used - news_on_candles),
        "sentiment_coverage": sentiment_coverage,
    }
    return merged, merge_stats
