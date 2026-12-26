"""Central configuration and Bab 3 constants for the XAU/USD + GDELT M15 pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration aligned with Bab 3.3-3.5 methodology."""

    drive_data_dir: str = "/content/drive/MyDrive/skripsi final/code/data"
    xau_filename: str = "xauusd.csv"
    gdelt_clean_filename: str = "gdelt_xauusd_clean_2016_2026.parquet"
    gdelt_sentiment_filename: str = "gdelt_xauusd_sentiment_2016_2026.parquet"
    output_dataset_filename: str = "dataset_xau_gdelt_m15.parquet"
    output_summary_filename: str = "dataset_summary.json"

    dt_minutes: int = 15
    gap_threshold_hours: float = 2.0
    half_lives_hours: tuple[int, ...] = (1, 2, 4, 8, 12)
    window_candidates: tuple[int, ...] = (12, 16, 24, 32, 64)

    start_utc: str | None = "2016-07-01T00:00:00Z"
    end_utc: str | None = "2026-01-01T23:45:00Z"

    finbert_model_name: str = "ProsusAI/finbert"
    finbert_max_length: int = 64
    finbert_batch_size: int = 64
    finbert_chunk_size: int = 50_000

    decay_zero_eps: float = 1e-12
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10


DEFAULT_CONFIG = PipelineConfig()

PRICE_FEATURE_COLUMNS: tuple[str, ...] = ("rtO", "rtH", "rtL", "rtC", "vt")


def sentiment_col_name(half_life_hours: int) -> str:
    """Return standardized column name for accumulated time-decay sentiment."""
    return f"S_total_{half_life_hours}h"


def decay_factor_per_step(
    half_life_hours: float,
    dt_minutes: int = DEFAULT_CONFIG.dt_minutes,
) -> tuple[float, float]:
    """Return (lambda_per_minute, e^(-lambda * dt_minutes)) per Bab 3.5 Table 3.8.

    Parameters
    ----------
    half_life_hours:
        Half-life H in hours (must be > 0).
    dt_minutes:
        Discrete candle interval Δt in minutes (default 15 for M15).
    """
    if half_life_hours <= 0:
        raise ValueError(f"half_life_hours must be > 0, got {half_life_hours}")
    if dt_minutes <= 0:
        raise ValueError(f"dt_minutes must be > 0, got {dt_minutes}")

    half_life_minutes = half_life_hours * 60.0
    lam_per_min = math.log(2.0) / half_life_minutes
    decay = math.exp(-lam_per_min * dt_minutes)
    return lam_per_min, decay


SENTIMENT_COLUMNS: tuple[str, ...] = tuple(
    sentiment_col_name(h) for h in DEFAULT_CONFIG.half_lives_hours
)

FINAL_DATASET_COLUMNS: tuple[str, ...] = (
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
    *SENTIMENT_COLUMNS,
    "target_rt_plus_1",
    "segment_id",
)
