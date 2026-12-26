"""Modular data preprocessing and time-decay aggregation pipeline (Bab 3.3-3.5)."""

from .config import (
    DEFAULT_CONFIG,
    FINAL_DATASET_COLUMNS,
    PRICE_FEATURE_COLUMNS,
    PipelineConfig,
    decay_factor_per_step,
    sentiment_col_name,
)
from .time_decay import compute_time_decay_grid, merge_xau_with_time_decay
from .xau_preprocess import load_and_preprocess_xau, preprocess_xau_dataframe

__all__ = [
    "DEFAULT_CONFIG",
    "FINAL_DATASET_COLUMNS",
    "PRICE_FEATURE_COLUMNS",
    "PipelineConfig",
    "compute_time_decay_grid",
    "decay_factor_per_step",
    "load_and_preprocess_xau",
    "merge_xau_with_time_decay",
    "preprocess_xau_dataframe",
    "sentiment_col_name",
]
