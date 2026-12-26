"""Unit and anti-leakage tests for Bab 3.3-3.5 XAU/USD + GDELT time-decay pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline.config import decay_factor_per_step, sentiment_col_name
from src.data_pipeline.finbert_scoring import (
    clean_headline,
    resolve_finbert_label_indices,
    summarize_sentiment_distribution,
)
from src.data_pipeline.time_decay import (
    compute_time_decay_grid,
    merge_xau_with_time_decay,
)
from src.data_pipeline.xau_preprocess import preprocess_xau_dataframe


def _make_ohlcv_rows(
    timestamps: list[str],
    closes: list[float] | None = None,
    flat_indices: set[int] | None = None,
) -> pd.DataFrame:
    """Build deterministic valid OHLCV rows for synthetic tests."""
    n = len(timestamps)
    flat_indices = flat_indices or set()
    if closes is None:
        closes = [1800.0 + i * 0.5 for i in range(n)]

    rows = []
    for i, ts in enumerate(timestamps):
        c = closes[i]
        o = c - 0.2 if i % 2 == 0 else c + 0.2
        if i in flat_indices:
            o = c
            h = c
            lo = c
        else:
            h = max(o, c) + 0.6
            lo = min(o, c) - 0.4
        rows.append(
            {
                "DateTime": ts,
                "Open": o,
                "High": h,
                "Low": lo,
                "Close": c,
                "Volume": 1000.0 + i * 10.0,
            }
        )
    return pd.DataFrame(rows)


def test_decay_factors_match_bab3_table() -> None:
    expected = {
        1: (0.011552, 0.8409),
        2: (0.005776, 0.9170),
        4: (0.002888, 0.9576),
        8: (0.001444, 0.9786),
        12: (0.000963, 0.9857),
    }
    for h, (exp_lam, exp_decay) in expected.items():
        lam, decay = decay_factor_per_step(h, dt_minutes=15)
        assert round(lam, 6) == pytest.approx(exp_lam, abs=1e-6)
        assert round(decay, 4) == exp_decay


def test_lfilter_matches_exact_analytical_equation() -> None:
    news = pd.DataFrame(
        {
            "TIMESTAMP_UTC": [
                "2024-01-01 00:02:00+00:00",
                "2024-01-01 00:14:59+00:00",  # same 00:00 candle bucket
                "2024-01-01 00:15:00+00:00",  # next 00:15 candle bucket
                "2024-01-01 01:07:30+00:00",  # 01:00 bucket
                "2024-01-01 02:30:00+00:00",  # 02:30 bucket
            ],
            "Skor_Si": [0.4, -0.1, 0.75, -0.55, 0.9],
        }
    )
    grid_start = pd.Timestamp("2024-01-01 00:00:00+00:00")
    grid_end = pd.Timestamp("2024-01-01 04:00:00+00:00")
    half_lives = (1, 2, 4, 8, 12)

    df_grid, _ = compute_time_decay_grid(
        df_news=news,
        grid_start=grid_start,
        grid_end=grid_end,
        half_lives_hours=half_lives,
        dt_minutes=15,
    )

    news_ts_floor = pd.to_datetime(news["TIMESTAMP_UTC"], utc=True).dt.floor("15min")
    news_scores = news["Skor_Si"].to_numpy(dtype=np.float64)

    for h in half_lives:
        lam, _ = decay_factor_per_step(h, dt_minutes=15)
        col = sentiment_col_name(h)
        analytical = []
        for t in df_grid["Timestamp"]:
            total = 0.0
            for t_i_floor, s_i in zip(news_ts_floor, news_scores):
                if t_i_floor <= t:
                    delta_min = (t - t_i_floor).total_seconds() / 60.0
                    total += s_i * np.exp(-lam * delta_min)
            analytical.append(total)

        np.testing.assert_allclose(
            df_grid[col].to_numpy(dtype=np.float64),
            np.asarray(analytical, dtype=np.float64),
            rtol=0.0,
            atol=1e-12,
        )


def test_strict_causality_zero_future_leakage() -> None:
    t_star = pd.Timestamp("2024-03-04 10:00:00+00:00")
    base_news = pd.DataFrame(
        {
            "TIMESTAMP_UTC": [
                "2024-03-04 09:30:00+00:00",
                "2024-03-04 10:00:00+00:00",
                "2024-03-04 10:14:59+00:00",  # MUST be included in t_star [10:00, 10:15)
                "2024-03-04 10:15:00+00:00",  # MUST NOT affect t_star; enters 10:15
                "2024-03-04 11:00:00+00:00",
            ],
            "Skor_Si": [0.2, 0.3, -0.1, 0.5, -0.4],
        }
    )
    perturbed_news = base_news.copy()
    # Perturb every article with T_i >= t_star + 15min massively & append future burst
    perturbed_news.loc[3, "Skor_Si"] += 1000.0
    perturbed_news.loc[4, "Skor_Si"] -= 2500.0
    extra_future = pd.DataFrame(
        {
            "TIMESTAMP_UTC": ["2024-03-04 10:15:01+00:00", "2024-03-04 10:30:00+00:00"],
            "Skor_Si": [999.0, -777.0],
        }
    )
    perturbed_news = pd.concat([perturbed_news, extra_future], ignore_index=True)

    half_lives = (1, 2, 4, 8, 12)
    grid_start = "2024-03-04 09:00:00+00:00"
    grid_end = "2024-03-04 12:00:00+00:00"

    g_base, _ = compute_time_decay_grid(base_news, grid_start, grid_end, half_lives_hours=half_lives)
    g_pert, _ = compute_time_decay_grid(
        perturbed_news, grid_start, grid_end, half_lives_hours=half_lives
    )

    past_mask = g_base["Timestamp"] <= t_star
    for h in half_lives:
        col = sentiment_col_name(h)
        diff = np.abs(
            g_pert.loc[past_mask, col].to_numpy() - g_base.loc[past_mask, col].to_numpy()
        )
        assert np.all(diff == 0.0), f"Future leakage detected for {col}: max diff={diff.max()}"

    # Confirm 10:14:59 WAS included in t_star (sum_si_new == 0.3 - 0.1 == 0.2)
    row_t_star = g_base.loc[g_base["Timestamp"] == t_star].iloc[0]
    assert row_t_star["news_count"] == 2
    assert row_t_star["sum_si_new"] == pytest.approx(0.2, abs=1e-12)

    # Confirm 10:15:00 landed in the 10:15 bucket
    row_next = g_base.loc[g_base["Timestamp"] == t_star + pd.Timedelta(minutes=15)].iloc[0]
    assert row_next["news_count"] == 1
    assert row_next["sum_si_new"] == pytest.approx(0.5, abs=1e-12)


def test_off_market_weekend_decay() -> None:
    # Saturday 12:00 UTC -> Sunday 23:00 UTC = 35 hours = 140 steps of 15 min
    news = pd.DataFrame(
        {
            "TIMESTAMP_UTC": ["2024-05-04 12:00:00+00:00"],
            "Skor_Si": [0.8],
        }
    )
    xau_raw = _make_ohlcv_rows(
        [
            "2024-05-05 22:45:00",  # dropped as post-start? no, need 3 candles around Sunday open
            "2024-05-05 23:00:00",
            "2024-05-05 23:15:00",
            "2024-05-05 23:30:00",
        ]
    )
    df_xau, _ = preprocess_xau_dataframe(xau_raw, start_utc=None, end_utc=None)
    merged, stats = merge_xau_with_time_decay(df_xau, news)

    sunday_2300 = merged.loc[merged["Timestamp"] == pd.Timestamp("2024-05-05 23:00:00+00:00")].iloc[0]
    assert sunday_2300["news_count"] == 0
    for h in (1, 2, 4, 8, 12):
        _, decay = decay_factor_per_step(h, dt_minutes=15)
        expected = 0.8 * (decay ** 140)
        assert sunday_2300[sentiment_col_name(h)] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert stats["news_off_market_or_pre_window"] == 1


def test_xau_flat_candles_and_2h_gap_segmentation() -> None:
    # Pre-start candles (before 2016-07-01 00:00) so 00:00 retains valid rtO/rtC
    timestamps = [
        "2016-06-30 23:30:00",  # dropped (dataset start)
        "2016-06-30 23:45:00",  # valid, then trimmed by start_utc
        "2016-07-01 00:00:00",  # kept (valid rtO/rtC from 23:45)
        "2016-07-01 00:15:00",  # FLAT candle -> dropped
        "2016-07-01 00:30:00",  # kept (30-min diff after flat drop <= 2h)
        # Daily rollover gap of 75 min (<= 2h) -> MUST stay in SAME segment_id
        "2016-07-01 01:45:00",
        "2016-07-01 02:00:00",  # last candle before 48h weekend gap -> DROPPED
        # Weekend gap of 48 hours (> 2h) -> breaks segment_id!
        "2016-07-03 02:00:00",  # first candle after >2h gap -> DROPPED
        "2016-07-03 02:15:00",  # kept (segment 1)
        "2016-07-03 02:30:00",  # kept (segment 1)
        "2016-07-03 02:45:00",  # dropped (dataset end)
    ]
    df_raw = _make_ohlcv_rows(timestamps, flat_indices={3})
    df_clean, stats = preprocess_xau_dataframe(
        df_raw,
        gap_threshold_hours=2.0,
        start_utc="2016-07-01T00:00:00Z",
        end_utc="2016-07-04T00:00:00Z",
    )

    assert stats["flat_candles_dropped"] == 1
    assert stats["gap_breaks_gt_threshold_full_data"] == 1
    assert stats["segment_count"] == 2

    kept_ts = set(df_clean["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    assert kept_ts == {
        "2016-07-01 00:00:00",
        "2016-07-01 00:30:00",
        "2016-07-01 01:45:00",
        "2016-07-03 02:15:00",
        "2016-07-03 02:30:00",
    }

    seg_0 = df_clean.loc[df_clean["segment_id"] == 0, "Timestamp"]
    seg_1 = df_clean.loc[df_clean["segment_id"] == 1, "Timestamp"]
    assert len(seg_0) == 3  # rollover 75min stayed in segment 0
    assert len(seg_1) == 2


def test_ohlcv_log_return_and_target_formulas() -> None:
    timestamps = pd.date_range("2024-02-01 00:00:00", periods=6, freq="15min").strftime(
        "%Y-%m-%d %H:%M:%S"
    ).tolist()
    closes = [2000.0, 2002.0, 1999.5, 2003.2, 2005.0, 2001.0]
    df_raw = _make_ohlcv_rows(timestamps, closes=closes)
    df_clean, _ = preprocess_xau_dataframe(df_raw, start_utc=None, end_utc=None)

    assert len(df_clean) == 4  # first and last dropped

    # Verify exact row-by-row formulas against df_raw
    for idx in range(len(df_clean)):
        raw_i = idx + 1
        row = df_clean.iloc[idx]
        prev_c = df_raw.loc[raw_i - 1, "Close"]
        curr_o = df_raw.loc[raw_i, "Open"]
        curr_h = df_raw.loc[raw_i, "High"]
        curr_l = df_raw.loc[raw_i, "Low"]
        curr_c = df_raw.loc[raw_i, "Close"]
        curr_v = df_raw.loc[raw_i, "Volume"]
        next_c = df_raw.loc[raw_i + 1, "Close"]

        assert row["rtO"] == pytest.approx(np.log(curr_o / prev_c), abs=1e-12)
        assert row["rtH"] == pytest.approx(np.log(curr_h / curr_o), abs=1e-12)
        assert row["rtL"] == pytest.approx(np.log(curr_l / curr_o), abs=1e-12)
        assert row["rtC"] == pytest.approx(np.log(curr_c / prev_c), abs=1e-12)
        assert row["vt"] == pytest.approx(np.log1p(curr_v), abs=1e-12)
        assert row["target_rt_plus_1"] == pytest.approx(np.log(next_c / curr_c), abs=1e-12)
        assert row["Close_next"] == pytest.approx(next_c, abs=1e-12)

    reconstructed = df_clean["Close"] * np.exp(df_clean["target_rt_plus_1"])
    np.testing.assert_allclose(reconstructed, df_clean["Close_next"], rtol=1e-12)


def test_finbert_helpers() -> None:
    assert clean_headline("<b>Gold surges &amp; hits $2,400</b> - Reuters") == "Gold surges hits $2,400"
    assert clean_headline("Fed holds rates steady | Bloomberg  ") == "Fed holds rates steady"
    assert clean_headline(None) == ""

    assert resolve_finbert_label_indices({0: "positive", 1: "negative", 2: "neutral"}) == (0, 1, 2)
    assert resolve_finbert_label_indices({0: "Neutral", 1: "Positive", 2: "Negative"}) == (1, 2, 0)

    df_sample = pd.DataFrame(
        {
            "Polaritas_Dominan": ["Positif", "Negatif", "Netral", "Netral"],
            "Skor_Si": [0.7, -0.6, 0.05, -0.02],
        }
    )
    summary = summarize_sentiment_distribution(df_sample)
    assert list(summary["Jumlah Artikel Berita"]) == [1, 1, 2, 4]
    assert summary.iloc[3]["Persentase (%)"] == "100.00%"
