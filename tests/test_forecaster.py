"""Unit tests for app.services.forecaster."""

from __future__ import annotations

import math
import time
import unittest
from typing import Any

import numpy as np

from app.services.forecaster import (
    DISCLAIMER_TH,
    _build_features,
    _extract_ohlcv,
    generate_1d_forecast,
)


def _make_synthetic_ohlcv(
    n: int = 365,
    start_price: float = 65000.0,
    drift: float = 0.0005,
    vol: float = 0.022,
    zero_volume: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_ts = 1704067200  # 2024-01-01 00:00:00 UTC
    rows: list[dict[str, Any]] = []
    price = start_price
    prev_ret = 0.0
    for i in range(n):
        # Slight autoregressive structure + regime volatility variation
        regime_mult = 1.6 if (120 <= i <= 170) else 1.0
        ret = drift + 0.12 * prev_ret + vol * regime_mult * rng.standard_normal()
        open_px = price
        close_px = max(open_px * float(np.exp(ret)), 1.0)
        spread = max(abs(close_px - open_px), open_px * vol * float(rng.uniform(0.4, 1.2)))
        high_px = max(open_px, close_px) + spread * float(rng.uniform(0.1, 0.6))
        low_px = max(min(open_px, close_px) - spread * float(rng.uniform(0.1, 0.6)), 0.5)
        volume = 0.0 if zero_volume else float(rng.uniform(10000.0, 50000.0))
        rows.append(
            {
                "time": base_ts + i * 86400,
                "open": round(open_px, 2),
                "high": round(high_px, 2),
                "low": round(low_px, 2),
                "close": round(close_px, 2),
                "volume": round(volume, 2),
            }
        )
        price = close_px
        prev_ret = ret
    return rows


def _assert_no_nan_inf(test_case: unittest.TestCase, obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        test_case.assertTrue(math.isfinite(obj), f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(test_case, v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_nan_inf(test_case, item, f"{path}[{idx}]")


class TestForecaster(unittest.TestCase):
    def test_btc_1d_forecast_schema_monotonicity_and_speed(self) -> None:
        candles = _make_synthetic_ohlcv(n=365, start_price=68000.0, vol=0.025, seed=11)
        current_price = candles[-1]["close"]

        t0 = time.perf_counter()
        result = generate_1d_forecast(candles, current_price, "BTC")
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 5.0, f"Forecast took too long: {elapsed:.2f}s")
        _assert_no_nan_inf(self, result)

        # Exact top-level keys
        expected_keys = {
            "symbol",
            "horizon",
            "current_price",
            "predicted_close",
            "predicted_return_pct",
            "range_low_p10",
            "range_high_p90",
            "direction",
            "confidence_score",
            "regime",
            "model_breakdown",
            "backtest_metrics",
            "top_features",
            "generated_at",
            "disclaimer",
        }
        self.assertEqual(set(result.keys()), expected_keys)
        self.assertEqual(result["symbol"], "BTC")
        self.assertEqual(result["horizon"], "1D")
        self.assertEqual(result["disclaimer"], DISCLAIMER_TH)

        # Monotonicity & positive prices
        self.assertGreater(result["range_low_p10"], 0.0)
        self.assertLessEqual(result["range_low_p10"], result["predicted_close"])
        self.assertLessEqual(result["predicted_close"], result["range_high_p90"])

        # Direction consistency
        ret_pct = result["predicted_return_pct"]
        if ret_pct > 0.15:
            self.assertEqual(result["direction"], "Bullish")
        elif ret_pct < -0.15:
            self.assertEqual(result["direction"], "Bearish")
        else:
            self.assertEqual(result["direction"], "Neutral")

        # Confidence bounds
        self.assertGreaterEqual(result["confidence_score"], 0.0)
        self.assertLessEqual(result["confidence_score"], 100.0)

        # Regime schema
        regime = result["regime"]
        self.assertIn(regime["state"], ("Bullish Trend", "Bearish Trend", "Sideways / High-Vol"))
        self.assertTrue(len(regime["label_th"]) > 0)
        self.assertGreater(regime["volatility_pct"], 0.0)

        # Model breakdown
        mb = result["model_breakdown"]
        self.assertEqual(
            set(mb.keys()),
            {"lgbm_p10_price", "lgbm_p50_price", "lgbm_p90_price", "ridge_price", "ensemble_weights"},
        )
        self.assertEqual(mb["ensemble_weights"], {"lgbm": 0.7, "ridge": 0.3})

        # Backtest metrics bounds
        bt = result["backtest_metrics"]
        self.assertEqual(bt["window_days"], 60)
        self.assertGreaterEqual(bt["directional_accuracy_pct"], 0.0)
        self.assertLessEqual(bt["directional_accuracy_pct"], 100.0)
        self.assertGreaterEqual(bt["mae"], 0.0)
        self.assertGreaterEqual(bt["mape_pct"], 0.0)
        self.assertGreaterEqual(bt["band_coverage_pct"], 0.0)
        self.assertLessEqual(bt["band_coverage_pct"], 100.0)

        recent = bt["recent_predictions"]
        self.assertEqual(len(recent), 14)
        for row in recent:
            self.assertRegex(row["date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertLessEqual(row["low_p10"], row["predicted"])
            self.assertLessEqual(row["predicted"], row["high_p90"])
            self.assertIsInstance(row["hit_direction"], bool)

        # Top 5 features
        top_feats = result["top_features"]
        self.assertEqual(len(top_feats), 5)
        for feat in top_feats:
            self.assertEqual(set(feat.keys()), {"name", "label_th", "importance_pct"})
            self.assertTrue(len(feat["name"]) > 0)
            self.assertTrue(len(feat["label_th"]) > 0)
            self.assertGreaterEqual(feat["importance_pct"], 0.0)

    def test_xauusd_zero_volume_forecast(self) -> None:
        candles = _make_synthetic_ohlcv(
            n=280, start_price=2500.0, drift=0.0002, vol=0.009, zero_volume=True, seed=22
        )
        current_price = candles[-1]["close"]

        t0 = time.perf_counter()
        result = generate_1d_forecast(candles, current_price, "XAUUSD")
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 5.0, f"XAUUSD forecast took too long: {elapsed:.2f}s")
        _assert_no_nan_inf(self, result)
        self.assertEqual(result["symbol"], "XAUUSD")
        self.assertLessEqual(result["range_low_p10"], result["predicted_close"])
        self.assertLessEqual(result["predicted_close"], result["range_high_p90"])
        self.assertEqual(result["backtest_metrics"]["window_days"], 60)

    def test_strict_no_lookahead_features(self) -> None:
        candles_a = _make_synthetic_ohlcv(n=250, start_price=50000.0, seed=77)
        candles_b = [dict(r) for r in candles_a]
        # Perturb the final 10 bars dramatically
        for i in range(240, 250):
            candles_b[i]["open"] *= 1.5
            candles_b[i]["high"] *= 1.6
            candles_b[i]["low"] *= 1.4
            candles_b[i]["close"] *= 1.55
            candles_b[i]["volume"] *= 3.0

        X_a, _, _, _ = _build_features(_extract_ohlcv(candles_a))
        X_b, _, _, _ = _build_features(_extract_ohlcv(candles_b))

        # Every single feature row strictly before index 240 must be bit-for-bit identical
        np.testing.assert_allclose(X_a[25:240], X_b[25:240], rtol=0.0, atol=0.0)

    def test_short_series_and_flat_price_edge_cases(self) -> None:
        # Short series (<45 rows)
        short = _make_synthetic_ohlcv(n=20, start_price=2600.0, zero_volume=True, seed=5)
        res_short = generate_1d_forecast(short, short[-1]["close"], "XAUUSD")
        _assert_no_nan_inf(self, res_short)
        self.assertLessEqual(res_short["range_low_p10"], res_short["predicted_close"])
        self.assertLessEqual(res_short["predicted_close"], res_short["range_high_p90"])

        # Completely flat constant prices (zero variance)
        base_ts = 1704067200
        flat = [
            {
                "time": base_ts + i * 86400,
                "open": 2500.0,
                "high": 2500.0,
                "low": 2500.0,
                "close": 2500.0,
                "volume": 0.0,
            }
            for i in range(250)
        ]
        res_flat = generate_1d_forecast(flat, 2500.0, "XAUUSD")
        _assert_no_nan_inf(self, res_flat)
        self.assertLessEqual(res_flat["range_low_p10"], res_flat["predicted_close"])
        self.assertLessEqual(res_flat["predicted_close"], res_flat["range_high_p90"])

    def test_dict_of_arrays_duck_typing(self) -> None:
        candles = _make_synthetic_ohlcv(n=260, start_price=60000.0, seed=99)
        col_dict = {
            col: np.array([row[col] for row in candles])
            for col in ("time", "open", "high", "low", "close", "volume")
        }
        cur = candles[-1]["close"]
        res_list = generate_1d_forecast(candles, cur, "BTC")
        res_dict = generate_1d_forecast(col_dict, cur, "BTC")
        # Compare deterministic forecast fields (excluding generated_at timestamp)
        res_list.pop("generated_at")
        res_dict.pop("generated_at")
        self.assertEqual(res_list, res_dict)


if __name__ == "__main__":
    unittest.main()
