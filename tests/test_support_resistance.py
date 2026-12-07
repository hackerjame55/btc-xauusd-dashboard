"""Unit tests for app.services.support_resistance."""

from __future__ import annotations

import math
import time
import unittest
from typing import Any

import numpy as np

from app.services.support_resistance import (
    compute_ema_series,
    compute_support_resistance,
)


def _make_synthetic_ohlcv(
    n: int = 365,
    start_price: float = 65000.0,
    drift: float = 0.0004,
    vol: float = 0.022,
    zero_volume: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_ts = 1704067200  # 2024-01-01 00:00:00 UTC
    rows: list[dict[str, Any]] = []
    price = start_price
    for i in range(n):
        ret = drift + vol * rng.standard_normal() + 0.004 * np.sin(i / 14.0)
        open_px = price
        close_px = max(open_px * float(np.exp(ret)), 1.0)
        spread = max(abs(close_px - open_px), open_px * vol * float(rng.uniform(0.4, 1.3)))
        high_px = max(open_px, close_px) + spread * float(rng.uniform(0.15, 0.7))
        low_px = max(min(open_px, close_px) - spread * float(rng.uniform(0.15, 0.7)), 0.5)
        volume = 0.0 if zero_volume else float(rng.uniform(8000.0, 45000.0))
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


class TestSupportResistance(unittest.TestCase):
    def test_btc_support_resistance_contract_and_ordering(self) -> None:
        candles = _make_synthetic_ohlcv(n=365, start_price=62000.0, vol=0.025, seed=101)
        current_price = candles[-1]["close"]

        t0 = time.perf_counter()
        result = compute_support_resistance(candles, current_price, "BTC")
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 2.0, f"S/R took too long: {elapsed:.3f}s")
        _assert_no_nan_inf(self, result)

        for key in ("resistances", "supports", "pivots", "emas", "atr14"):
            self.assertIn(key, result)

        resistances = result["resistances"]
        supports = result["supports"]
        self.assertGreaterEqual(len(resistances), 2)
        self.assertLessEqual(len(resistances), 4)
        self.assertGreaterEqual(len(supports), 2)
        self.assertLessEqual(len(supports), 4)

        # Resistances strictly above current_price and ascending
        res_prices = [lvl["price"] for lvl in resistances]
        self.assertEqual(res_prices, sorted(res_prices))
        for idx, lvl in enumerate(resistances, start=1):
            self.assertEqual(lvl["label"], f"R{idx}")
            self.assertEqual(lvl["type"], "resistance")
            self.assertGreater(lvl["price"], current_price)
            self.assertGreater(lvl["distance_pct"], 0.0)
            self.assertIn(lvl["strength"], ("Strong", "Moderate", "Watch"))
            self.assertGreaterEqual(lvl["score"], 0.0)
            self.assertLessEqual(lvl["score"], 100.0)
            self.assertIsInstance(lvl["touches"], int)
            self.assertGreaterEqual(lvl["touches"], 0)
            self.assertTrue(len(lvl["methods"]) >= 1)

        # Supports strictly below current_price and descending
        sup_prices = [lvl["price"] for lvl in supports]
        self.assertEqual(sup_prices, sorted(sup_prices, reverse=True))
        for idx, lvl in enumerate(supports, start=1):
            self.assertEqual(lvl["label"], f"S{idx}")
            self.assertEqual(lvl["type"], "support")
            self.assertLess(lvl["price"], current_price)
            self.assertLess(lvl["distance_pct"], 0.0)
            self.assertIn(lvl["strength"], ("Strong", "Moderate", "Watch"))
            self.assertGreaterEqual(lvl["score"], 0.0)
            self.assertLessEqual(lvl["score"], 100.0)
            self.assertIsInstance(lvl["touches"], int)
            self.assertGreaterEqual(lvl["touches"], 0)
            self.assertTrue(len(lvl["methods"]) >= 1)

        # Pivots contract & monotonic ordering
        piv = result["pivots"]
        self.assertEqual(set(piv.keys()), {"pp", "r1", "r2", "r3", "s1", "s2", "s3"})
        self.assertLessEqual(piv["s3"], piv["s2"])
        self.assertLessEqual(piv["s2"], piv["s1"])
        self.assertLessEqual(piv["s1"], piv["pp"])
        self.assertLessEqual(piv["pp"], piv["r1"])
        self.assertLessEqual(piv["r1"], piv["r2"])
        self.assertLessEqual(piv["r2"], piv["r3"])

        # EMAs & ATR
        emas = result["emas"]
        self.assertIsInstance(emas["ema20"], float)
        self.assertIsInstance(emas["ema50"], float)
        self.assertIsInstance(emas["ema200"], float)
        self.assertGreater(result["atr14"], 0.0)

    def test_xauusd_zero_volume_edge_case(self) -> None:
        candles = _make_synthetic_ohlcv(
            n=300, start_price=2450.0, drift=0.0003, vol=0.009, zero_volume=True, seed=202
        )
        current_price = candles[-1]["close"]

        result = compute_support_resistance(candles, current_price, "XAUUSD")
        _assert_no_nan_inf(self, result)
        self.assertGreaterEqual(len(result["resistances"]), 2)
        self.assertGreaterEqual(len(result["supports"]), 2)
        self.assertGreater(result["resistances"][0]["price"], current_price)
        self.assertLess(result["supports"][0]["price"], current_price)

    def test_strong_ath_uptrend_and_atl_downtrend_minimum_levels(self) -> None:
        # Monotonic strong uptrend (ATH: no historical swings above current_price)
        base_ts = 1704067200
        up_candles = []
        px = 2000.0
        for i in range(260):
            o = px
            c = px * 1.004
            up_candles.append(
                {
                    "time": base_ts + i * 86400,
                    "open": round(o, 2),
                    "high": round(c * 1.002, 2),
                    "low": round(o * 0.998, 2),
                    "close": round(c, 2),
                    "volume": 0.0,
                }
            )
            px = c

        ath_res = compute_support_resistance(up_candles, up_candles[-1]["close"], "XAUUSD")
        _assert_no_nan_inf(self, ath_res)
        self.assertGreaterEqual(len(ath_res["resistances"]), 2)
        self.assertGreaterEqual(len(ath_res["supports"]), 2)
        self.assertTrue(all(r["price"] > up_candles[-1]["close"] for r in ath_res["resistances"]))
        self.assertTrue(all(s["price"] < up_candles[-1]["close"] for s in ath_res["supports"]))

        # Monotonic strong downtrend (ATL: no historical swings below current_price)
        down_candles = []
        px = 90000.0
        for i in range(260):
            o = px
            c = px * 0.996
            down_candles.append(
                {
                    "time": base_ts + i * 86400,
                    "open": round(o, 2),
                    "high": round(o * 1.002, 2),
                    "low": round(c * 0.998, 2),
                    "close": round(c, 2),
                    "volume": 10000.0,
                }
            )
            px = c

        atl_res = compute_support_resistance(down_candles, down_candles[-1]["close"], "BTC")
        _assert_no_nan_inf(self, atl_res)
        self.assertGreaterEqual(len(atl_res["resistances"]), 2)
        self.assertGreaterEqual(len(atl_res["supports"]), 2)
        self.assertTrue(all(r["price"] > down_candles[-1]["close"] for r in atl_res["resistances"]))
        self.assertTrue(all(s["price"] < down_candles[-1]["close"] for s in atl_res["supports"]))

    def test_ema_series_format_and_short_history(self) -> None:
        candles_long = _make_synthetic_ohlcv(n=260, start_price=70000.0, seed=7)
        emas_long = compute_ema_series(candles_long)
        _assert_no_nan_inf(self, emas_long)

        self.assertEqual(set(emas_long.keys()), {"ema20", "ema50", "ema200"})
        self.assertEqual(len(emas_long["ema20"]), 260 - 20 + 1)
        self.assertEqual(len(emas_long["ema50"]), 260 - 50 + 1)
        self.assertEqual(len(emas_long["ema200"]), 260 - 200 + 1)

        for key in ("ema20", "ema50", "ema200"):
            prev_t = -1
            for pt in emas_long[key]:
                self.assertIsInstance(pt["time"], int)
                self.assertIsInstance(pt["value"], float)
                self.assertGreater(pt["time"], prev_t)
                self.assertEqual(pt["value"], round(pt["value"], 2))
                prev_t = pt["time"]

        # Short history (<200 bars): ema200 should be empty / None
        candles_short = candles_long[:120]
        emas_short = compute_ema_series(candles_short)
        self.assertEqual(emas_short["ema200"], [])
        self.assertGreater(len(emas_short["ema20"]), 0)
        self.assertGreater(len(emas_short["ema50"]), 0)

        sr_short = compute_support_resistance(candles_short, candles_short[-1]["close"], "BTC")
        self.assertIsNone(sr_short["emas"]["ema200"])
        self.assertIsInstance(sr_short["emas"]["ema20"], float)
        self.assertIsInstance(sr_short["emas"]["ema50"], float)

    def test_dict_of_arrays_duck_typing(self) -> None:
        candles = _make_synthetic_ohlcv(n=250, start_price=2600.0, zero_volume=True, seed=55)
        col_dict = {
            col: np.array([row[col] for row in candles])
            for col in ("time", "open", "high", "low", "close", "volume")
        }
        cur = candles[-1]["close"]
        res_list = compute_support_resistance(candles, cur, "XAUUSD")
        res_dict = compute_support_resistance(col_dict, cur, "XAUUSD")
        self.assertEqual(res_list, res_dict)


if __name__ == "__main__":
    unittest.main()
