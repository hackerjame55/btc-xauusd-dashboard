"""End-to-end API tests for app.main using unittest, requests, and local uvicorn."""

from __future__ import annotations

import socket
import threading
import time
import unittest
from unittest.mock import patch

import requests
import uvicorn

from app import main as app_main
from app.models import (
    AssetDashboardResponse,
    HealthResponse,
    NewsResponse,
    OverviewResponse,
)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class TestApiEndpoints(unittest.TestCase):
    """Run FastAPI via uvicorn on an ephemeral localhost port with fast offline fallback."""

    server: uvicorn.Server
    server_thread: threading.Thread
    base_url: str
    client: requests.Session
    _orig_session_request = None
    _request_patcher = None

    @classmethod
    def setUpClass(cls) -> None:
        # Block outbound internet calls during unit tests so market/news services
        # immediately use deterministic offline fallbacks, while allowing localhost
        # requests to hit our ephemeral uvicorn server.
        cls._orig_session_request = requests.sessions.Session.request

        def _guarded_request(self, method, url, *args, **kwargs):
            url_str = str(url)
            if url_str.startswith("http://127.0.0.1") or url_str.startswith("http://localhost"):
                return cls._orig_session_request(self, method, url, *args, **kwargs)
            raise requests.ConnectionError(f"Offline test mode blocked external URL: {url_str}")

        cls._request_patcher = patch.object(
            requests.sessions.Session, "request", new=_guarded_request
        )
        cls._request_patcher.start()

        app_main.clear_analytics_cache()

        cls.client = requests.Session()
        cls.client.trust_env = False

        port = _get_free_port()
        cls.base_url = f"http://127.0.0.1:{port}"
        config = uvicorn.Config(
            app_main.app,
            host="127.0.0.1",
            port=port,
            log_level="error",
        )
        cls.server = uvicorn.Server(config)
        cls.server.install_signal_handlers = lambda: None
        cls.server_thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.server_thread.start()

        # Wait for server readiness
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                resp = cls.client.get(f"{cls.base_url}/api/health", timeout=1.0)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                time.sleep(0.1)
        cls.tearDownClass()
        raise RuntimeError("Timed out waiting for local uvicorn test server to start.")

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "client", None) is not None:
            cls.client.close()
        if getattr(cls, "server", None) is not None:
            cls.server.should_exit = True
        if getattr(cls, "server_thread", None) is not None:
            cls.server_thread.join(timeout=5.0)
        if getattr(cls, "_request_patcher", None) is not None:
            cls._request_patcher.stop()

    def test_root_and_static_assets(self) -> None:
        resp = self.client.get(f"{self.base_url}/", timeout=5.0)
        self.assertEqual(resp.status_code, 200)
        content_type = resp.headers.get("content-type", "")
        self.assertTrue(
            "text/html" in content_type or "application/json" in content_type,
            f"Unexpected content-type for /: {content_type}",
        )
        if "text/html" in content_type:
            r_css = self.client.get(f"{self.base_url}/static/styles.css", timeout=5.0)
            r_js = self.client.get(f"{self.base_url}/static/app.js", timeout=5.0)
            self.assertEqual(r_css.status_code, 200)
            self.assertEqual(r_js.status_code, 200)

    def test_health_endpoint(self) -> None:
        resp = self.client.get(f"{self.base_url}/api/health", timeout=5.0)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        HealthResponse.model_validate(data)
        self.assertEqual(data["status"], "ok")
        self.assertIn("timestamp", data)
        self.assertIn("cache", data)
        self.assertIn("market_data", data["cache"])
        self.assertIn("analytics", data["cache"])

    def test_overview_endpoint(self) -> None:
        resp = self.client.get(f"{self.base_url}/api/overview", timeout=20.0)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        OverviewResponse.model_validate(data)
        self.assertIn("assets", data)
        self.assertIn("updated_at", data)

        for sym in ("BTC", "XAUUSD"):
            self.assertIn(sym, data["assets"])
            card = data["assets"][sym]
            self.assertIn("ticker", card)
            self.assertEqual(card["ticker"]["symbol"], sym)
            self.assertGreater(card["ticker"]["price"], 0)
            self.assertIn("nearest_support", card)
            self.assertIn("nearest_resistance", card)
            self.assertIn("forecast_summary", card)
            fs = card["forecast_summary"]
            for key in (
                "predicted_close",
                "predicted_return_pct",
                "range_low_p10",
                "range_high_p90",
                "direction",
                "confidence_score",
                "regime",
            ):
                self.assertIn(key, fs)
            self.assertLessEqual(fs["range_low_p10"], fs["predicted_close"])
            self.assertLessEqual(fs["predicted_close"], fs["range_high_p90"])
            self.assertIn("news_sentiment", card)
            self.assertIn("score", card["news_sentiment"])
            self.assertIn("label", card["news_sentiment"])

    def test_asset_btc_1d_and_cache(self) -> None:
        app_main.clear_analytics_cache()
        resp1 = self.client.get(
            f"{self.base_url}/api/asset/BTC",
            params={"timeframe": "1d"},
            timeout=20.0,
        )
        self.assertEqual(resp1.status_code, 200)
        data = resp1.json()
        AssetDashboardResponse.model_validate(data)

        self.assertEqual(data["symbol"], "BTC")
        self.assertEqual(data["timeframe"], "1d")
        self.assertIn("ticker", data)
        self.assertIn("candles", data)
        self.assertGreater(len(data["candles"]), 50)
        self.assertIn("ema_series", data)
        self.assertIn("ema20", data["ema_series"])
        self.assertIn("ema50", data["ema_series"])
        self.assertIn("ema200", data["ema_series"])
        self.assertIn("support_resistance", data)
        self.assertIn("forecast", data)
        self.assertIn("data_source", data)
        self.assertIn("is_fallback", data)
        self.assertIn("updated_at", data)

        # Verify strictly ascending candle timestamps
        times = [c["time"] for c in data["candles"]]
        self.assertEqual(times, sorted(set(times)))

        # Verify S/R ordering relative to current price
        price = data["ticker"]["price"]
        sr = data["support_resistance"]
        self.assertGreaterEqual(len(sr["supports"]), 1)
        self.assertGreaterEqual(len(sr["resistances"]), 1)
        self.assertLess(sr["supports"][0]["price"], price)
        self.assertGreater(sr["resistances"][0]["price"], price)

        # Verify forecast monotonicity & metrics
        fc = data["forecast"]
        self.assertLessEqual(fc["range_low_p10"], fc["predicted_close"])
        self.assertLessEqual(fc["predicted_close"], fc["range_high_p90"])
        self.assertIn("backtest_metrics", fc)
        self.assertIn("top_features", fc)

        # Second call should hit analytics cache
        health_before = self.client.get(f"{self.base_url}/api/health", timeout=5.0).json()
        hits_before = health_before["cache"]["analytics"]["hits"]

        resp2 = self.client.get(
            f"{self.base_url}/api/asset/BTC",
            params={"timeframe": "1d"},
            timeout=10.0,
        )
        self.assertEqual(resp2.status_code, 200)

        health_after = self.client.get(f"{self.base_url}/api/health", timeout=5.0).json()
        self.assertGreater(health_after["cache"]["analytics"]["hits"], hits_before)

        # force=true should bypass analytics cache and increment misses
        misses_before = health_after["cache"]["analytics"]["misses"]
        resp3 = self.client.get(
            f"{self.base_url}/api/asset/BTC",
            params={"timeframe": "1d", "force": "true"},
            timeout=20.0,
        )
        self.assertEqual(resp3.status_code, 200)
        health_forced = self.client.get(f"{self.base_url}/api/health", timeout=5.0).json()
        self.assertGreater(health_forced["cache"]["analytics"]["misses"], misses_before)

    def test_asset_xauusd_4h_and_case_insensitivity(self) -> None:
        resp = self.client.get(
            f"{self.base_url}/api/asset/xauusd",
            params={"timeframe": "4H"},
            timeout=20.0,
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        AssetDashboardResponse.model_validate(data)
        self.assertEqual(data["symbol"], "XAUUSD")
        self.assertEqual(data["timeframe"], "4h")
        self.assertGreater(len(data["candles"]), 20)
        self.assertIn("support_resistance", data)
        self.assertIn("forecast", data)

    def test_news_endpoint_and_filters(self) -> None:
        resp_all = self.client.get(f"{self.base_url}/api/news", timeout=10.0)
        self.assertEqual(resp_all.status_code, 200)
        data = resp_all.json()
        NewsResponse.model_validate(data)
        self.assertIn("items", data)
        self.assertIn("sentiment_summary", data)
        self.assertIn("is_fallback", data)
        self.assertIn("updated_at", data)
        for key in ("ALL", "BTC", "XAUUSD", "MACRO", "FOREXFACTORY"):
            self.assertIn(key, data["sentiment_summary"])
        self.assertIn("economic_calendar", data)
        self.assertGreaterEqual(len(data["economic_calendar"]), 1)
        self.assertGreaterEqual(data["high_impact_count"], 1)
        self.assertIn("market_pressure", data)
        for sym in ("BTC", "XAUUSD"):
            self.assertIn(sym, data["market_pressure"])
            p = data["market_pressure"][sym]
            self.assertAlmostEqual(p["buy_pct"] + p["sell_pct"], 100.0, places=1)
            self.assertGreaterEqual(p["buy_pct"], 5.0)
            self.assertLessEqual(p["buy_pct"], 95.0)
            self.assertIn("candle_pressure_pct", p["components"])
            self.assertIn("rsi_1h", p["components"])

        resp_pressure = self.client.get(f"{self.base_url}/api/pressure", timeout=10.0)
        self.assertEqual(resp_pressure.status_code, 200)
        pr_data = resp_pressure.json()
        self.assertIn("BTC", pr_data["assets"])
        self.assertIn("XAUUSD", pr_data["assets"])

        resp_ff = self.client.get(
            f"{self.base_url}/api/news",
            params={"asset": "forexfactory"},
            timeout=10.0,
        )
        self.assertEqual(resp_ff.status_code, 200)
        ff_data = resp_ff.json()
        self.assertGreaterEqual(len(ff_data["items"]), 1)
        for item in ff_data["items"]:
            self.assertIn("FOREXFACTORY", item["asset_tags"])

        resp_cal = self.client.get(
            f"{self.base_url}/api/calendar",
            params={"impact": "high", "country": "usd"},
            timeout=10.0,
        )
        self.assertEqual(resp_cal.status_code, 200)
        cal_data = resp_cal.json()
        self.assertGreaterEqual(len(cal_data["events"]), 1)
        for ev in cal_data["events"]:
            self.assertEqual(ev["impact"], "High")
            self.assertEqual(ev["country"], "USD")

        resp_bad_cal = self.client.get(
            f"{self.base_url}/api/calendar",
            params={"impact": "EXTREME"},
            timeout=5.0,
        )
        self.assertEqual(resp_bad_cal.status_code, 400)

        resp_filtered = self.client.get(
            f"{self.base_url}/api/news",
            params={"asset": "btc", "sentiment": "bullish"},
            timeout=10.0,
        )
        self.assertEqual(resp_filtered.status_code, 200)
        filtered = resp_filtered.json()
        for item in filtered["items"]:
            self.assertIn("BTC", item["asset_tags"])
            self.assertEqual(item["sentiment"], "Bullish")

    def test_invalid_inputs_return_400(self) -> None:
        r_bad_sym = self.client.get(f"{self.base_url}/api/asset/INVALID", timeout=5.0)
        self.assertEqual(r_bad_sym.status_code, 400)

        r_bad_tf = self.client.get(
            f"{self.base_url}/api/asset/BTC",
            params={"timeframe": "15m"},
            timeout=5.0,
        )
        self.assertEqual(r_bad_tf.status_code, 400)

        r_bad_asset = self.client.get(
            f"{self.base_url}/api/news",
            params={"asset": "DOGE"},
            timeout=5.0,
        )
        self.assertEqual(r_bad_asset.status_code, 400)

        r_bad_sent = self.client.get(
            f"{self.base_url}/api/news",
            params={"sentiment": "Euphoric"},
            timeout=5.0,
        )
        self.assertEqual(r_bad_sent.status_code, 400)


if __name__ == "__main__":
    unittest.main()
