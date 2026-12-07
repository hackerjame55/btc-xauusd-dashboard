"""Unit tests for app.services.news_service covering RSS/Atom parsing, dedup, sentiment, tagging, and filtering."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from app.services import news_service

SAMPLE_RSS2_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Crypto &amp; Gold Feed</title>
    <item>
      <title>Bitcoin surges to record high as BlackRock spot ETF inflows accelerate - CoinDesk</title>
      <link>https://example.com/btc-etf-rally</link>
      <description>&lt;p&gt;Institutional &lt;b&gt;buying&lt;/b&gt; lifted BTC after strong ETF inflows.&lt;/p&gt;</description>
      <pubDate>Sun, 06 Dec 2026 11:30:00 GMT</pubDate>
      <source url="https://coindesk.com">CoinDesk</source>
    </item>
    <item>
      <title>Bitcoin surges to record high as BlackRock spot ETF inflows accelerate strongly</title>
      <link>https://example.com/btc-etf-rally-dup</link>
      <description>Duplicate near-identical story from another outlet.</description>
      <pubDate>Sun, 06 Dec 2026 11:00:00 GMT</pubDate>
    </item>
    <item>
      <title>SEC lawsuit triggers crypto crackdown warning and exchange outflows</title>
      <link>https://example.com/sec-crackdown</link>
      <description>Bearish selloff pressure hit altcoins and Bitcoin futures amid liquidations.</description>
      <pubDate>Sun, 06 Dec 2026 10:15:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Gold &amp; Macro Atom Feed</title>
  <entry>
    <title>Gold bullion holds steady as Federal Reserve awaits CPI inflation data</title>
    <link rel="alternate" href="https://example.com/gold-fed-cpi"/>
    <summary type="html">&lt;div&gt;XAUUSD traders eye upcoming FOMC interest rate decision and CPI print.&lt;/div&gt;</summary>
    <updated>2026-12-06T12:00:00Z</updated>
  </entry>
  <entry>
    <title>Gold plunges as stronger dollar and hawkish Fed rate hike fears trigger selloff</title>
    <link rel="alternate" href="https://example.com/gold-selloff"/>
    <summary>Spot gold dropped sharply after sticky inflation pushed Treasury yields higher.</summary>
    <published>2026-12-06T09:45:00Z</published>
  </entry>
  <entry>
    <title>Middle East conflict lifts safe-haven gold demand amid tariff war</title>
    <link rel="alternate" href="https://example.com/gold-geopolitics"/>
    <summary>Bullion rallied on geopolitical risk and central bank buying.</summary>
    <updated>2026-12-06T11:50:00Z</updated>
  </entry>
</feed>
"""


class TestNewsService(unittest.TestCase):
    def setUp(self) -> None:
        news_service.clear_news_cache()

    def tearDown(self) -> None:
        news_service.clear_news_cache()

    def test_parse_rss2_xml_strips_html_and_cleans_source(self) -> None:
        items = news_service.parse_rss_xml(SAMPLE_RSS2_XML, feed_name="Google News BTC", default_asset="BTC")
        self.assertEqual(len(items), 3)

        first = items[0]
        self.assertEqual(first["source"], "CoinDesk")
        self.assertNotIn(" - CoinDesk", first["title"])
        self.assertNotIn("<p>", first["summary"])
        self.assertNotIn("<b>", first["summary"])
        self.assertEqual(first["url"], "https://example.com/btc-etf-rally")
        self.assertEqual(first["sentiment"], "Bullish")
        self.assertGreater(first["sentiment_score"], 0.15)
        self.assertIn("BTC", first["asset_tags"])
        self.assertIn("ETF", first["impact_tags"])
        self.assertIsInstance(first["published_ts"], int)
        self.assertTrue(first["published_at"].endswith("Z"))

        third = items[2]
        self.assertEqual(third["sentiment"], "Bearish")
        self.assertLess(third["sentiment_score"], -0.15)
        self.assertIn("REGULATION", third["impact_tags"])

    def test_parse_atom_xml_handles_namespaces_and_iso_dates(self) -> None:
        items = news_service.parse_rss_xml(SAMPLE_ATOM_XML, feed_name="Atom Gold", default_asset="XAUUSD")
        self.assertEqual(len(items), 3)

        first = items[0]
        self.assertEqual(first["url"], "https://example.com/gold-fed-cpi")
        self.assertEqual(first["published_at"], "2026-12-06T12:00:00Z")
        self.assertNotIn("<div>", first["summary"])
        self.assertIn("XAUUSD", first["asset_tags"])
        self.assertIn("MACRO", first["asset_tags"])
        self.assertIn("FED/FOMC", first["impact_tags"])
        self.assertIn("CPI/INFLATION", first["impact_tags"])

        third = items[2]
        self.assertIn("GEOPOLITICS", third["impact_tags"])
        self.assertEqual(third["sentiment"], "Bullish")

    def test_parse_malformed_or_empty_xml_returns_empty_list(self) -> None:
        self.assertEqual(news_service.parse_rss_xml("", "Empty", "BTC"), [])
        self.assertEqual(news_service.parse_rss_xml("<rss><broken>", "Broken", "BTC"), [])

    def test_deduplicate_news_items_removes_exact_and_similar_titles(self) -> None:
        raw_items = news_service.parse_rss_xml(SAMPLE_RSS2_XML, feed_name="Feed", default_asset="BTC")
        # Add an exact duplicate with older timestamp
        exact_dup = dict(raw_items[0])
        exact_dup["published_ts"] = raw_items[0]["published_ts"] - 3600
        raw_items.append(exact_dup)

        deduped = news_service.deduplicate_news_items(raw_items)
        # 4 raw items -> 2 duplicates removed -> 2 unique items remaining
        self.assertEqual(len(deduped), 2)
        # Sorted newest first
        self.assertGreaterEqual(deduped[0]["published_ts"], deduped[1]["published_ts"])
        # Kept the newer timestamp for the deduplicated headline
        self.assertEqual(deduped[0]["url"], "https://example.com/btc-etf-rally")

    def test_classify_sentiment_bullish_bearish_neutral_and_bounds(self) -> None:
        bull_label, bull_score = news_service.classify_sentiment(
            "Bitcoin surges to all-time high on record ETF inflows and dovish rate cut",
            "Institutional accumulation and strong demand drive breakout rally.",
        )
        self.assertEqual(bull_label, "Bullish")
        self.assertGreaterEqual(bull_score, 0.15)
        self.assertLessEqual(bull_score, 1.0)

        bear_label, bear_score = news_service.classify_sentiment(
            "Gold crashes after hawkish Fed rate hike and sticky inflation warning",
            "Heavy selloff and outflows trigger sharp decline.",
        )
        self.assertEqual(bear_label, "Bearish")
        self.assertLessEqual(bear_score, -0.15)
        self.assertGreaterEqual(bear_score, -1.0)

        neut_label, neut_score = news_service.classify_sentiment(
            "Traders review quarterly market calendar ahead of Friday session",
            "Scheduled macroeconomic releases are due later this week.",
        )
        self.assertEqual(neut_label, "Neutral")
        self.assertEqual(neut_score, 0.0)

        # Negation flips positive cue
        neg_label, neg_score = news_service.classify_sentiment(
            "Bitcoin fails to rally as traders stay cautious",
            "",
        )
        self.assertLess(neg_score, 0.0)
        self.assertIn(neg_label, ("Bearish", "Neutral"))

    def test_extract_tags_assets_and_all_impact_categories(self) -> None:
        assets, impacts = news_service.extract_tags(
            "Fed FOMC rate cut and CPI inflation boost Bitcoin ETF and Gold amid tariff war and SEC regulation",
            "",
            default_asset="MACRO",
        )
        self.assertEqual(assets, ["BTC", "XAUUSD", "MACRO"])
        self.assertEqual(
            impacts,
            ["FED/FOMC", "CPI/INFLATION", "ETF", "GEOPOLITICS", "REGULATION"],
        )

        # Fallback to default_asset when no asset keyword appears
        fallback_assets, fallback_impacts = news_service.extract_tags(
            "Exchange announces scheduled maintenance window",
            "Routine weekend infrastructure upgrade.",
            default_asset="BTC",
        )
        self.assertEqual(fallback_assets, ["BTC"])
        self.assertEqual(fallback_impacts, [])

    def test_get_news_filtering_summary_and_caching_with_mocked_http(self) -> None:
        def fake_get(url: str, **kwargs):
            resp = MagicMock()
            resp.raise_for_status.return_value = None
            low = url.lower()
            if "faireconomy" in low and low.endswith(".json"):
                resp.json.return_value = [
                    {
                        "title": "CPI y/y",
                        "country": "USD",
                        "date": "2026-12-10T13:30:00-05:00",
                        "impact": "High",
                        "forecast": "2.7%",
                        "previous": "2.6%",
                    },
                    {
                        "title": "Unemployment Claims",
                        "country": "USD",
                        "date": "2026-12-11T08:30:00-05:00",
                        "impact": "Medium",
                        "forecast": "218K",
                        "previous": "215K",
                    },
                ]
                return resp
            if "translate.googleapis.com" in low:
                raise OSError("skip live translate in offline test")
            if "gold" in low or "federal" in low:
                resp.text = SAMPLE_ATOM_XML
            elif "forexfactory.com" in low:
                resp.text = "<rss version='2.0'><channel></channel></rss>"
            else:
                resp.text = SAMPLE_RSS2_XML
            return resp

        with patch("app.services.news_service.requests.get", side_effect=fake_get) as mock_get:
            all_res = news_service.get_news(asset="ALL", sentiment="ALL", force_refresh=True)
            self.assertFalse(all_res["is_fallback"])
            self.assertFalse(all_res["calendar_is_fallback"])
            self.assertEqual(all_res["high_impact_count"], 1)
            self.assertEqual(len(all_res["economic_calendar"]), 2)
            self.assertTrue(all_res["updated_at"].endswith("Z"))
            # 2 unique from RSS2 + 3 unique from Atom = 5 unique items
            self.assertEqual(len(all_res["items"]), 5)
            # Every item is localized to Thai and preserves title_en
            for it in all_res["items"]:
                self.assertTrue(it["is_translated"])
                self.assertTrue(it["title_en"])
                self.assertRegex(it["title"], r"[\u0E00-\u0E7F]")

            # Verify sorted newest first
            timestamps = [it["published_ts"] for it in all_res["items"]]
            self.assertEqual(timestamps, sorted(timestamps, reverse=True))

            # Verify sentiment_summary schema and invariants
            summary = all_res["sentiment_summary"]
            for key in ("ALL", "BTC", "XAUUSD", "MACRO"):
                self.assertIn(key, summary)
                bucket = summary[key]
                self.assertGreaterEqual(bucket["score"], -100.0)
                self.assertLessEqual(bucket["score"], 100.0)
                self.assertIn(bucket["label"], ("Bullish", "Bearish", "Neutral"))
                self.assertEqual(
                    bucket["bullish"] + bucket["bearish"] + bucket["neutral"],
                    bucket["total"],
                )
            self.assertEqual(summary["ALL"]["total"], 5)

            initial_call_count = mock_get.call_count

            # Filtering should hit cache without making new HTTP requests
            btc_bull = news_service.get_news(asset="BTC", sentiment="Bullish", force_refresh=False)
            self.assertEqual(mock_get.call_count, initial_call_count)
            self.assertGreaterEqual(len(btc_bull["items"]), 1)
            for item in btc_bull["items"]:
                self.assertIn("BTC", item["asset_tags"])
                self.assertEqual(item["sentiment"], "Bullish")

            gold_bear = news_service.get_news(asset="XAUUSD", sentiment="Bearish", force_refresh=False)
            self.assertEqual(mock_get.call_count, initial_call_count)
            self.assertEqual(len(gold_bear["items"]), 1)
            self.assertIn("XAUUSD", gold_bear["items"][0]["asset_tags"])
            self.assertEqual(gold_bear["items"][0]["sentiment"], "Bearish")

            # force_refresh=True triggers fresh network calls
            news_service.get_news(asset="ALL", sentiment="ALL", force_refresh=True)
            self.assertGreater(mock_get.call_count, initial_call_count)

    def test_get_news_returns_curated_fallback_when_all_feeds_fail(self) -> None:
        with patch("app.services.news_service.requests.get", side_effect=OSError("offline")):
            res = news_service.get_news(asset="ALL", sentiment="ALL", force_refresh=True)
            self.assertTrue(res["is_fallback"])
            self.assertGreaterEqual(len(res["items"]), 8)
            self.assertGreater(res["sentiment_summary"]["BTC"]["total"], 0)
            self.assertGreater(res["sentiment_summary"]["XAUUSD"]["total"], 0)
            self.assertGreater(res["sentiment_summary"]["MACRO"]["total"], 0)

            required_keys = {
                "id",
                "title",
                "title_en",
                "url",
                "source",
                "published_at",
                "published_ts",
                "asset_tags",
                "sentiment",
                "sentiment_score",
                "impact_tags",
                "summary",
                "is_translated",
            }
            for item in res["items"]:
                self.assertEqual(set(item.keys()), required_keys)
                self.assertRegex(item["title"], r"[\u0E00-\u0E7F]")
                self.assertRegex(item["summary"], r"[\u0E00-\u0E7F]")

            self.assertTrue(res["calendar_is_fallback"])
            self.assertGreaterEqual(len(res["economic_calendar"]), 6)
            self.assertGreater(res["high_impact_count"], 0)
            self.assertGreater(res["sentiment_summary"]["FOREXFACTORY"]["total"], 0)

    def test_parse_forexfactory_json_and_xml_localizes_to_thai(self) -> None:
        raw_json = [
            {
                "title": "Federal Funds Rate",
                "country": "USD",
                "date": "2026-12-16T14:00:00-05:00",
                "impact": "High",
                "forecast": "4.50%",
                "previous": "4.75%",
            },
            {
                "title": "Minor Bond Auction",
                "country": "NZD",
                "date": "2026-12-16T18:00:00-05:00",
                "impact": "Low",
                "forecast": "",
                "previous": "",
            },
        ]
        events = news_service.parse_forexfactory_json(raw_json)
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev["country"], "USD")
        self.assertEqual(ev["impact"], "High")
        self.assertRegex(ev["title"], r"[\u0E00-\u0E7F]")
        self.assertRegex(ev["impact_note_th"], r"[\u0E00-\u0E7F]")
        self.assertIn("น.", ev["time_th"])
        self.assertIn("XAUUSD", ev["affected_assets"])
        self.assertIn("BTC", ev["affected_assets"])

        sample_xml = """<?xml version="1.0" encoding="utf-8"?>
        <weeklyevents>
          <event>
            <title>Non-Farm Employment Change</title>
            <country>USD</country>
            <date>12-11-2026</date>
            <time>8:30am</time>
            <impact>High</impact>
            <forecast>185K</forecast>
            <previous>192K</previous>
          </event>
        </weeklyevents>"""
        xml_events = news_service.parse_forexfactory_xml(sample_xml)
        self.assertEqual(len(xml_events), 1)
        self.assertIn("Non-Farm", xml_events[0]["title_en"])
        self.assertRegex(xml_events[0]["title"], r"[\u0E00-\u0E7F]")

    def test_translate_to_thai_live_and_offline_fallback(self) -> None:
        fake_resp = MagicMock()
        fake_resp.raise_for_status.return_value = None
        fake_resp.json.return_value = [[["บิทคอยน์พุ่งทะลุแนวต้านสำคัญ", "Bitcoin breaks key resistance", None, None, 10]]]

        with patch("app.services.news_service.requests.get", return_value=fake_resp):
            th = news_service.translate_to_thai("Bitcoin breaks key resistance", use_network=True)
            self.assertEqual(th, "บิทคอยน์พุ่งทะลุแนวต้านสำคัญ")

        offline_th = news_service.translate_to_thai(
            "Gold surges on safe-haven demand ahead of FOMC",
            use_network=False,
        )
        self.assertRegex(offline_th, r"[\u0E00-\u0E7F]")


if __name__ == "__main__":
    unittest.main()
