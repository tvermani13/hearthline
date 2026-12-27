from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.engine.fred import FredSeriesLatest
from app.engine.market_hub import MarketHubMacroSnapshot, _parse_fedwatch_payload
from app.main import app


class MarketHubMacroTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_settings = {
            "database_path": settings.database_path,
            "market_hub_url": settings.market_hub_url,
            "fred_api_key": settings.fred_api_key,
            "rate_limit_enabled": settings.rate_limit_enabled,
            "registration_enabled": settings.registration_enabled,
        }
        settings.database_path = str(Path(self.temporary_directory.name) / "test.db")
        settings.market_hub_url = None
        settings.fred_api_key = None
        settings.rate_limit_enabled = False
        settings.registration_enabled = True
        app.state.rate_limiter.reset()
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()
        resp = self.client.post(
            "/api/auth/register",
            json={"name": "Macro Tester", "email": "macro@example.com", "password": "macrotestpassword1"},
        )
        self.assertEqual(resp.status_code, 201, resp.text)

    def tearDown(self) -> None:
        self.client_context.__exit__(None, None, None)
        for key, value in self.original_settings.items():
            setattr(settings, key, value)
        app.state.rate_limiter.reset()
        self.temporary_directory.cleanup()

    def test_macro_uses_market_hub_when_configured(self) -> None:
        settings.market_hub_url = "http://127.0.0.1:4010"
        fake_snapshot = MarketHubMacroSnapshot(
            sofr_series_id="SOFR",
            sofr_date="2026-12-14",
            sofr_value=0.0435,
            effr_series_id="EFFR",
            effr_date="2026-12-14",
            effr_value=0.0433,
            treasury_as_of_date="2026-12-14",
            treasury_nominal={"2Y": 0.0412, "10Y": 0.0428, "30Y": 0.0451},
        )
        with patch("app.routes.api.fetch_macro_from_market_hub", new=AsyncMock(return_value=fake_snapshot)):
            res = self.client.get("/api/macro")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["source"], "market-hub")
        self.assertEqual(body["sofr"], {"series_id": "SOFR", "date": "2026-12-14", "value": 0.0435})
        self.assertEqual(body["effr"], {"series_id": "EFFR", "date": "2026-12-14", "value": 0.0433})
        self.assertEqual(body["treasury_curve"]["nominal"]["10Y"], 0.0428)

    def test_macro_includes_fedwatch_when_available(self) -> None:
        settings.market_hub_url = "http://127.0.0.1:4010"
        fake_snapshot = MarketHubMacroSnapshot(
            sofr_series_id="SOFR",
            sofr_date="2026-12-26",
            sofr_value=0.0414,
            effr_series_id="EFFR",
            effr_date="2026-12-26",
            effr_value=0.0414,
            treasury_as_of_date="2026-12-26",
            treasury_nominal={"2Y": 0.041, "10Y": 0.043},
            fedwatch={
                "as_of_date": "2026-12-26",
                "completeness": "complete",
                "provider": "diy_zq",
                "source": "Yahoo Finance (CBOT ZQ Futures) + NY Fed/FRED",
                "license_tier": "personal_unofficial",
                "current_target_range": "4.00-4.25%",
                "next_meeting": {
                    "meeting_date": "2027-01-27",
                    "expected_change_bps": 21.5,
                    "cut_probability": 0.0,
                    "hold_probability": 0.14,
                    "hike_probability": 0.86,
                    "modal_range": "4.25-4.50%",
                    "modal_probability": 0.86,
                },
                "implied_curve": [
                    {
                        "horizon": "3M",
                        "target_date": "2027-03-26",
                        "implied_effr": 0.045432,
                        "delta_from_current_bps": 40.32,
                    }
                ],
            },
        )
        with patch("app.routes.api.fetch_macro_from_market_hub", new=AsyncMock(return_value=fake_snapshot)):
            res = self.client.get("/api/macro")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["fedwatch"]["next_meeting"]["meeting_date"], "2027-01-27")
        self.assertAlmostEqual(body["fedwatch"]["implied_curve"][0]["implied_effr"], 0.045432)

    def test_scenario_b_computes_deterministic_forward_sofr_rows_when_supplied(self) -> None:
        base_payload = {
            "portfolio": {
                "total_portfolio_value": 2_400_000,
                "weighted_average_cost_basis_pct": 0.42,
                "historical_volatility_annual": 0.18,
                "expected_equity_return_annual": 0.07,
                "broker_maintenance_requirement_ltv_max": 0.7,
            },
            "deal": {
                "property_purchase_price": 640_000,
                "down_payment_required": 160_000,
                "expected_monthly_rent": 4_100,
                "operating_expenses": 1_150,
                "expected_annual_appreciation": 0.03,
            },
            "loan_amount": 480_000,
            "sofr_rate": 0.0414,
            "broker_spread": 0.02,
        }
        # Without implied_forward_curve, forward_curve_rows is omitted (golden-compatible)
        plain = self.client.post("/api/scenario-b", json=base_payload)
        self.assertEqual(plain.status_code, 200, plain.text)
        self.assertNotIn("forward_curve_rows", plain.json())

        # With implied_forward_curve, deterministic forward SOFR cashflow rows are returned
        with_curve = self.client.post(
            "/api/scenario-b",
            json={
                **base_payload,
                "implied_forward_curve": [
                    {"horizon": "3M", "target_date": "2027-03-26", "delta_bps": 40.0},
                    {"horizon": "12M", "target_date": "2027-12-26", "delta_bps": -50.0},
                ],
            },
        )
        self.assertEqual(with_curve.status_code, 200, with_curve.text)
        rows = with_curve.json()["forward_curve_rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["horizon"], "3M")
        self.assertAlmostEqual(rows[0]["sofr_rate"], 0.0454, places=6)
        self.assertAlmostEqual(rows[0]["annual_rate"], 0.0654, places=6)
        self.assertEqual(rows[1]["horizon"], "12M")
        self.assertAlmostEqual(rows[1]["sofr_rate"], 0.0364, places=6)
        self.assertGreater(rows[1]["net_cashflow_monthly"], rows[0]["net_cashflow_monthly"])

    def test_parse_fedwatch_payload_normalizes_rates_and_rejects_empty(self) -> None:
        self.assertIsNone(_parse_fedwatch_payload({}))
        self.assertIsNone(_parse_fedwatch_payload({"data": {"meetings": []}}))
        parsed = _parse_fedwatch_payload(
            {
                "data": {
                    "asOfDate": "2026-12-26",
                    "completeness": "complete",
                    "provider": "diy_zq",
                    "source": "Yahoo Finance (CBOT ZQ Futures) + NY Fed/FRED",
                    "licenseTier": "personal_unofficial",
                    "currentTargetRangeBps": {"lower": 400, "upper": 425, "label": "4.00-4.25%"},
                    "meetings": [
                        {
                            "meetingDate": "2027-01-27",
                            "expectedChangeBps": 21.5,
                            "cutProbability": 0.0,
                            "holdProbability": 0.14,
                            "hikeProbability": 0.86,
                            "modalRange": {"label": "4.25-4.50%", "probability": 0.86},
                        }
                    ],
                    "impliedCurve": [
                        {
                            "horizon": "3M",
                            "targetDate": "2027-03-26",
                            "impliedEffr": 0.75,
                            "deltaFromCurrentBps": -339.0,
                        },
                        {
                            "horizon": "6M",
                            "targetDate": "2027-06-26",
                            "impliedEffr": "NaN",
                            "deltaFromCurrentBps": 0.0,
                        },
                    ],
                }
            }
        )
        self.assertIsNotNone(parsed)
        assert parsed is not None
        # Sub-1% rates must still divide by 100 (0.75% -> 0.0075, never 0.75!) and NaN rows are dropped
        self.assertEqual(len(parsed["implied_curve"]), 1)
        self.assertAlmostEqual(parsed["implied_curve"][0]["implied_effr"], 0.0075, places=6)
        self.assertEqual(parsed["next_meeting"]["modal_range"], "4.25-4.50%")

    def test_macro_falls_back_to_fred_when_market_hub_unavailable(self) -> None:
        settings.market_hub_url = "http://127.0.0.1:4010"
        settings.fred_api_key = "demo-fred-key"
        with (
            patch("app.routes.api.fetch_macro_from_market_hub", new=AsyncMock(side_effect=RuntimeError("hub down"))),
            patch(
                "app.routes.api.fetch_latest_observation",
                new=AsyncMock(
                    side_effect=[
                        FredSeriesLatest(series_id="SOFR", date="2026-12-13", value=4.40),
                        FredSeriesLatest(series_id="EFFR", date="2026-12-13", value=4.33),
                    ]
                ),
            ),
        ):
            res = self.client.get("/api/macro")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["source"], "fred")
        self.assertAlmostEqual(body["sofr"]["value"], 0.044)
        self.assertAlmostEqual(body["effr"]["value"], 0.0433)

    def test_macro_falls_back_to_placeholders_when_both_unavailable(self) -> None:
        settings.market_hub_url = "http://127.0.0.1:4010"
        settings.fred_api_key = None
        with patch("app.routes.api.fetch_macro_from_market_hub", new=AsyncMock(side_effect=RuntimeError("hub down"))):
            res = self.client.get("/api/macro")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["source"], "fallback")
