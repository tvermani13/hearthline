from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class MarketHubMacroSnapshot:
    sofr_series_id: str
    sofr_date: str | None
    sofr_value: float | None
    effr_series_id: str
    effr_date: str | None
    effr_value: float | None
    treasury_as_of_date: str | None = None
    treasury_nominal: dict[str, float] | None = None
    fedwatch: dict | None = None


def _finite_float(value: float | int | str | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _to_decimal_rate(value: float | int | str | None) -> float | None:
    """Convert Market Hub percentage-point rates (unit='percent', e.g. 4.14 or 0.75) to decimals."""
    val = _finite_float(value)
    if val is None:
        return None
    return val / 100.0


def _parse_fedwatch_payload(payload: dict) -> dict | None:
    data = payload.get("data")
    if not isinstance(data, dict):
        return None
    meetings = data.get("meetings")
    if not isinstance(meetings, list) or not meetings:
        return None
    first = meetings[0]
    if not isinstance(first, dict) or not first.get("meetingDate"):
        return None

    implied_curve: list[dict] = []
    for pt in data.get("impliedCurve") or []:
        if not isinstance(pt, dict):
            continue
        horizon = pt.get("horizon")
        effr = _to_decimal_rate(pt.get("impliedEffr"))
        delta_bps = _finite_float(pt.get("deltaFromCurrentBps"))
        if horizon is None or effr is None or delta_bps is None:
            continue
        implied_curve.append(
            {
                "horizon": str(horizon),
                "target_date": pt.get("targetDate"),
                "implied_effr": effr,
                "delta_from_current_bps": delta_bps,
            }
        )

    modal = first.get("modalRange") if isinstance(first.get("modalRange"), dict) else None
    target = data.get("currentTargetRangeBps") if isinstance(data.get("currentTargetRangeBps"), dict) else None

    return {
        "as_of_date": data.get("asOfDate"),
        "completeness": data.get("completeness"),
        "provider": data.get("provider"),
        "source": data.get("source"),
        "license_tier": data.get("licenseTier"),
        "current_target_range": target.get("label") if target else None,
        "next_meeting": {
            "meeting_date": first.get("meetingDate"),
            "expected_change_bps": _finite_float(first.get("expectedChangeBps")),
            "cut_probability": _finite_float(first.get("cutProbability")),
            "hold_probability": _finite_float(first.get("holdProbability")),
            "hike_probability": _finite_float(first.get("hikeProbability")),
            "modal_range": modal.get("label") if modal else None,
            "modal_probability": _finite_float(modal.get("probability")) if modal else None,
        },
        "implied_curve": implied_curve,
    }


async def fetch_macro_from_market_hub(
    *,
    base_url: str,
    sofr_series_id: str = "SOFR",
    effr_series_id: str = "EFFR",
    timeout_seconds: float = 5.0,
) -> MarketHubMacroSnapshot:
    root = base_url.rstrip("/")
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        sofr_res, effr_res, curve_res, fedwatch_res = await asyncio.gather(
            client.get(f"{root}/v1/macro/series/{sofr_series_id}"),
            client.get(f"{root}/v1/macro/series/{effr_series_id}"),
            client.get(f"{root}/v1/macro/curves/treasury"),
            client.get(f"{root}/v1/macro/fedwatch", params={"meetings": 6}),
            return_exceptions=True,
        )

    if isinstance(sofr_res, Exception):
        raise sofr_res
    if isinstance(effr_res, Exception):
        raise effr_res

    sofr_res.raise_for_status()
    effr_res.raise_for_status()
    sofr_latest = (sofr_res.json().get("data") or {}).get("latest") or {}
    effr_latest = (effr_res.json().get("data") or {}).get("latest") or {}

    treasury_as_of: str | None = None
    treasury_nominal: dict[str, float] | None = None
    if not isinstance(curve_res, Exception) and curve_res.status_code == 200:
        curve_data = curve_res.json().get("data") or {}
        treasury_as_of = curve_data.get("asOfDate")
        nominal_list = curve_data.get("nominal") or []
        if nominal_list:
            parsed_nominal = {
                str(row["tenor"]): dec
                for row in nominal_list
                if row.get("tenor") is not None
                and (dec := _to_decimal_rate(row.get("rate"))) is not None
            }
            if parsed_nominal:
                treasury_nominal = parsed_nominal

    fedwatch: dict | None = None
    if not isinstance(fedwatch_res, Exception) and fedwatch_res.status_code == 200:
        try:
            fedwatch = _parse_fedwatch_payload(fedwatch_res.json())
        except Exception:
            fedwatch = None

    return MarketHubMacroSnapshot(
        sofr_series_id=sofr_series_id,
        sofr_date=sofr_latest.get("observationDate"),
        sofr_value=_to_decimal_rate(sofr_latest.get("value")),
        effr_series_id=effr_series_id,
        effr_date=effr_latest.get("observationDate"),
        effr_value=_to_decimal_rate(effr_latest.get("value")),
        treasury_as_of_date=treasury_as_of,
        treasury_nominal=treasury_nominal,
        fedwatch=fedwatch,
    )
