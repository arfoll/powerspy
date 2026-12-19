#!/usr/bin/env python3
"""Optional read-only helper to fetch recent HA history into gitignored data/.

Uses only Python stdlib HTTP GETs against your Home Assistant REST API:

    export HA_URL="http://homeassistant.local:8123"
    export HA_TOKEN="<long-lived access token>"
    python3 tools/fetch_sample_history.py --hours 48 --output data/ha_history.json
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _request_json(url: str, token: str, timeout: int = 60, *, insecure: bool = False) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="GET",
    )
    context = ssl._create_unverified_context() if insecure else None
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=context) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = ""
        try:
            body = err.read().decode("utf-8", errors="replace").strip()[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {err.code} {err.reason}: {body}") from err


def _interesting_states(states: list[dict[str, Any]]) -> list[str]:
    """Select power, meter, environmental, occupancy and appliance entities."""
    domains = {
        "binary_sensor",
        "light",
        "switch",
        "media_player",
        "climate",
        "water_heater",
        "cover",
        "vacuum",
        "fan",
        "device_tracker",
        "person",
        "zone",
        "input_boolean",
        "number",
        "input_number",
    }
    sensor_classes = {
        "power",
        "current",
        "voltage",
        "energy",
        "humidity",
        "temperature",
        "water",
        "volume_flow_rate",
        "pm25",
        "pm10",
        "volatile_organic_compounds",
        "carbon_dioxide",
        "illuminance",
        "sound_pressure",
    }
    units = {
        "w",
        "kw",
        "a",
        "v",
        "l/min",
        "l/h",
        "m3/h",
        "m³/h",
        "%",
        "°c",
        "°f",
        "ppm",
        "ppb",
        "µg/m³",
        "lx",
        "db",
        "dba",
    }
    keywords = (
        "power",
        "load",
        "phase",
        "compressor",
        "cu401b",
        "heat_pump",
        "heatpump",
        "dhw",
        "thermal",
        "water_flow",
        "flow",
        "humidity",
        "co2",
        "voc",
        "pm25",
        "door",
        "window",
        "vibration",
        "motion",
        "occupancy",
        "presence",
    )
    result: list[str] = []
    for state in states:
        entity_id = str(state.get("entity_id") or "")
        if "." not in entity_id:
            continue
        domain = entity_id.split(".", 1)[0]
        if state.get("state") in ("unavailable", "unknown", "", None):
            continue
        attrs = state.get("attributes") or {}
        dc = str(attrs.get("device_class") or "").lower()
        unit = str(attrs.get("unit_of_measurement") or "").strip().lower()
        hay = f"{entity_id} {attrs.get('friendly_name', '')}".lower()
        keep = False
        if domain in domains:
            keep = True
        elif domain == "sensor":
            if dc in sensor_classes or unit in units or any(word in hay for word in keywords):
                keep = True
        if keep:
            result.append(entity_id)
    return sorted(set(result))


def fetch_history(
    ha_url: str,
    token: str,
    *,
    hours: float = 48.0,
    entities: list[str] | None = None,
    minimal_response: bool = False,
    insecure: bool = False,
    batch_size: int = 40,
) -> list[Any]:
    base = ha_url.rstrip("/")
    if not entities:
        states = _request_json(f"{base}/api/states", token, insecure=insecure)
        entities = _interesting_states(states)
    if not entities:
        return []
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=hours)
    start_iso = urllib.parse.quote(start.strftime("%Y-%m-%dT%H:%M:%S+00:00"), safe="")
    end_iso = end.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    combined: list[Any] = []
    step = max(1, int(batch_size))
    total_batches = (len(entities) + step - 1) // step
    for idx in range(0, len(entities), step):
        chunk = entities[idx : idx + step]
        batch_num = idx // step + 1
        print(
            f"Fetching history batch {batch_num}/{total_batches} ({len(chunk)} entities)...",
            file=sys.stderr,
        )
        query: dict[str, str] = {
            "filter_entity_id": ",".join(chunk),
            "end_time": end_iso,
        }
        if minimal_response:
            query["minimal_response"] = "1"
        url = f"{base}/api/history/period/{start_iso}?{urllib.parse.urlencode(query)}"
        part = _request_json(url, token, timeout=120, insecure=insecure)
        if isinstance(part, list):
            combined.extend(part)
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch read-only Home Assistant history for PowerSpy replay")
    parser.add_argument("--hours", type=float, default=48.0)
    parser.add_argument("--output", default="data/ha_history.json")
    parser.add_argument("--entities", default="", help="Comma-separated entity IDs (optional; auto-selects if omitted)")
    parser.add_argument("--url", default=os.environ.get("HA_URL", ""))
    parser.add_argument("--token", default=os.environ.get("HA_TOKEN", ""))
    parser.add_argument("--minimal-response", action="store_true")
    parser.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification (useful for tunneled HTTPS)")
    args = parser.parse_args(argv)

    if not args.url or not args.token:
        print(
            "HA_URL and HA_TOKEN environment variables (or --url/--token) are required.",
            file=sys.stderr,
        )
        return 2
    entities = [item.strip() for item in args.entities.split(",") if item.strip()]
    payload = fetch_history(
        args.url,
        args.token,
        hours=args.hours,
        entities=entities or None,
        minimal_response=args.minimal_response,
        insecure=args.insecure,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")
    count = sum(len(group) for group in payload if isinstance(group, list))
    print(f"Saved {count} state records to {out} (gitignored data/ directory).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
