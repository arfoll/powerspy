#!/usr/bin/env python3
"""Offline replay harness for exported Home Assistant history JSON.

Usage:
    python3 tools/replay.py data/ha_history.json --html data/replay_report.html
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from custom_components.powerspy.const import (  # noqa: E402
    CONF_BATTERY_CHARGE_ENTITY,
    CONF_BATTERY_DISCHARGE_ENTITY,
    CONF_GRID_EXPORT_ENTITY,
    CONF_GRID_IMPORT_ENTITY,
    CONF_PHASE_A_CURRENT,
    CONF_PHASE_A_ENTITY,
    CONF_PHASE_A_INVERTER,
    CONF_PHASE_A_VOLTAGE,
    CONF_PHASE_B_CURRENT,
    CONF_PHASE_B_ENTITY,
    CONF_PHASE_B_INVERTER,
    CONF_PHASE_B_VOLTAGE,
    CONF_PHASE_C_CURRENT,
    CONF_PHASE_C_ENTITY,
    CONF_PHASE_C_INVERTER,
    CONF_PHASE_C_VOLTAGE,
    CONF_SOLAR_ENTITY,
    CONF_TOTAL_CURRENT,
    CONF_TOTAL_ENTITY,
    CONF_TOTAL_VOLTAGE,
    CONF_TOPOLOGY,
    TOPOLOGY_3_PHASE,
    TOPOLOGY_NET_LOAD,
    TOPOLOGY_SINGLE_PHASE,
)
from custom_components.powerspy.discovery import (  # noqa: E402
    discover_entities,
    state_power_w,
)
from custom_components.powerspy.engine import (  # noqa: E402
    EdgeDetector,
    EdgeDetectorConfig,
    PowerSpyEngine,
)
from custom_components.powerspy.engine.electrical import (  # noqa: E402
    compute_reactive_pf,
    convert_current,
    convert_power,
    convert_voltage,
)


class HistoryState:
    """Lightweight HA state-compatible object used during replay."""

    def __init__(self, entity_id: str, state: Any, attributes: dict[str, Any] | None = None) -> None:
        self.entity_id = entity_id
        self.state = state
        self.attributes = dict(attributes or {})
        self.domain = entity_id.split(".", 1)[0] if "." in entity_id else ""


def _parse_ts(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        # Heuristic: milliseconds since epoch.
        if number > 1e12:
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _event_ts(entry: dict[str, Any]) -> float | None:
    for key in (
        "ts",
        "timestamp",
        "last_changed",
        "last_updated",
        "last_reported",
        "when",
        "time",
    ):
        if key in entry:
            ts = _parse_ts(entry[key])
            if ts is not None:
                return ts
    return None


def load_history(path: str | Path) -> list[dict[str, Any]]:
    """Load flexible HA history exports into sorted raw event dicts."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw_groups: list[list[dict[str, Any]]] = []
    if isinstance(payload, list):
        if payload and all(isinstance(item, list) for item in payload):
            raw_groups = [list(group) for group in payload]
        elif payload and all(isinstance(item, dict) for item in payload):
            # Flat list: group by entity_id preserving order.
            grouped: dict[str, list[dict[str, Any]]] = {}
            for item in payload:
                eid = item.get("entity_id")
                if eid:
                    grouped.setdefault(str(eid), []).append(item)
            raw_groups = list(grouped.values())
    elif isinstance(payload, dict):
        if isinstance(payload.get("states"), list):
            return load_history_payload(payload["states"])
        if isinstance(payload.get("data"), list):
            return load_history_payload(payload["data"])
        for eid, group in payload.items():
            if isinstance(group, list):
                for item in group:
                    if isinstance(item, dict) and "entity_id" not in item:
                        item = {**item, "entity_id": eid}
                    raw_groups.append(
                        [{**item, "entity_id": item.get("entity_id", eid)}]
                        if isinstance(item, dict)
                        else []
                    )
        # Flatten entity -> states mapping cleanly.
        if raw_groups and all(len(g) == 1 for g in raw_groups) and isinstance(payload, dict):
            flat = [g[0] for g in raw_groups if g]
            return _normalize_raw_events(flat)

    events: list[dict[str, Any]] = []
    for group in raw_groups:
        last_entity_id: str | None = None
        for item in group:
            if not isinstance(item, dict):
                continue
            entity_id = item.get("entity_id") or last_entity_id
            if not entity_id:
                continue
            last_entity_id = str(entity_id)
            ts = _event_ts(item)
            if ts is None:
                continue
            events.append(
                {
                    "entity_id": str(entity_id),
                    "state": item.get("state"),
                    "attributes": item.get("attributes") or {},
                    "ts": float(ts),
                }
            )
    events.sort(key=lambda e: e["ts"])
    return events


def load_history_payload(payload: Any) -> list[dict[str, Any]]:
    """Load an in-memory history payload (list/dict) in the same way as load_history."""
    events: list[dict[str, Any]] = []
    if isinstance(payload, list) and payload and all(isinstance(i, list) for i in payload):
        groups = payload
    elif isinstance(payload, dict):
        groups = []
        for eid, group in payload.items():
            if isinstance(group, list):
                groups.append(
                    [
                        {**item, "entity_id": item.get("entity_id", eid)}
                        if isinstance(item, dict)
                        else {}
                        for item in group
                    ]
                )
    else:
        groups = []
    for group in groups:
        last_eid = None
        for item in group:
            if not isinstance(item, dict):
                continue
            eid = item.get("entity_id") or last_eid
            if not eid:
                continue
            last_eid = str(eid)
            ts = _event_ts(item)
            if ts is None:
                continue
            events.append(
                {
                    "entity_id": str(eid),
                    "state": item.get("state"),
                    "attributes": item.get("attributes") or {},
                    "ts": float(ts),
                }
            )
    events.sort(key=lambda e: e["ts"])
    return events


def _normalize_raw_events(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events = []
    for item in flat:
        eid = item.get("entity_id")
        ts = _event_ts(item)
        if not eid or ts is None:
            continue
        events.append(
            {
                "entity_id": str(eid),
                "state": item.get("state"),
                "attributes": item.get("attributes") or {},
                "ts": float(ts),
            }
        )
    events.sort(key=lambda e: e["ts"])
    return events


def _latest_states(events: list[dict[str, Any]]) -> list[HistoryState]:
    latest: dict[str, HistoryState] = {}
    for event in events:
        latest[event["entity_id"]] = HistoryState(
            event["entity_id"], event["state"], event.get("attributes", {})
        )
    return list(latest.values())


def _power_w_for_event(entity_id: str, state: Any, attrs: dict[str, Any]) -> float | None:
    obj = HistoryState(entity_id, state, attrs)
    value = state_power_w(obj)
    if value is not None:
        return value
    text = "" if state is None else str(state).strip()
    if text.lower() in ("", "unknown", "unavailable", "none"):
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    unit = attrs.get("unit_of_measurement", "W") or "W"
    return convert_power(number, str(unit))


def _auto_config(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Use PowerSpy's discovery heuristics on the latest exported states."""
    latest = _latest_states(events)
    fake_hass = SimpleNamespace(
        states=SimpleNamespace(async_all=lambda: latest),
        data={},
        entity_registry=None,
    )
    discovery = discover_entities(fake_hass)
    main = discovery.get("main") or {}
    topology = discovery.get("topology", TOPOLOGY_SINGLE_PHASE)
    config: dict[str, Any] = {
        CONF_TOPOLOGY: topology,
        "submeters": list(discovery.get("submeters") or []),
        "context": list(discovery.get("contextual_entities") or []),
    }
    for key in (
        CONF_TOTAL_ENTITY,
        CONF_PHASE_A_ENTITY,
        CONF_PHASE_B_ENTITY,
        CONF_PHASE_C_ENTITY,
        CONF_PHASE_A_INVERTER,
        CONF_PHASE_B_INVERTER,
        CONF_PHASE_C_INVERTER,
        CONF_TOTAL_CURRENT,
        CONF_PHASE_A_CURRENT,
        CONF_PHASE_B_CURRENT,
        CONF_PHASE_C_CURRENT,
        CONF_TOTAL_VOLTAGE,
        CONF_PHASE_A_VOLTAGE,
        CONF_PHASE_B_VOLTAGE,
        CONF_PHASE_C_VOLTAGE,
        CONF_GRID_IMPORT_ENTITY,
        CONF_GRID_EXPORT_ENTITY,
        CONF_SOLAR_ENTITY,
        CONF_BATTERY_CHARGE_ENTITY,
        CONF_BATTERY_DISCHARGE_ENTITY,
    ):
        if main.get(key):
            config[key] = main[key]
    if topology == TOPOLOGY_SINGLE_PHASE and not config.get(CONF_TOTAL_ENTITY):
        # Fallback: if only one unambiguous power sensor exists, use it.
        power_ids = [
            eid
            for eid in (latest and [s.entity_id for s in latest] or [])
            if _power_w_for_event(eid, next(s.state for s in latest if s.entity_id == eid), next(s.attributes for s in latest if s.entity_id == eid)) is not None
        ]
        if len(power_ids) == 1:
            config[CONF_TOTAL_ENTITY] = power_ids[0]
    return config


def _normalize_config(raw: dict[str, Any] | None, events: list[dict[str, Any]]) -> dict[str, Any]:
    if not raw:
        return _auto_config(events)
    config = dict(raw)
    # Accept friendly replay config with main mapping as well as config-flow keys.
    main = config.pop("main", None)
    if isinstance(main, dict):
        phase_key_map = {
            "total": CONF_TOTAL_ENTITY,
            "a": CONF_PHASE_A_ENTITY,
            "b": CONF_PHASE_B_ENTITY,
            "c": CONF_PHASE_C_ENTITY,
            "grid_import": CONF_GRID_IMPORT_ENTITY,
            "grid_export": CONF_GRID_EXPORT_ENTITY,
            "solar": CONF_SOLAR_ENTITY,
            "battery_charge": CONF_BATTERY_CHARGE_ENTITY,
            "battery_discharge": CONF_BATTERY_DISCHARGE_ENTITY,
        }
        for key, target in phase_key_map.items():
            value = main.get(key)
            if isinstance(value, dict):
                value = value.get("power") or value.get("active_w") or value.get("entity_id")
            if value:
                config[target] = value
        for phase in ("a", "b", "c", "total"):
            nested = main.get(phase)
            if isinstance(nested, dict):
                for field, target_key in (
                    ("current", f"{phase}_current"),
                    ("voltage", f"{phase}_voltage"),
                ):
                    if nested.get(field):
                        config[
                            {
                                "a": CONF_PHASE_A_CURRENT if field == "current" else CONF_PHASE_A_VOLTAGE,
                                "b": CONF_PHASE_B_CURRENT if field == "current" else CONF_PHASE_B_VOLTAGE,
                                "c": CONF_PHASE_C_CURRENT if field == "current" else CONF_PHASE_C_VOLTAGE,
                                "total": CONF_TOTAL_CURRENT if field == "current" else CONF_TOTAL_VOLTAGE,
                            }[phase]
                        ] = nested[field]
        current_map = main.get("current")
        if isinstance(current_map, dict):
            for phase, target_key in (
                ("total", CONF_TOTAL_CURRENT),
                ("a", CONF_PHASE_A_CURRENT),
                ("b", CONF_PHASE_B_CURRENT),
                ("c", CONF_PHASE_C_CURRENT),
            ):
                if current_map.get(phase):
                    config[target_key] = current_map[phase]
        voltage_map = main.get("voltage")
        if isinstance(voltage_map, dict):
            for phase, target_key in (
                ("total", CONF_TOTAL_VOLTAGE),
                ("a", CONF_PHASE_A_VOLTAGE),
                ("b", CONF_PHASE_B_VOLTAGE),
                ("c", CONF_PHASE_C_VOLTAGE),
            ):
                if voltage_map.get(phase):
                    config[target_key] = voltage_map[phase]
    if "context" in config and isinstance(config["context"], dict):
        flattened: list[str] = []
        for group in config["context"].values():
            if isinstance(group, list):
                flattened.extend(str(x) for x in group)
        config["context"] = flattened
    config.setdefault("submeters", [])
    config.setdefault("context", [])
    config.setdefault(CONF_TOPOLOGY, TOPOLOGY_SINGLE_PHASE)
    if config[CONF_TOPOLOGY] == TOPOLOGY_SINGLE_PHASE and not config.get(CONF_TOTAL_ENTITY):
        # Try phase A as total fallback.
        if config.get(CONF_PHASE_A_ENTITY):
            config[CONF_TOPOLOGY] = TOPOLOGY_3_PHASE
    return config


def replay_events(
    events: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    *,
    min_edge_w: float | None = None,
    sensitivity: str | None = None,
    region: str | None = None,
    tz_name: str | None = None,
) -> dict[str, Any]:
    """Stream events chronologically through PowerSpyEngine and summarize."""
    config = _normalize_config(config, events)
    engine_config: dict[str, Any] = {
        "topology": config.get(CONF_TOPOLOGY, TOPOLOGY_SINGLE_PHASE),
        "min_edge_w": float(min_edge_w if min_edge_w is not None else 25.0),
        "max_events": 100_000,
    }
    if sensitivity:
        engine_config["sensitivity"] = sensitivity
    if region:
        engine_config["region"] = region
    if tz_name:
        engine_config["tz_name"] = tz_name
    engine = PowerSpyEngine(engine_config)

    topology = engine_config["topology"]
    roles: dict[str, list[dict[str, Any]]] = {}

    def add_role(entity_id: Any, role: dict[str, Any]) -> None:
        if entity_id:
            roles.setdefault(str(entity_id), []).append(role)

    if topology == TOPOLOGY_NET_LOAD:
        add_role(
            config.get(CONF_GRID_IMPORT_ENTITY) or config.get(CONF_TOTAL_ENTITY),
            {"kind": "flow", "flow": "grid_import"},
        )
        add_role(config.get(CONF_GRID_EXPORT_ENTITY), {"kind": "flow", "flow": "grid_export"})
        add_role(config.get(CONF_SOLAR_ENTITY), {"kind": "flow", "flow": "solar"})
        add_role(config.get(CONF_BATTERY_CHARGE_ENTITY), {"kind": "flow", "flow": "battery_charge"})
        add_role(config.get(CONF_BATTERY_DISCHARGE_ENTITY), {"kind": "flow", "flow": "battery_discharge"})
        add_role(config.get(CONF_TOTAL_CURRENT), {"kind": "current", "phase": "total"})
        add_role(config.get(CONF_TOTAL_VOLTAGE), {"kind": "voltage", "phase": "total"})
    else:
        has_phases = topology == TOPOLOGY_3_PHASE and any(
            config.get(k)
            for k in (CONF_PHASE_A_ENTITY, CONF_PHASE_B_ENTITY, CONF_PHASE_C_ENTITY)
        )
        single_phase_only = topology == TOPOLOGY_SINGLE_PHASE and bool(config.get(CONF_TOTAL_ENTITY))
        for key, phase in (
            (CONF_TOTAL_ENTITY, "total"),
            (CONF_PHASE_A_ENTITY, "a"),
            (CONF_PHASE_B_ENTITY, "b"),
            (CONF_PHASE_C_ENTITY, "c"),
        ):
            if has_phases and phase == "total":
                continue
            if single_phase_only and phase != "total":
                continue
            add_role(config.get(key), {"kind": "meter", "phase": phase})
        if not single_phase_only:
            for key, phase in (
                (CONF_PHASE_A_INVERTER, "a"),
                (CONF_PHASE_B_INVERTER, "b"),
                (CONF_PHASE_C_INVERTER, "c"),
            ):
                add_role(config.get(key), {"kind": "inverter_phase", "phase": phase})
        for key, phase in (
            (CONF_TOTAL_CURRENT, "total"),
            (CONF_PHASE_A_CURRENT, "a"),
            (CONF_PHASE_B_CURRENT, "b"),
            (CONF_PHASE_C_CURRENT, "c"),
        ):
            if has_phases and phase == "total":
                continue
            if single_phase_only and phase != "total":
                continue
            add_role(config.get(key), {"kind": "current", "phase": phase})
        for key, phase in (
            (CONF_TOTAL_VOLTAGE, "total"),
            (CONF_PHASE_A_VOLTAGE, "a"),
            (CONF_PHASE_B_VOLTAGE, "b"),
            (CONF_PHASE_C_VOLTAGE, "c"),
        ):
            if has_phases and phase == "total":
                continue
            if single_phase_only and phase != "total":
                continue
            add_role(config.get(key), {"kind": "voltage", "phase": phase})
    for entity_id in config.get("submeters") or []:
        add_role(entity_id, {"kind": "submeter"})
    for entity_id in config.get("context") or []:
        add_role(entity_id, {"kind": "contextual"})

    phase_cache: dict[str, float | None] = {}
    flow_cache: dict[str, float | None] = {}
    power_series: list[tuple[float, float, float]] = []
    last_sample_ts: float | None = None
    last_tick_ts: float | None = None

    def sample_series(ts: float) -> None:
        nonlocal last_sample_ts
        if last_sample_ts is not None and ts - last_sample_ts < 5.0:
            return
        total = engine.reconciler.latest_aggregate("total")
        if total == 0.0 and "total" not in engine.reconciler._aggregate:
            return
        residual = engine.reconciler.residual_power("total", now_ts=ts)
        power_series.append((ts, float(total), float(residual)))
        last_sample_ts = ts

    def ingest_phase(ts: float, phase: str) -> None:
        active = phase_cache.get(f"active:{phase}")
        if active is None:
            return
        inverter_w = phase_cache.get(f"inverter:{phase}")
        current = phase_cache.get(f"current:{phase}")
        voltage = phase_cache.get(f"voltage:{phase}")
        if inverter_w is not None:
            q_grid, _ = compute_reactive_pf(active, current, voltage)
            engine.ingest_meter_reading(
                ts,
                phase,
                active_w=active + inverter_w,
                reactive_var=q_grid,
            )
            return
        engine.ingest_meter_reading(
            ts,
            phase,
            active_w=active,
            current_a=current,
            voltage_v=voltage,
        )

    def ingest_flow(ts: float) -> None:
        if not any(v is not None for v in flow_cache.values()):
            return
        engine.ingest_net_load_reading(
            ts,
            grid_import_w=flow_cache.get("grid_import") or 0.0,
            grid_export_w=flow_cache.get("grid_export") or 0.0,
            solar_w=flow_cache.get("solar") or 0.0,
            battery_discharge_w=flow_cache.get("battery_discharge") or 0.0,
            battery_charge_w=flow_cache.get("battery_charge") or 0.0,
            current_a=phase_cache.get("current:total"),
            voltage_v=phase_cache.get("voltage:total"),
        )

    relevant_events = [ev for ev in events if ev["entity_id"] in roles]
    for event in relevant_events:
        entity_id = event["entity_id"]
        entity_roles = roles[entity_id]
        ts = float(event["ts"])
        state = event.get("state")
        attrs = event.get("attributes") or {}
        text = "" if state is None else str(state).strip()

        if last_tick_ts is None or ts - last_tick_ts >= 30.0:
            engine.tick(ts)
            last_tick_ts = ts

        for role in entity_roles:
            kind = role["kind"]
            if kind == "meter":
                phase = role["phase"]
                value = _power_w_for_event(entity_id, state, attrs)
                if value is not None:
                    phase_cache[f"active:{phase}"] = value
                    ingest_phase(ts, phase)
                    sample_series(ts)
            elif kind == "inverter_phase":
                phase = role["phase"]
                value = _power_w_for_event(entity_id, state, attrs)
                if value is not None:
                    phase_cache[f"inverter:{phase}"] = value
                    ingest_phase(ts, phase)
                    sample_series(ts)
            elif kind == "current":
                phase = role["phase"]
                raw = None
                try:
                    raw = float(text)
                except ValueError:
                    raw = None
                if raw is not None:
                    converted = convert_current(raw, str(attrs.get("unit_of_measurement", "A")))
                    if converted is not None:
                        phase_cache[f"current:{phase}"] = converted
                        if topology == TOPOLOGY_NET_LOAD:
                            ingest_flow(ts)
                        else:
                            ingest_phase(ts, phase)
            elif kind == "voltage":
                phase = role["phase"]
                try:
                    raw = float(text)
                except ValueError:
                    raw = None
                if raw is not None:
                    converted = convert_voltage(raw, str(attrs.get("unit_of_measurement", "V")))
                    if converted is not None:
                        phase_cache[f"voltage:{phase}"] = converted
                        if topology == TOPOLOGY_NET_LOAD:
                            ingest_flow(ts)
                        else:
                            ingest_phase(ts, phase)
            elif kind == "flow":
                value = _power_w_for_event(entity_id, state, attrs)
                if value is not None:
                    flow_cache[role["flow"]] = value
                    ingest_flow(ts)
                    sample_series(ts)
            elif kind == "submeter":
                value = _power_w_for_event(entity_id, state, attrs)
                if value is not None:
                    engine.ingest_submeter_reading(ts, entity_id, value)
                    sample_series(ts)
            elif kind == "contextual":
                engine.ingest_context_state(
                    ts,
                    entity_id,
                    state,
                    attrs,
                    domain=entity_id.split(".", 1)[0],
                )

    if events:
        last_ts = max(float(events[-1]["ts"]), engine.last_clock or 0.0)
        engine.tick(last_ts)
        engine.flush(last_ts)
        engine.tick(last_ts)
        sample_series(last_ts)

    snapshot = engine.get_snapshot()
    summary = {
        "events_processed": len(events),
        "configuration": config,
        "engine_stats": snapshot.stats,
        "snapshot": {
            "total_w": snapshot.total_w,
            "submetered_w": snapshot.submetered_w,
            "inferred_w": snapshot.inferred_w,
            "guessed_w": snapshot.guessed_w,
            "unexplained_w": snapshot.unexplained_w,
            "percent_explained": snapshot.percent_explained,
            "occupancy_mode": snapshot.occupancy_mode,
        },
        "energy_kwh": snapshot.stats.get("energy_kwh", {}),
        "energy_explained_pct": _energy_fractions(snapshot.stats.get("energy_kwh", {})),
        "submeter_phase_map": engine.reconciler.phase_map(),
        "sensor_models": engine.sensor_model_list(),
        "clusters": engine.cluster_list(),
        "recent_events": engine.recent_events(100),
        "all_events": [ev.to_dict() for ev in engine.events],
        "power_series": power_series,
    }
    return summary


def _extract_submeter_ground_truth(
    events: list[dict[str, Any]],
    entity_id: str,
    *,
    min_edge_w: float = 25.0,
    entity_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract true step transitions and integrated kWh from a held-out sub-meter."""
    detector = EdgeDetector(EdgeDetectorConfig(min_step_w=min_edge_w, settling_window_s=12.0))
    gt_edges: list[dict[str, Any]] = []
    true_kwh = 0.0
    last_ts: float | None = None
    last_w = 0.0
    samples = 0

    source = entity_events if entity_events is not None else (
        ev for ev in events if ev["entity_id"] == entity_id
    )
    for ev in source:
        ts = float(ev["ts"])
        watts = _power_w_for_event(entity_id, ev.get("state"), ev.get("attributes") or {})
        if watts is None:
            continue
        samples += 1
        if last_ts is not None and 0 < ts - last_ts <= 3600.0:
            true_kwh += max(0.0, last_w) * (ts - last_ts) / 3_600_000.0
        last_ts = ts
        last_w = watts
        for edge in detector.add_sample("total", ts, watts):
            gt_edges.append(edge.to_dict())

    if last_ts is not None:
        for edge in detector.flush(last_ts):
            gt_edges.append(edge.to_dict())

    return {
        "entity_id": entity_id,
        "samples": samples,
        "true_kwh": round(true_kwh, 6),
        "gt_edges": gt_edges,
    }


def benchmark_holdout_submeter(
    events: list[dict[str, Any]],
    config: dict[str, Any] | None,
    holdout_entity: str,
    *,
    min_edge_w: float | None = None,
    sensitivity: str | None = None,
    region: str | None = None,
    tz_name: str | None = None,
    ground_truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Leave-one-out benchmark: hide one real sub-meter and score disaggregation against it."""
    norm_cfg = _normalize_config(config, events)
    step_w = float(min_edge_w if min_edge_w is not None else 25.0)
    gt = ground_truth or _extract_submeter_ground_truth(
        events, holdout_entity, min_edge_w=step_w
    )

    holdout_cfg = {
        **norm_cfg,
        "submeters": [s for s in norm_cfg.get("submeters", []) if s != holdout_entity],
        "context": [c for c in norm_cfg.get("context", []) if c != holdout_entity],
    }
    summary = replay_events(
        events,
        holdout_cfg,
        min_edge_w=min_edge_w,
        sensitivity=sensitivity,
        region=region,
        tz_name=tz_name,
    )

    emitted = [
        ev
        for ev in summary.get("all_events", [])
        if ev.get("event_type") in ("load_on", "load_off")
        and not str(ev.get("attribution") or "").startswith("submeter:")
    ]
    used_event_ids: set[str] = set()
    matched_edges = 0
    cluster_hits: dict[str, int] = {}
    guess_hits: dict[str, int] = {}
    matched_cycle_kwh = 0.0

    for gt_edge in gt["gt_edges"]:
        gt_ts = float(gt_edge["ts"])
        gt_delta = float(gt_edge["delta_w"])
        want_on = gt_delta > 0
        best_ev: dict[str, Any] | None = None
        best_dist = math.inf
        for ev in emitted:
            if ev["id"] in used_event_ids:
                continue
            if (ev.get("event_type") == "load_on") != want_on:
                continue
            dt = abs(float(ev.get("ts", 0.0)) - gt_ts)
            if dt > 30.0:
                continue
            ev_delta = float(ev.get("delta_w", 0.0))
            tol = max(35.0, 0.35 * abs(gt_delta))
            if abs(abs(ev_delta) - abs(gt_delta)) > tol:
                continue
            if dt < best_dist:
                best_dist = dt
                best_ev = ev
        if best_ev is not None:
            used_event_ids.add(best_ev["id"])
            matched_edges += 1
            cid = best_ev.get("cluster_id")
            if cid:
                cluster_hits[cid] = cluster_hits.get(cid, 0) + 1
            top_name = best_ev.get("name") or "Unknown"
            guess_hits[top_name] = guess_hits.get(top_name, 0) + 1
            if best_ev.get("event_type") == "load_off":
                payload = best_ev.get("payload") or {}
                dur_s = float(payload.get("duration_s") or 0.0)
                steady_w = float(payload.get("steady_w") or abs(best_ev.get("delta_w", 0.0)))
                if dur_s > 0:
                    matched_cycle_kwh += steady_w * dur_s / 3_600_000.0

    gt_count = len(gt["gt_edges"])
    edge_recall = round(matched_edges / gt_count, 4) if gt_count > 0 else 0.0
    best_cluster_id = max(cluster_hits, key=cluster_hits.get) if cluster_hits else None
    best_cluster = next(
        (c for c in summary.get("clusters", []) if c.get("cluster_id") == best_cluster_id),
        None,
    )
    true_kwh = gt["true_kwh"]
    est_kwh = round(matched_cycle_kwh, 6)
    kwh_mape_pct = (
        round(abs(est_kwh - true_kwh) / true_kwh * 100.0, 2)
        if true_kwh > 1e-6 and est_kwh > 0
        else None
    )
    top_guess = max(guess_hits, key=guess_hits.get) if guess_hits else None

    return {
        "entity_id": holdout_entity,
        "gt_samples": gt["samples"],
        "gt_edges": gt_count,
        "matched_edges": matched_edges,
        "edge_recall": edge_recall,
        "true_kwh": true_kwh,
        "estimated_cycle_kwh": est_kwh,
        "kwh_error_pct": kwh_mape_pct,
        "best_cluster_id": best_cluster_id,
        "best_cluster_name": best_cluster.get("name") if best_cluster else None,
        "top_guess": top_guess,
        "guess_counts": guess_hits,
    }


def benchmark_submeters(
    events: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    holdout_entities: list[str] | None = None,
    *,
    min_edge_w: float | None = None,
    sensitivity: str | None = None,
    region: str | None = None,
    tz_name: str | None = None,
    max_benchmarks: int = 8,
) -> list[dict[str, Any]]:
    """Run leave-one-out benchmarking across specified (or top active) sub-meters."""
    norm_cfg = _normalize_config(config, events)
    step_w = float(min_edge_w if min_edge_w is not None else 25.0)
    all_subs = set(holdout_entities or norm_cfg.get("submeters") or [])
    by_sub: dict[str, list[dict[str, Any]]] = {eid: [] for eid in all_subs}
    for ev in events:
        eid = ev["entity_id"]
        if eid in by_sub:
            by_sub[eid].append(ev)

    gt_cache: dict[str, dict[str, Any]] = {}
    if holdout_entities:
        targets = list(holdout_entities)
        for eid in targets:
            gt_cache[eid] = _extract_submeter_ground_truth(
                events, eid, min_edge_w=step_w, entity_events=by_sub.get(eid, [])
            )
    else:
        # Pre-screen sub-meters in a single pass so we skip idle/zero-edge plugs.
        scored: list[tuple[float, str]] = []
        for eid in norm_cfg.get("submeters") or []:
            gt = _extract_submeter_ground_truth(
                events, eid, min_edge_w=step_w, entity_events=by_sub.get(eid, [])
            )
            gt_cache[eid] = gt
            if len(gt["gt_edges"]) >= 2 and gt["true_kwh"] >= 0.01:
                scored.append((gt["true_kwh"], eid))
        scored.sort(reverse=True)
        targets = [eid for _, eid in scored[: max(1, int(max_benchmarks))]]

    # Pre-filter events once to entities referenced by norm_cfg (dramatically faster
    # when the raw export includes hundreds of unrelated HA entities).
    active_ids = set(norm_cfg.get("submeters") or []) | set(norm_cfg.get("context") or [])
    for val in norm_cfg.values():
        if isinstance(val, str) and "." in val:
            active_ids.add(val)
    filtered_events = [ev for ev in events if ev["entity_id"] in active_ids]

    results: list[dict[str, Any]] = []
    for idx, entity_id in enumerate(targets, 1):
        print(
            f"  [benchmark {idx}/{len(targets)}] Holding out {entity_id}...",
            file=sys.stderr,
            flush=True,
        )
        results.append(
            benchmark_holdout_submeter(
                filtered_events,
                norm_cfg,
                entity_id,
                min_edge_w=min_edge_w,
                sensitivity=sensitivity,
                region=region,
                tz_name=tz_name,
                ground_truth=gt_cache.get(entity_id),
            )
        )
    return results


def print_benchmark_summary(benchmarks: list[dict[str, Any]]) -> None:
    print("\nLeave-one-out sub-meter benchmark:")
    if not benchmarks:
        print("  (no sub-meters to benchmark)")
        return
    for item in benchmarks:
        err = (
            f"{item['kwh_error_pct']:.1f}%"
            if item.get("kwh_error_pct") is not None
            else "n/a"
        )
        print(
            f"  {item['entity_id']}: edge_recall={item['edge_recall'] * 100:.0f}% "
            f"({item['matched_edges']}/{item['gt_edges']}), "
            f"true={item['true_kwh']:.4f} kWh, est={item['estimated_cycle_kwh']:.4f} kWh "
            f"(err={err}), top_guess={item.get('top_guess') or 'none'}, "
            f"cluster={item.get('best_cluster_id') or 'none'}"
        )


def _energy_fractions(energy: dict[str, Any]) -> dict[str, float]:
    total = float(energy.get("total", 0.0) or 0.0)
    if total <= 0:
        return {"submetered": 0.0, "inferred": 0.0, "guessed": 0.0, "unexplained": 0.0}
    return {
        key: round(float(energy.get(key, 0.0) or 0.0) / total * 100.0, 2)
        for key in ("submetered", "inferred", "guessed", "unexplained")
    }


def print_summary(summary: dict[str, Any]) -> None:
    stats = summary.get("engine_stats", {})
    snap = summary.get("snapshot", {})
    energy = summary.get("energy_kwh", {})
    fractions = summary.get("energy_explained_pct", {})
    print("=" * 72)
    print("PowerSpy offline replay summary")
    print("=" * 72)
    print(f"Events processed:          {summary.get('events_processed', 0)}")
    print(f"Edges detected:            {stats.get('edges_detected', 0)}")
    print(f"  attributed to sub-meter: {stats.get('edges_attributed_submeter', 0)}")
    print(f"  explained by sensor:     {stats.get('edges_attributed_sensor', 0)}")
    print(f"  unexplained:             {stats.get('edges_unexplained', 0)}")
    print(f"Cycles completed:          {stats.get('cycles_completed', 0)}")
    print(
        f"Latest snapshot:           total {snap.get('total_w', 0):.1f} W, "
        f"submetered {snap.get('submetered_w', 0):.1f} W, "
        f"inferred {snap.get('inferred_w', 0):.1f} W, "
        f"guessed {snap.get('guessed_w', 0):.1f} W, "
        f"unexplained {snap.get('unexplained_w', 0):.1f} W "
        f"({snap.get('percent_explained', 0):.1f}% explained)"
    )
    print(
        "Energy (kWh):              "
        + ", ".join(f"{k}={float(v):.4f}" for k, v in energy.items())
    )
    print(
        "Energy explained (%):      "
        + ", ".join(f"{k}={float(v):.1f}%" for k, v in fractions.items())
    )
    print("\nAuto-learned sub-meter phase mappings:")
    phase_map = summary.get("submeter_phase_map", {})
    if not phase_map:
        print("  (none configured / no sub-meter changes)")
    for entity_id, info in phase_map.items():
        print(
            f"  {entity_id}: phase={str(info.get('phase')).upper()} "
            f"confidence={float(info.get('confidence', 0)) * 100:.0f}% "
            f"power={float(info.get('power_w', 0)):.1f} W"
        )
    print("\nAuto-learned non-power sensor power models:")
    models = summary.get("sensor_models", [])
    if not models:
        print("  (none)")
    for model in models:
        states = ", ".join(
            f"{key}={float(value):.0f} W"
            for key, value in (model.get("state_watts_map") or {}).items()
        )
        print(
            f"  {model.get('entity_id')}: phase={str(model.get('phase')).upper()} "
            f"confidence={float(model.get('confidence', 0)) * 100:.0f}% "
            f"samples={model.get('sample_count', 0)} [{states}]"
        )
    print("\nDiscovered load clusters:")
    clusters = summary.get("clusters", [])
    if not clusters:
        print("  (none)")
    for cluster in clusters:
        periodic = (
            f" periodic={float(cluster.get('typical_period_s')):.0f}s"
            if cluster.get("periodic")
            else ""
        )
        print(
            f"  {cluster.get('cluster_id')}: {cluster.get('name')} "
            f"({float(cluster.get('mean_w', 0)):.0f} W, phase {str(cluster.get('phase')).upper()}, "
            f"PF {float(cluster.get('mean_pf', 0)):.2f}, "
            f"seen {cluster.get('count', 0)}x, "
            f"confirmed={cluster.get('confirmed')}, tracked={cluster.get('track_energy')}{periodic})"
        )
    print("=" * 72)


def _iso(ts: float | None) -> str:
    if ts is None:
        return ""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


def _build_svg(power_series: list[tuple[float, float, float]], events: list[dict[str, Any]]) -> str:
    if not power_series:
        return "<p>No power samples available for chart.</p>"
    # Downsample to at most ~1800 points for compact HTML.
    series = power_series
    if len(series) > 1800:
        step = max(1, len(series) // 1800)
        series = series[::step]
    t0 = series[0][0]
    t1 = series[-1][0]
    if t1 <= t0:
        t1 = t0 + 1.0
    values = [v for _, total, residual in series for v in (total, residual)]
    y_min = min(0.0, min(values))
    y_max = max(values + [1.0])
    width, height = 1000, 320
    pad_l, pad_r, pad_t, pad_b = 58, 18, 18, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x(ts: float) -> float:
        return pad_l + (ts - t0) / (t1 - t0) * plot_w

    def y(value: float) -> float:
        return pad_t + (1.0 - (value - y_min) / (y_max - y_min)) * plot_h

    total_points = " ".join(f"{x(ts):.1f},{y(total):.1f}" for ts, total, _ in series)
    residual_points = " ".join(f"{x(ts):.1f},{y(residual):.1f}" for ts, _, residual in series)
    grid_lines = []
    for i in range(5):
        val = y_min + (y_max - y_min) * i / 4
        y_px = y(val)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{y_px:.1f}" x2="{width - pad_r}" y2="{y_px:.1f}" '
            'stroke="#e0e0e0" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y_px + 4:.1f}" text-anchor="end" font-size="10" fill="#666">{val:.0f} W</text>'
        )
    event_marks = []
    for event in events:
        ts = event.get("ts")
        if ts is None or ts < t0 or ts > t1:
            continue
        if event.get("event_type") not in ("load_on", "load_off", "load_discovered"):
            continue
        etype = event.get("event_type")
        px = x(float(ts))
        color = "#2e7d32" if etype == "load_on" else "#d32f2f" if etype == "load_off" else "#ff9800"
        py = pad_t + 4
        title = html.escape(f"{etype}: {event.get('name')} ({round(float(event.get('delta_w', 0)))} W)")
        event_marks.append(
            f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{height - pad_b}" '
            f'stroke="{color}" stroke-width="1" stroke-dasharray="2,3" opacity="0.45">'
            f"<title>{title}</title></line>"
        )
    x_labels = []
    for i in range(5):
        ts_val = t0 + (t1 - t0) * i / 4
        x_px = x(ts_val)
        x_labels.append(
            f'<text x="{x_px:.1f}" y="{height - 10}" text-anchor="middle" font-size="10" fill="#666">'
            f"{_iso(ts_val)[11:16]}</text>"
        )
    return f"""
    <svg viewBox="0 0 {width} {height}" role="img" aria-label="Aggregate and residual power timeline" style="width:100%;height:auto;background:#fff;border-radius:8px;">
      {''.join(grid_lines)}
      <polyline fill="none" stroke="#1976d2" stroke-width="1.8" points="{total_points}"/>
      <polyline fill="none" stroke="#e65100" stroke-width="1.5" points="{residual_points}" opacity="0.85"/>
      {''.join(event_marks)}
      {''.join(x_labels)}
      <rect x="{pad_l + 8}" y="{pad_t + 4}" width="12" height="4" fill="#1976d2"/>
      <text x="{pad_l + 26}" y="{pad_t + 10}" font-size="11" fill="#333">Aggregate W</text>
      <rect x="{pad_l + 128}" y="{pad_t + 4}" width="12" height="4" fill="#e65100"/>
      <text x="{pad_l + 146}" y="{pad_t + 10}" font-size="11" fill="#333">Unexplained residual W</text>
    </svg>
    """


def build_html_report(summary: dict[str, Any]) -> str:
    snap = summary.get("snapshot", {})
    stats = summary.get("engine_stats", {})
    energy = summary.get("energy_kwh", {})
    fractions = summary.get("energy_explained_pct", {})
    events = summary.get("recent_events", [])
    clusters = summary.get("clusters", [])
    models = summary.get("sensor_models", [])
    phase_map = summary.get("submeter_phase_map", {})

    event_rows = []
    for event in reversed(events):
        guesses = event.get("top_guesses") or []
        guesses_html = "<br>".join(
            f"{html.escape(str(g.get('name')))} ({float(g.get('confidence', 0)) * 100:.0f}%)"
            for g in guesses[:3]
        )
        reasons = "; ".join(html.escape(str(r)) for r in (event.get("reasons") or [])[:4])
        event_rows.append(
            "<tr>"
            f"<td>{_iso(event.get('ts'))}</td>"
            f"<td>{html.escape(str(event.get('event_type')))}</td>"
            f"<td>{html.escape(str(event.get('name') or ''))}</td>"
            f"<td>{float(event.get('delta_w', 0)):.0f}</td>"
            f"<td>{html.escape(str(event.get('phase', ''))).upper()}</td>"
            f"<td>{float(event.get('confidence', 0)) * 100:.0f}%</td>"
            f"<td>{guesses_html}</td>"
            f"<td>{reasons}</td>"
            "</tr>"
        )

    cluster_rows = []
    for cluster in clusters:
        cluster_rows.append(
            "<tr>"
            f"<td>{html.escape(str(cluster.get('cluster_id')))}</td>"
            f"<td>{html.escape(str(cluster.get('name')))}</td>"
            f"<td>{float(cluster.get('mean_w', 0)):.0f}</td>"
            f"<td>{html.escape(str(cluster.get('phase', ''))).upper()}</td>"
            f"<td>{float(cluster.get('mean_pf', 0)):.2f}</td>"
            f"<td>{float(cluster.get('mean_duration_s', 0)):.0f}</td>"
            f"<td>{int(cluster.get('count', 0))}</td>"
            f"<td>{'yes' if cluster.get('periodic') else 'no'}</td>"
            f"<td>{'yes' if cluster.get('confirmed') else 'no'}</td>"
            "</tr>"
        )

    model_rows = []
    for model in models:
        states = ", ".join(
            f"{html.escape(str(k))}: {float(v):.0f} W"
            for k, v in (model.get("state_watts_map") or {}).items()
        )
        model_rows.append(
            "<tr>"
            f"<td>{html.escape(str(model.get('entity_id')))}</td>"
            f"<td>{html.escape(str(model.get('phase'))).upper()}</td>"
            f"<td>{html.escape(states)}</td>"
            f"<td>{int(model.get('sample_count', 0))}</td>"
            f"<td>{float(model.get('confidence', 0)) * 100:.0f}%</td>"
            f"<td>{float(model.get('correlation_score', 0)):.2f}</td>"
            "</tr>"
        )

    phase_rows = "".join(
        f"<tr><td>{html.escape(entity_id)}</td><td>{html.escape(str(info.get('phase'))).upper()}</td>"
        f"<td>{float(info.get('confidence', 0)) * 100:.0f}%</td>"
        f"<td>{float(info.get('power_w', 0)):.0f} W</td></tr>"
        for entity_id, info in phase_map.items()
    )

    benchmarks = summary.get("benchmarks") or []
    benchmark_row_list = []
    for b in benchmarks:
        err_val = b.get("kwh_error_pct")
        err_str = f"{float(err_val):.1f}%" if err_val is not None else "n/a"
        benchmark_row_list.append(
            "<tr>"
            f"<td>{html.escape(str(b.get('entity_id')))}</td>"
            f"<td>{float(b.get('edge_recall', 0)) * 100:.0f}% ({int(b.get('matched_edges', 0))}/{int(b.get('gt_edges', 0))})</td>"
            f"<td>{float(b.get('true_kwh', 0)):.4f}</td>"
            f"<td>{float(b.get('estimated_cycle_kwh', 0)):.4f}</td>"
            f"<td>{err_str}</td>"
            f"<td>{html.escape(str(b.get('top_guess') or 'none'))}</td>"
            f"<td>{html.escape(str(b.get('best_cluster_id') or 'none'))}</td>"
            "</tr>"
        )
    benchmark_rows = "".join(benchmark_row_list)
    benchmark_section = (
        f'<section><h2>Leave-one-out sub-meter benchmark</h2>'
        f'<table><tr><th>Held-out Sub-meter</th><th>Edge Recall</th><th>True kWh</th><th>Est. Cycle kWh</th><th>kWh Error</th><th>Top Guess</th><th>Best Cluster</th></tr>{benchmark_rows}</table></section>'
        if benchmark_rows
        else ""
    )

    svg = _build_svg(summary.get("power_series", []), events)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PowerSpy Replay Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #f5f7fa; color: #1c2733; }}
  header {{ background: #102a43; color: #fff; padding: 20px 28px; }}
  header h1 {{ margin: 0 0 4px; font-size: 1.5rem; }}
  header p {{ margin: 0; opacity: 0.8; font-size: 0.9rem; }}
  main {{ max-width: 1320px; margin: 0 auto; padding: 20px 24px 48px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #fff; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  .card .label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; color: #627d98; }}
  .card .value {{ font-size: 1.35rem; font-weight: 700; margin-top: 4px; }}
  section {{ background: #fff; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 18px; }}
  section h2 {{ margin: 0 0 12px; font-size: 1.05rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #e6ebf1; vertical-align: top; }}
  th {{ color: #486581; background: #f0f4f8; position: sticky; top: 0; }}
  .scroll {{ max-height: 520px; overflow: auto; }}
  .chart-note {{ color: #627d98; font-size: 0.78rem; margin-top: 6px; }}
</style>
</head>
<body>
<header>
  <h1>PowerSpy Offline Replay Report</h1>
  <p>Events processed: {summary.get('events_processed', 0)} · topology: {html.escape(str((summary.get('configuration') or {}).get('topology', '')))}</p>
</header>
<main>
  <div class="cards">
    <div class="card"><div class="label">Latest Total</div><div class="value">{float(snap.get('total_w', 0)):.0f} W</div></div>
    <div class="card"><div class="label">Sub-metered</div><div class="value">{float(snap.get('submetered_w', 0)):.0f} W</div></div>
    <div class="card"><div class="label">Inferred</div><div class="value">{float(snap.get('inferred_w', 0)):.0f} W</div></div>
    <div class="card"><div class="label">Guessed</div><div class="value">{float(snap.get('guessed_w', 0)):.0f} W</div></div>
    <div class="card"><div class="label">Unexplained</div><div class="value">{float(snap.get('unexplained_w', 0)):.0f} W</div></div>
    <div class="card"><div class="label">Edges Detected</div><div class="value">{int(stats.get('edges_detected', 0))}</div></div>
    <div class="card"><div class="label">Cycles Completed</div><div class="value">{int(stats.get('cycles_completed', 0))}</div></div>
    <div class="card"><div class="label">Energy Total</div><div class="value">{float(energy.get('total', 0)):.3f} kWh</div></div>
  </div>

  <section>
    <h2>Energy attribution (replay)</h2>
    <table>
      <tr><th>Sub-metered</th><th>Sensor-inferred</th><th>Signature-guessed</th><th>Unexplained</th></tr>
      <tr>
        <td>{float(fractions.get('submetered', 0.0)):.1f}%</td>
        <td>{float(fractions.get('inferred', 0.0)):.1f}%</td>
        <td>{float(fractions.get('guessed', 0.0)):.1f}%</td>
        <td>{float(fractions.get('unexplained', 0.0)):.1f}%</td>
      </tr>
    </table>
  </section>

  <section>
    <h2>Aggregate vs unexplained residual power</h2>
    {svg}
    <div class="chart-note">Blue: aggregate load. Orange: unexplained residual after sub-meter subtraction. Dashed markers: detected load_ON (green), load_OFF (red), newly discovered cluster (amber).</div>
  </section>

  <section>
    <h2>Auto-learned sub-meter phase mappings</h2>
    {f'<table><tr><th>Entity</th><th>Phase</th><th>Confidence</th><th>Latest W</th></tr>{phase_rows}</table>' if phase_rows else '<p>No sub-meter phase mappings learned.</p>'}
  </section>

  <section>
    <h2>Auto-learned non-power sensor power models</h2>
    {f'<div class="scroll"><table><tr><th>Entity</th><th>Phase</th><th>State → W</th><th>Samples</th><th>Confidence</th><th>Correlation</th></tr>{"".join(model_rows)}</table></div>' if model_rows else '<p>No non-power sensor models learned.</p>'}
  </section>

  <section>
    <h2>Discovered load clusters</h2>
    {f'<div class="scroll"><table><tr><th>ID</th><th>Name</th><th>Mean W</th><th>Phase</th><th>PF</th><th>Avg duration (s)</th><th>Count</th><th>Periodic</th><th>Confirmed</th></tr>{"".join(cluster_rows)}</table></div>' if cluster_rows else '<p>No recurring clusters discovered.</p>'}
  </section>

  {benchmark_section}

  <section>
    <h2>Detected events &amp; top guesses</h2>
    {f'<div class="scroll"><table><tr><th>Time</th><th>Type</th><th>Name</th><th>ΔW</th><th>Phase</th><th>Confidence</th><th>Top guesses</th><th>Reasons</th></tr>{"".join(event_rows)}</table></div>' if event_rows else '<p>No events detected.</p>'}
  </section>
</main>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay exported HA history through PowerSpyEngine")
    parser.add_argument("history", help="Path to exported Home Assistant history JSON")
    parser.add_argument("--config", help="Optional JSON mapping entity roles")
    parser.add_argument("--html", help="Write a self-contained HTML timeline report")
    parser.add_argument("--json", dest="json_out", help="Optionally write summary JSON")
    parser.add_argument("--min-edge-w", type=float, default=None)
    parser.add_argument("--sensitivity", choices=["balanced", "high", "low"], default=None)
    parser.add_argument("--region", choices=["eu_230v", "na_120v"], default=None)
    parser.add_argument("--tz", dest="tz_name", default=None, help="IANA timezone name (e.g. Europe/Berlin)")
    parser.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Hold out a sub-meter entity ID as ground truth (repeatable)",
    )
    parser.add_argument(
        "--benchmark-submeters",
        action="store_true",
        help="Run leave-one-out ground-truth benchmark across top active sub-meters",
    )
    parser.add_argument(
        "--max-benchmarks",
        type=int,
        default=8,
        help="Maximum number of active sub-meters to benchmark when using --benchmark-submeters (default 8)",
    )
    args = parser.parse_args(argv)

    events = load_history(args.history)
    config = None
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    summary = replay_events(
        events,
        config,
        min_edge_w=args.min_edge_w,
        sensitivity=args.sensitivity,
        region=args.region,
        tz_name=args.tz_name,
    )
    if args.benchmark_submeters or args.holdout:
        summary["benchmarks"] = benchmark_submeters(
            events,
            config,
            holdout_entities=args.holdout or None,
            min_edge_w=args.min_edge_w,
            sensitivity=args.sensitivity,
            region=args.region,
            tz_name=args.tz_name,
            max_benchmarks=args.max_benchmarks,
        )
    print_summary(summary)
    if summary.get("benchmarks"):
        print_benchmark_summary(summary["benchmarks"])
    if args.html:
        out = Path(args.html)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_html_report(summary), encoding="utf-8")
        print(f"HTML report written to {out}")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            k: v for k, v in summary.items() if k not in ("power_series", "all_events")
        }
        serializable["power_series_points"] = len(summary.get("power_series", []))
        out.write_text(json.dumps(serializable, indent=2, default=str), encoding="utf-8")
        print(f"JSON summary written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
