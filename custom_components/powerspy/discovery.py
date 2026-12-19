"""Smart auto-discovery and sanity filtering for the PowerSpy config flow."""

from __future__ import annotations

import math
import re
from typing import Any

from .const import (
    CONTEXT_CATEGORIES,
    TOPOLOGY_3_PHASE,
    TOPOLOGY_NET_LOAD,
    TOPOLOGY_SINGLE_PHASE,
)
from .engine.electrical import convert_current, convert_power, convert_voltage

UNAVAILABLE = {"unavailable", "unknown", "", "none"}

POWER_EXCLUDE_KEYWORDS = (
    "forecast",
    "rating",
    "rated_output",
    "rated_power",
    "limit",
    "max_power",
    "min_power",
    "power_max",
    "power_min",
    "start_power",
    "forced_charge",
    "capacity",
    "budget",
    "target",
    "expected",
    "scheduled",
    "production_now",
    "reactive_power",
    "apparent_power",
    "_raw",
    "unfiltered",
)

SOLAR_HINTS = ("solar", "photovoltaic", "pv_power", "pv_production", "panels", "mppt", "total_dc_power")
BATTERY_HINTS = ("battery", "batt")
INVERTER_AGGREGATE_HINTS = (
    "backup_phase_",
    "total_backup_power",
    "total_active_power",
    "meter_active_power",
    "meter_phase_",
    "eps_power",
)
DIAGNOSTIC_BINARY_HINTS = (
    "overcurrent",
    "overheating",
    "overpowering",
    "overvoltage",
    "undervoltage",
    "_button_",
    "charging_delay",
    "discharging_delay",
)
EXPORT_HINTS = ("export", "feed_in", "feed-in", "to_grid", "return_to_grid", "grid_return")
IMPORT_HINTS = ("import", "from_grid", "grid_import", "grid_supply")
TOTAL_LOAD_HINTS = (
    "load_power",
    "total_power",
    "house_power",
    "home_power",
    "whole_home",
    "wholehome",
    "power_total",
    "power_load",
    "consumption_power",
    "household_power",
    "total_load",
    "home_load",
    "house_load",
    "main_power",
    "aggregate_power",
    "power_consumption",
)

STRONG_TOTAL_HINTS = (
    "total_power",
    "house_power",
    "home_power",
    "whole_home",
    "wholehome",
    "main_power",
    "aggregate_power",
    "total_load",
    "home_load",
    "house_load",
    "household_power",
)

HVAC_HINTS = (
    "heat_pump",
    "heatpump",
    "compressor",
    "dhw",
    "cu401b",
    "hvac",
    "boiler",
    "heating",
    "radiator",
    "underfloor",
    "thermostat",
    "zone_heat",
    "ch_flow",
    "heat_power",
)

AIR_QUALITY_CLASSES = {
    "pm25",
    "pm1",
    "pm10",
    "volatile_organic_compounds",
    "volatile_organic_compounds_parts",
    "carbon_dioxide",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "ozone",
    "aqi",
}


# --------------------------------------------------------------------- helpers
def _iter_states(hass: Any) -> list[Any]:
    states_obj = getattr(hass, "states", None)
    if states_obj is None:
        return []
    if hasattr(states_obj, "async_all"):
        try:
            return list(states_obj.async_all())
        except Exception:
            pass
    if isinstance(states_obj, dict):
        return list(states_obj.values())
    values = getattr(states_obj, "values", None)
    if callable(values):
        try:
            return list(values())
        except Exception:
            pass
    try:
        return list(states_obj)
    except Exception:
        return []


def _state_attrs(state: Any) -> dict[str, Any]:
    attrs = getattr(state, "attributes", None)
    if isinstance(attrs, dict):
        return attrs
    try:
        return dict(attrs or {})
    except Exception:
        return {}


def _state_str(state: Any) -> str:
    value = getattr(state, "state", state)
    return "" if value is None else str(value).strip()


def _entity_domain(entity_id: str, state: Any = None) -> str:
    domain = getattr(state, "domain", None)
    if domain:
        return str(domain).lower()
    return entity_id.split(".", 1)[0].lower()


def _friendly_name(entity_id: str, state: Any) -> str:
    attrs = _state_attrs(state)
    name = attrs.get("friendly_name")
    return str(name) if name else entity_id


def _haystack(entity_id: str, state: Any) -> str:
    return f"{entity_id} {_friendly_name(entity_id, state)}".lower()


def _registry_entries(hass: Any) -> dict[str, Any]:
    registry = getattr(hass, "entity_registry", None)
    if registry is None:
        try:
            from homeassistant.helpers import entity_registry as er  # type: ignore

            registry = er.async_get(hass)
        except Exception:
            registry = None
    if registry is None:
        return {}
    raw = getattr(registry, "entities", registry)
    values = raw.values() if isinstance(raw, dict) else getattr(raw, "values", lambda: [])()
    result: dict[str, Any] = {}
    for entry in values:
        if isinstance(entry, dict):
            entity_id = entry.get("entity_id")
        else:
            entity_id = getattr(entry, "entity_id", None)
        if entity_id:
            result[str(entity_id)] = entry
    return result


def _entry_field(entry: Any, field: str, default: Any = None) -> Any:
    if entry is None:
        return default
    if isinstance(entry, dict):
        return entry.get(field, default)
    return getattr(entry, field, default)


def _is_registry_disabled(entry: Any) -> bool:
    if entry is None:
        return False
    if _entry_field(entry, "disabled_by") is not None:
        return True
    if _entry_field(entry, "hidden_by") is not None:
        return True
    if _entry_field(entry, "entity_category") is not None:
        return True
    if _entry_field(entry, "disabled", False):
        return True
    return False


def _raw_power_value(state: Any) -> float | None:
    """Return a numeric power value in the entity's native unit."""
    text = _state_str(state)
    if text.lower() in UNAVAILABLE:
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def state_power_w(state: Any) -> float | None:
    """Normalize a power state to watts, rejecting non-measurement values."""
    attrs = _state_attrs(state)
    unit = attrs.get("unit_of_measurement")
    device_class = str(attrs.get("device_class") or "").lower()
    text = _state_str(state)
    if text.lower() in UNAVAILABLE:
        return None
    state_class = attrs.get("state_class")
    if state_class is not None and str(state_class).lower() != "measurement":
        return None
    if unit is not None:
        unit_s = str(unit)
        unit_l = unit_s.strip().lower()
        power_units = {"w", "kw", "mw", "mw_", "va", "kva", "mva"}
        if unit_l not in power_units and unit_s not in ("mW", "MW", "mVA", "MVA"):
            return None
        if device_class in ("reactive_power", "power_factor"):
            return None
    elif device_class != "power":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    unit_s = str(unit) if unit is not None else "W"
    return convert_power(value, unit_s)


def _state_numeric_with_unit(
    state: Any, unit_map: dict[str, float], device_classes: set[str]
) -> float | None:
    text = _state_str(state)
    if text.lower() in UNAVAILABLE:
        return None
    attrs = _state_attrs(state)
    unit = attrs.get("unit_of_measurement")
    dc = str(attrs.get("device_class") or "").lower()
    state_class = attrs.get("state_class")
    if state_class is not None and str(state_class).lower() != "measurement":
        return None
    if unit is None and dc not in device_classes:
        return None
    unit_s = str(unit) if unit is not None else ""
    if unit_s.strip().lower() not in unit_map and unit_s not in unit_map:
        if dc not in device_classes:
            return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    try:
        return value * unit_map.get(unit_s, unit_map.get(unit_s.strip().lower(), 1.0))
    except Exception:
        return None


# ---------------------------------------------------------------- phase/roles
_PHASE_LETTERS = {
    "a": "a",
    "l1": "a",
    "1": "a",
    "b": "b",
    "l2": "b",
    "2": "b",
    "c": "c",
    "l3": "c",
    "3": "c",
}


def _detect_phase(entity_id: str, state: Any) -> str | None:
    attrs = _state_attrs(state)
    for key in ("phase", "phase_id", "leg"):
        explicit = attrs.get(key)
        if explicit is not None:
            mapped = _PHASE_LETTERS.get(str(explicit).strip().lower())
            if mapped:
                return mapped
    texts = [entity_id, str(attrs.get("friendly_name") or "")]
    for text in texts:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for idx, token in enumerate(tokens):
            if token in ("l1", "l2", "l3"):
                return _PHASE_LETTERS[token]
            if token in ("phase", "ph", "leg") and idx + 1 < len(tokens):
                nxt = tokens[idx + 1]
                if nxt in _PHASE_LETTERS:
                    return _PHASE_LETTERS[nxt]
            if token in ("phasea", "phaseb", "phasec"):
                return token[-1]
            if token in ("a", "b", "c"):
                prev_tok = tokens[idx - 1] if idx > 0 else ""
                next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
                neighbors = {
                    "phase",
                    "ph",
                    "leg",
                    "power",
                    "load",
                    "current",
                    "voltage",
                    "amp",
                    "amps",
                    "sensor",
                }
                if prev_tok in neighbors or next_tok in neighbors or len(tokens) <= 2:
                    return token
    return None


def _contains_any(hay: str, words: tuple[str, ...]) -> bool:
    return any(word in hay for word in words)


def _is_usable_state(state: Any, registry_entry: Any) -> bool:
    text = _state_str(state).lower()
    if text in UNAVAILABLE:
        return False
    if _is_registry_disabled(registry_entry):
        return False
    return True


def _is_power_measurement_candidate(
    state: Any, registry_entry: Any
) -> tuple[bool, float | None]:
    entity_id = str(getattr(state, "entity_id", ""))
    if _entity_domain(entity_id, state) != "sensor":
        return False, None
    if not _is_usable_state(state, registry_entry):
        return False, None
    hay = _haystack(entity_id, state)
    attrs = _state_attrs(state)
    if _contains_any(hay, POWER_EXCLUDE_KEYWORDS):
        return False, None
    toks = set(re.findall(r"[a-z0-9]+", hay))
    if "raw" in toks or {"unfiltered", "disabled", "offline"} & toks:
        return False, None
    if attrs.get("is_raw") or attrs.get("raw") is True:
        return False, None
    if "power_factor" in entity_id.lower():
        return False, None
    state_class = attrs.get("state_class")
    if state_class is not None and str(state_class).lower() != "measurement":
        return False, None
    value_w = state_power_w(state)
    if value_w is None:
        return False, None
    return True, value_w


def _preferred_energy_entities(hass: Any) -> set[str]:
    """Best-effort lookup of Energy Dashboard individual-device entities."""
    preferred: set[str] = set()
    try:
        data = getattr(hass, "data", {}) or {}
        manager = data.get("energy_manager") or data.get("energy")
        if manager is None:
            return preferred
        prefs = getattr(manager, "data", None) or getattr(manager, "prefs", None)
        devices = getattr(prefs, "device_consumption", None)
        if devices is None and isinstance(prefs, dict):
            devices = prefs.get("device_consumption")
        for device in devices or []:
            stat = (
                device.get("stat_consumption")
                if isinstance(device, dict)
                else getattr(device, "stat_consumption", None)
            )
            if stat:
                preferred.add(str(stat))
    except Exception:
        return preferred
    return preferred


# ------------------------------------------------------------- contextual roles
def _tokens(entity_id: str, state: Any) -> set[str]:
    hay = _haystack(entity_id, state)
    return set(re.findall(r"[a-z0-9]+", hay))


def _classify_contextual(
    entity_id: str,
    state: Any,
    flagged_power_ids: set[str],
) -> str | None:
    domain = _entity_domain(entity_id, state)
    attrs = _state_attrs(state)
    dc = str(attrs.get("device_class") or "").lower()
    unit = str(attrs.get("unit_of_measurement") or "").strip()
    unit_l = unit.lower()
    hay = _haystack(entity_id, state)
    toks = _tokens(entity_id, state)

    if entity_id in flagged_power_ids:
        if _contains_any(hay, HVAC_HINTS) or "thermal" in hay or "compressor" in hay:
            return "hvac"
        return "other"

    if domain in ("zone", "person"):
        return "occupancy"
    if domain == "binary_sensor" and dc in ("motion", "presence", "occupancy"):
        return "occupancy"
    if domain == "binary_sensor" and (toks & {"motion", "presence", "occupancy"}):
        return "occupancy"

    if domain in ("climate", "water_heater"):
        return "hvac"
    if domain == "light":
        return "lights"
    if domain == "media_player":
        return "media"
    if domain == "device_tracker":
        return "network"

    # Water flow / meter pulses
    if domain in ("sensor", "binary_sensor") and (
        dc in ("water", "volume_flow_rate")
        or unit_l in ("l/min", "l/h", "l/s", "m3/h", "m³/h", "gal/min", "gpm", "ml/min")
        or _contains_any(
            hay,
            ("water_flow", "water flow", "flow_rate", "flow rate", "water_meter", "water pulse"),
        )
    ):
        return "water"

    # Air quality
    if domain == "sensor" and (
        dc in AIR_QUALITY_CLASSES
        or unit in ("µg/m³", "ug/m3", "ppm", "ppb")
        or (toks & {"pm25", "pm10", "voc", "co2", "aqi", "air"})
        and ("air" in hay or "quality" in hay or toks & {"pm25", "pm10", "voc", "co2", "aqi"})
    ):
        return "air_quality"

    # Humidity / temperature
    if domain == "sensor" and (
        dc in ("humidity", "temperature")
        or unit in ("°C", "°F", "°c", "°f")
        or (unit == "%" and ("humidity" in hay or "rh" in toks))
        or (toks & {"humidity", "temperature", "temp"})
    ):
        return "humidity_temp"

    # HVAC / heat pump / thermal indicators
    if _contains_any(hay, HVAC_HINTS) or (
        domain == "sensor" and "thermal" in hay
    ):
        return "hvac"

    # Vibration / contact
    if domain == "binary_sensor" and (
        dc in ("vibration", "door", "opening", "window", "garage_door")
        or toks & {"vibration", "vibrate", "door", "window", "contact", "reed", "hall"}
    ):
        return "vibration_contact"

    # Network / DHCP / online presence
    if domain == "binary_sensor" and (
        dc in ("connectivity",)
        or toks & {"network", "online", "connected", "wifi", "dhcp", "ping"}
    ):
        return "network"

    if domain in (
        "switch",
        "cover",
        "vacuum",
        "fan",
        "input_boolean",
        "siren",
        "humidifier",
        "lock",
    ):
        return "other"
    if domain == "binary_sensor" and _contains_any(hay, DIAGNOSTIC_BINARY_HINTS):
        return None
    if domain == "binary_sensor":
        return "other"
    if domain == "sensor" and "illuminance" in toks.union({dc}):
        return "other"
    return None


# ----------------------------------------------------------------- public API
def discover_entities(hass: Any) -> dict[str, Any]:
    """Discover and classify candidate entities with built-in sanity filters."""
    states = _iter_states(hass)
    registry = _registry_entries(hass)
    preferred = _preferred_energy_entities(hass)

    power_candidates: list[dict[str, Any]] = []
    current_candidates: list[dict[str, Any]] = []
    voltage_candidates: list[dict[str, Any]] = []
    contextual_states: list[tuple[str, Any, Any]] = []

    for state in states:
        entity_id = str(getattr(state, "entity_id", ""))
        if not entity_id or "." not in entity_id:
            continue
        reg = registry.get(entity_id)
        domain = _entity_domain(entity_id, state)
        ok_power, value_w = _is_power_measurement_candidate(state, reg)
        if ok_power and value_w is not None:
            power_candidates.append(
                {
                    "entity_id": entity_id,
                    "state": state,
                    "value_w": value_w,
                    "phase": _detect_phase(entity_id, state),
                    "hay": _haystack(entity_id, state),
                    "preferred": entity_id in preferred,
                }
            )
        if domain == "sensor" and _is_usable_state(state, reg):
            attrs = _state_attrs(state)
            dc = str(attrs.get("device_class") or "").lower()
            unit = str(attrs.get("unit_of_measurement") or "")
            unit_l = unit.lower()
            if unit_l in ("a", "ma", "ka", "amp", "amps") or dc == "current":
                value_a = _state_numeric_with_unit(
                    state, {"A": 1.0, "mA": 0.001, "kA": 1000.0, "a": 1.0, "ma": 0.001}, {"current"}
                )
                hay_cv = _haystack(entity_id, state)
                if (
                    value_a is not None
                    and not _contains_any(hay_cv, BATTERY_HINTS + SOLAR_HINTS)
                    and not _contains_any(hay_cv, ("bms", "max_", "min_", "limit", "charging", "discharging", "dc_"))
                ):
                    current_candidates.append(
                        {
                            "entity_id": entity_id,
                            "value": value_a,
                            "phase": _detect_phase(entity_id, state),
                        }
                    )
            if unit_l in ("v", "mv", "kv", "volt", "volts") or dc == "voltage":
                value_v = _state_numeric_with_unit(
                    state, {"V": 1.0, "mV": 0.001, "kV": 1000.0, "v": 1.0, "mv": 0.001}, {"voltage"}
                )
                hay_cv = _haystack(entity_id, state)
                # Ignore low-voltage DC/BLE battery sensors (< 80 V) and solar/BMS DC voltages.
                if (
                    value_v is not None
                    and value_v >= 80.0
                    and not _contains_any(hay_cv, BATTERY_HINTS + SOLAR_HINTS)
                    and not _contains_any(hay_cv, ("bms", "max_", "min_", "limit", "dc_"))
                ):
                    voltage_candidates.append(
                        {
                            "entity_id": entity_id,
                            "value": value_v,
                            "phase": _detect_phase(entity_id, state),
                        }
                    )
        if _is_usable_state(state, reg):
            contextual_states.append((entity_id, state, reg))

    # --- Main meters
    main: dict[str, str | None] = {
        "total_entity": None,
        "phase_a_entity": None,
        "phase_b_entity": None,
        "phase_c_entity": None,
        "phase_a_inverter_entity": None,
        "phase_b_inverter_entity": None,
        "phase_c_inverter_entity": None,
        "total_current": None,
        "phase_a_current": None,
        "phase_b_current": None,
        "phase_c_current": None,
        "total_voltage": None,
        "phase_a_voltage": None,
        "phase_b_voltage": None,
        "phase_c_voltage": None,
        "grid_import_entity": None,
        "grid_export_entity": None,
        "solar_entity": None,
        "battery_charge_entity": None,
        "battery_discharge_entity": None,
    }

    role_candidates: dict[str, list[dict[str, Any]]] = {
        "total": [],
        "a": [],
        "b": [],
        "c": [],
        "grid_a": [],
        "grid_b": [],
        "grid_c": [],
        "solar": [],
        "export": [],
        "import": [],
        "battery_charge": [],
        "battery_discharge": [],
        "battery_other": [],
        "grid_other": [],
        "inverter_other": [],
    }

    for cand in power_candidates:
        hay = cand["hay"]
        phase = cand["phase"]
        if _contains_any(hay, BATTERY_HINTS):
            if any(word in hay for word in ("discharg", "discharge")):
                role_candidates["battery_discharge"].append(cand)
            elif any(word in hay for word in ("charg", "charge")):
                role_candidates["battery_charge"].append(cand)
            else:
                role_candidates["battery_other"].append(cand)
            continue
        if _contains_any(hay, SOLAR_HINTS):
            role_candidates["solar"].append(cand)
            continue
        if _contains_any(hay, EXPORT_HINTS):
            role_candidates["export"].append(cand)
            continue
        if _contains_any(hay, IMPORT_HINTS):
            role_candidates["import"].append(cand)
            continue
        if _contains_any(hay, INVERTER_AGGREGATE_HINTS):
            if phase in ("a", "b", "c") and "meter_phase_" in hay:
                role_candidates[f"grid_{phase}"].append(cand)
            else:
                role_candidates["inverter_other"].append(cand)
            continue
        if "grid" in hay:
            role_candidates["grid_other"].append(cand)
            continue
        if phase in ("a", "b", "c"):
            role_candidates[phase].append(cand)
            continue
        if _contains_any(hay, TOTAL_LOAD_HINTS):
            role_candidates["total"].append(cand)

    def pick(cands: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not cands:
            return None
        def rank(c: dict[str, Any]) -> tuple[Any, ...]:
            eid = c["entity_id"]
            exact_load = eid.split(".", 1)[-1] in ("load_power", "total_power", "house_power")
            strong = _contains_any(eid, STRONG_TOTAL_HINTS)
            has_load = "load_power" in eid
            return (
                not c.get("preferred", False),
                not exact_load,
                not strong,
                not has_load,
                eid,
            )

        cands = sorted(cands, key=rank)
        return cands[0]

    total_cand = pick(role_candidates["total"])
    # Fallback: a single unambiguous power sensor not assigned to another role.
    if total_cand is None:
        fallback = [
            c
            for c in power_candidates
            if c not in role_candidates["solar"]
            and c not in role_candidates["export"]
            and c not in role_candidates["battery_charge"]
            and c not in role_candidates["battery_discharge"]
            and c["phase"] not in ("a", "b", "c")
        ]
        if fallback:
            total_cand = pick(fallback)

    phase_cands: dict[str, dict[str, Any] | None] = {
        p: pick(role_candidates[p]) for p in ("a", "b", "c")
    }
    grid_phase_cands: dict[str, dict[str, Any] | None] = {
        p: pick(role_candidates[f"grid_{p}"]) for p in ("a", "b", "c")
    }
    solar_cand = pick(role_candidates["solar"])
    export_cand = pick(role_candidates["export"])
    import_cand = pick(role_candidates["import"])
    battery_charge_cand = pick(role_candidates["battery_charge"])
    battery_discharge_cand = pick(role_candidates["battery_discharge"])

    if total_cand:
        main["total_entity"] = total_cand["entity_id"]
    has_all_grid_phases = all(grid_phase_cands[p] is not None for p in ("a", "b", "c"))
    has_all_direct_phases = all(phase_cands[p] is not None for p in ("a", "b", "c"))
    hybrid_3p_derived = (
        has_all_grid_phases
        and has_all_direct_phases
        and bool(
            total_cand
            or solar_cand
            or battery_charge_cand
            or battery_discharge_cand
            or role_candidates["inverter_other"]
        )
    )
    if hybrid_3p_derived:
        # Hybrid 3-phase inverter home: per-phase load = grid_meter_phase + inverter_phase.
        for phase in ("a", "b", "c"):
            main[f"phase_{phase}_entity"] = grid_phase_cands[phase]["entity_id"]
            main[f"phase_{phase}_inverter_entity"] = phase_cands[phase]["entity_id"]
    else:
        for phase in ("a", "b", "c"):
            if phase_cands[phase]:
                main[f"phase_{phase}_entity"] = phase_cands[phase]["entity_id"]
            elif grid_phase_cands[phase]:
                main[f"phase_{phase}_entity"] = grid_phase_cands[phase]["entity_id"]
    if solar_cand:
        main["solar_entity"] = solar_cand["entity_id"]
    if export_cand:
        main["grid_export_entity"] = export_cand["entity_id"]
    if import_cand:
        main["grid_import_entity"] = import_cand["entity_id"]
    if battery_charge_cand:
        main["battery_charge_entity"] = battery_charge_cand["entity_id"]
    if battery_discharge_cand:
        main["battery_discharge_entity"] = battery_discharge_cand["entity_id"]

    # Current / voltage roles
    for cand in sorted(current_candidates, key=lambda c: c["entity_id"]):
        phase = cand["phase"]
        if phase in ("a", "b", "c"):
            key = f"phase_{phase}_current"
            if main[key] is None:
                main[key] = cand["entity_id"]
        elif main["total_current"] is None:
            main["total_current"] = cand["entity_id"]
    for cand in sorted(voltage_candidates, key=lambda c: c["entity_id"]):
        phase = cand["phase"]
        if phase in ("a", "b", "c"):
            key = f"phase_{phase}_voltage"
            if main[key] is None:
                main[key] = cand["entity_id"]
        elif main["total_voltage"] is None:
            main["total_voltage"] = cand["entity_id"]

    # ---- Topology suggestion
    # If we have a clear aggregate load_power AND hybrid inverter/solar/battery flows
    # where per-phase sensors are only inverter outputs (sum << total load), prefer
    # single_phase on total_entity so we don't miss grid-supplied phase load.
    phase_sum_w = sum(
        float(phase_cands[p]["value_w"])
        for p in ("a", "b", "c")
        if phase_cands[p] is not None
    )
    has_all_phases = all(main[f"phase_{p}_entity"] for p in ("a", "b", "c"))
    phases_are_inverter_only = (
        not hybrid_3p_derived
        and has_all_phases
        and total_cand is not None
        and bool(role_candidates["inverter_other"] or solar_cand or battery_charge_cand or battery_discharge_cand)
        and float(total_cand["value_w"]) > 150.0
        and phase_sum_w < float(total_cand["value_w"]) * 0.5
    )
    if has_all_phases and not phases_are_inverter_only:
        topology = TOPOLOGY_3_PHASE
    elif main["total_entity"] is None and (
        solar_cand or export_cand or import_cand or battery_charge_cand or battery_discharge_cand
    ):
        topology = TOPOLOGY_NET_LOAD
    else:
        topology = TOPOLOGY_SINGLE_PHASE

    # ---- Sub-meter candidates + thermal/oversized sanity filtering
    main_ids = {
        c["entity_id"]
        for c in (
            total_cand,
            phase_cands["a"],
            phase_cands["b"],
            phase_cands["c"],
            solar_cand,
            export_cand,
            import_cand,
            battery_charge_cand,
            battery_discharge_cand,
        )
        if c is not None
    }
    house_load_w = 0.0
    if total_cand is not None:
        house_load_w = float(total_cand["value_w"])
    else:
        house_load_w = sum(
            float(phase_cands[p]["value_w"])
            for p in ("a", "b", "c")
            if phase_cands[p] is not None
        )

    excluded_role_ids = {
        c["entity_id"]
        for role in (
            "solar",
            "export",
            "import",
            "battery_charge",
            "battery_discharge",
            "battery_other",
            "grid_other",
            "inverter_other",
            "a",
            "b",
            "c",
            "grid_a",
            "grid_b",
            "grid_c",
        )
        for c in role_candidates[role]
    }

    submeters: list[str] = []
    flagged_contextual_power: list[dict[str, Any]] = []
    flagged_ids: set[str] = set()
    for cand in sorted(
        power_candidates,
        key=lambda c: (not c.get("preferred", False), c["entity_id"]),
    ):
        entity_id = cand["entity_id"]
        if entity_id in main_ids or entity_id in excluded_role_ids:
            continue
        if cand["phase"] in ("a", "b", "c") and phase_cands[cand["phase"]] is cand:
            continue
        value_w = float(cand["value_w"])
        oversized = False
        if house_load_w > 0:
            threshold = max(house_load_w * 1.15, house_load_w + 50.0)
            if value_w > threshold:
                oversized = True
                reason = "exceeds_total_load"
        thermal_hint = _contains_any(cand["hay"], HVAC_HINTS) or "thermal" in cand["hay"]
        if oversized or (
            house_load_w > 0
            and thermal_hint
            and value_w > max(house_load_w * 0.9, 100.0)
        ):
            flagged_contextual_power.append(
                {
                    "entity_id": entity_id,
                    "value_w": round(value_w, 3),
                    "house_load_w": round(house_load_w, 3),
                    "reason": "exceeds_total_load" if oversized else "thermal_contextual",
                    "friendly_name": _friendly_name(entity_id, cand["state"]),
                }
            )
            flagged_ids.add(entity_id)
            continue
        submeters.append(entity_id)

    # ---- Contextual entities grouped by role
    contextual: dict[str, list[str]] = {cat: [] for cat in CONTEXT_CATEGORIES}
    seen_contextual: set[str] = set()
    # Include flagged thermal contextual power sensors first.
    for entity_id, state, _reg in contextual_states:
        if entity_id not in flagged_ids:
            continue
        category = _classify_contextual(entity_id, state, flagged_ids) or "other"
        if entity_id not in seen_contextual:
            contextual.setdefault(category, []).append(entity_id)
            seen_contextual.add(entity_id)
    # Exclude main/submeter/meter power entities from contextual groups unless flagged.
    skip_context_ids = set(main_ids) | set(submeters) | set(excluded_role_ids)
    for entity_id, state, _reg in contextual_states:
        if entity_id in skip_context_ids or entity_id in seen_contextual:
            continue
        category = _classify_contextual(entity_id, state, flagged_ids)
        if category is None:
            continue
        contextual.setdefault(category, []).append(entity_id)
        seen_contextual.add(entity_id)

    for category in contextual:
        contextual[category] = sorted(dict.fromkeys(contextual[category]))
    contextual_entities = sorted(seen_contextual)

    return {
        "topology": topology,
        "main": main,
        "submeters": sorted(dict.fromkeys(submeters), key=lambda e: (e not in preferred, e)),
        "contextual": contextual,
        "contextual_entities": contextual_entities,
        "flagged_contextual_power": flagged_contextual_power,
        "house_load_w": round(house_load_w, 3),
    }


__all__ = [
    "discover_entities",
    "state_power_w",
]
