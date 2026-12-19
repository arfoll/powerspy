"""Electrical normalization and AC power math (pure stdlib)."""

from __future__ import annotations

import math
from typing import Any

from .models import PhaseReading

SAFE_POWER_LIMIT_W = 1_000_000.0
SAFE_CURRENT_LIMIT_A = 2_000.0
SAFE_VOLTAGE_LIMIT_V = 1_500.0

_POWER_FACTORS = {
    "w": 1.0,
    "kw": 1_000.0,
    "mw": 1_000_000.0,
    "gw": 1_000_000_000.0,
    "mw_": 0.001,
    "milliwatt": 0.001,
    "milliwatts": 0.001,
    "va": 1.0,
    "kva": 1_000.0,
    "mva": 1_000_000.0,
    "var": 1.0,
    "kvar": 1_000.0,
    "mvar": 1_000_000.0,
}

_CURRENT_FACTORS = {
    "a": 1.0,
    "amp": 1.0,
    "amps": 1.0,
    "ka": 1_000.0,
    "ma": 0.001,
}

_VOLTAGE_FACTORS = {
    "v": 1.0,
    "volt": 1.0,
    "volts": 1.0,
    "kv": 1_000.0,
    "mv": 0.001,
}

_PHASE_ALIASES = {
    "a": "a",
    "l1": "a",
    "1": "a",
    "phase_a": "a",
    "phasea": "a",
    "b": "b",
    "l2": "b",
    "2": "b",
    "phase_b": "b",
    "phaseb": "b",
    "c": "c",
    "l3": "c",
    "3": "c",
    "phase_c": "c",
    "phasec": "c",
    "total": "total",
    "main": "total",
    "aggregate": "total",
    "house": "total",
    "load": "total",
    "all": "total",
    "ab": "ab",
    "ac": "ac",
    "bc": "bc",
    "abc": "abc",
    "3_phase": "abc",
    "three_phase": "abc",
}


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def normalize_unit(unit: str | None, default: str = "W") -> str:
    return (unit or default).strip().lower().replace(" ", "")


def convert_power(value: Any, unit: str = "W") -> float | None:
    """Convert a power-like value to watts, rejecting non-finite/absurd values."""
    num = _finite_float(value)
    if num is None:
        return None
    key = normalize_unit(unit, "W")
    if key == "mw_" or key in ("milliwatt", "milliwatts"):
        factor = 0.001
    else:
        # Ambiguity: "mW" and "MW" both lowercase to "mw". Distinguish using the
        # original unit casing; standard HA units are W/kW/MW/mW.
        raw = (unit or "W").strip()
        if raw == "mW":
            factor = 0.001
        elif raw == "MW":
            factor = 1_000_000.0
        else:
            factor = _POWER_FACTORS.get(key)
            if factor is None and key == "mw":
                factor = 1_000_000.0
    if factor is None:
        # Unknown units are treated as watts only when they contain W/VA/var;
        # otherwise reject to avoid silently corrupting the engine.
        if any(tag in key for tag in ("w", "va", "var")):
            factor = 1.0
        else:
            return None
    watts = num * factor
    if not math.isfinite(watts) or abs(watts) > SAFE_POWER_LIMIT_W:
        return None
    return watts


def convert_current(value: Any, unit: str = "A") -> float | None:
    num = _finite_float(value)
    if num is None:
        return None
    key = normalize_unit(unit, "A")
    raw = (unit or "A").strip()
    if raw == "mA":
        factor = 0.001
    elif raw == "kA":
        factor = 1000.0
    else:
        factor = _CURRENT_FACTORS.get(key)
    if factor is None:
        return None
    amps = num * factor
    if not math.isfinite(amps) or amps < 0 or amps > SAFE_CURRENT_LIMIT_A:
        return None
    return amps


def convert_voltage(value: Any, unit: str = "V") -> float | None:
    num = _finite_float(value)
    if num is None:
        return None
    key = normalize_unit(unit, "V")
    raw = (unit or "V").strip()
    if raw == "mV":
        factor = 0.001
    elif raw == "kV":
        factor = 1000.0
    else:
        factor = _VOLTAGE_FACTORS.get(key)
    if factor is None:
        return None
    volts = num * factor
    if not math.isfinite(volts) or volts <= 0 or volts > SAFE_VOLTAGE_LIMIT_V:
        return None
    return volts


def normalize_power(value: Any, unit: str = "W") -> float | None:
    """Alias for convert_power for callers that prefer normalize_* naming."""
    return convert_power(value, unit)


def normalize_current(value: Any, unit: str = "A") -> float | None:
    return convert_current(value, unit)


def normalize_voltage(value: Any, unit: str = "V") -> float | None:
    return convert_voltage(value, unit)


def normalize_phase(phase: str | int | None) -> str:
    if phase is None:
        return "total"
    key = str(phase).strip().lower().replace("-", "_")
    if key in _PHASE_ALIASES:
        return _PHASE_ALIASES[key]
    # Canonicalize multi-phase labels like "b,a" or "l1+l2+l3".
    parts = [
        _PHASE_ALIASES.get(tok, tok)
        for tok in key.replace("+", ",").replace("_", ",").split(",")
        if tok
    ]
    if parts and all(p in ("a", "b", "c") for p in parts):
        unique = "".join(sorted(set(parts)))
        if unique in ("a", "b", "c", "ab", "ac", "bc", "abc"):
            return unique
    return key


def phase_components(phase: str | None) -> list[str]:
    """Return individual electrical phase letters for a canonical phase key."""
    canonical = normalize_phase(phase)
    if canonical in ("a", "b", "c"):
        return [canonical]
    if canonical in ("ab", "ac", "bc", "abc"):
        return list(canonical)
    return []


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def derive_net_load_w(
    grid_import_w: float = 0.0,
    grid_export_w: float = 0.0,
    solar_w: float = 0.0,
    battery_discharge_w: float = 0.0,
    battery_charge_w: float = 0.0,
) -> float:
    """Derive household load from grid/solar/battery flows.

    load = grid_import - grid_export + solar + battery_discharge - battery_charge
    """
    return (
        float(grid_import_w or 0.0)
        - float(grid_export_w or 0.0)
        + float(solar_w or 0.0)
        + float(battery_discharge_w or 0.0)
        - float(battery_charge_w or 0.0)
    )


def compute_reactive_pf(
    active_w: float,
    current_a: float | None = None,
    voltage_v: float | None = None,
    reactive_var: float | None = None,
    power_factor: float | None = None,
) -> tuple[float | None, float | None]:
    """Compute reactive power and power factor from whatever measurements exist.

    Priority: V*I apparent power > explicit reactive power > explicit PF.
    Returns ``(None, None)`` when there is not enough information.
    """
    p = float(active_w)

    if (
        current_a is not None
        and voltage_v is not None
        and current_a >= 0
        and voltage_v > 0
    ):
        apparent = abs(voltage_v * current_a)
        if apparent > 1e-9:
            q = math.sqrt(max(0.0, apparent * apparent - p * p))
            pf = clamp(abs(p) / apparent, 0.0, 1.0)
            return q, pf
        return None, None

    if reactive_var is not None and math.isfinite(reactive_var):
        q = abs(float(reactive_var))
        apparent_sq = p * p + q * q
        if apparent_sq > 1e-9:
            return q, clamp(abs(p) / math.sqrt(apparent_sq), 0.0, 1.0)
        return q, 1.0

    if power_factor is not None and math.isfinite(power_factor):
        pf = clamp(abs(float(power_factor)), 0.0, 1.0)
        if pf <= 0.0 or abs(p) < 1e-9:
            return (0.0 if abs(p) < 1e-9 else None), pf
        q = math.sqrt(max(0.0, (p / pf) ** 2 - p * p))
        return q, pf

    return None, None


class ElectricalNormalizer:
    """Normalizes raw meter values and handles the three supported topologies."""

    def __init__(self, topology: str = "single_phase") -> None:
        self.topology = topology

    def normalize_reading(
        self,
        ts: float,
        phase: str = "total",
        active_w: Any = None,
        current_a: Any = None,
        voltage_v: Any = None,
        reactive_var: Any = None,
        power_factor: Any = None,
        *,
        power_unit: str = "W",
        current_unit: str = "A",
        voltage_unit: str = "V",
        reactive_unit: str = "var",
    ) -> PhaseReading | None:
        """Convert and validate one reading. Returns None for invalid input."""
        p = convert_power(active_w, power_unit)
        if p is None:
            return None

        i = convert_current(current_a, current_unit) if current_a is not None else None
        v = convert_voltage(voltage_v, voltage_unit) if voltage_v is not None else None

        q: float | None = None
        if reactive_var is not None:
            q = convert_power(reactive_var, reactive_unit)
            if q is not None:
                q = abs(q)

        pf_input: float | None = None
        if power_factor is not None:
            num = _finite_float(power_factor)
            if num is not None:
                pf_input = clamp(abs(num), 0.0, 1.0)

        computed_q, computed_pf = compute_reactive_pf(p, i, v, q, pf_input)
        if q is None:
            q = computed_q
        if computed_pf is None:
            computed_pf = pf_input

        return PhaseReading(
            ts=float(ts),
            active_w=p,
            current_a=i,
            voltage_v=v,
            reactive_var=q,
            power_factor=computed_pf,
            phase=normalize_phase(phase),
        )

    def normalize_net_load(
        self,
        ts: float,
        *,
        grid_import_w: Any = 0.0,
        grid_export_w: Any = 0.0,
        solar_w: Any = 0.0,
        battery_discharge_w: Any = 0.0,
        battery_charge_w: Any = 0.0,
        current_a: Any = None,
        voltage_v: Any = None,
        phase: str = "total",
        power_unit: str = "W",
        current_unit: str = "A",
        voltage_unit: str = "V",
    ) -> PhaseReading | None:
        """Derive a net-load reading from separate grid/solar/battery flows."""
        values = []
        for raw in (
            grid_import_w,
            grid_export_w,
            solar_w,
            battery_discharge_w,
            battery_charge_w,
        ):
            converted = convert_power(raw, power_unit)
            if converted is None and raw not in (None, 0, 0.0):
                return None
            values.append(converted or 0.0)
        net = derive_net_load_w(*values)
        if abs(net) > SAFE_POWER_LIMIT_W:
            return None
        i = convert_current(current_a, current_unit) if current_a is not None else None
        v = convert_voltage(voltage_v, voltage_unit) if voltage_v is not None else None
        q, pf = compute_reactive_pf(net, i, v)
        return PhaseReading(
            ts=float(ts),
            active_w=net,
            current_a=i,
            voltage_v=v,
            reactive_var=q,
            power_factor=pf,
            phase=normalize_phase(phase),
        )

    def normalize_bundle(
        self,
        ts: float,
        data: dict[str, Any],
        *,
        source: str = "direct",
    ) -> dict[str, PhaseReading]:
        """Normalize a flexible bundle of phase readings.

        ``data`` may contain ``"a"``/``"b"``/``"c"``/``"total"`` entries, each a
        numeric value or a dict with ``active_w``, ``current_a``, ``voltage_v``,
        optional ``reactive_var``, ``power_factor`` and unit overrides. When
        ``source="net_load"``, ``grid_import``/``grid_export``/``solar``/``battery_*``
        keys are accepted.
        """
        readings: dict[str, PhaseReading] = {}
        if source == "net_load":
            grid_import = data.get("grid_import", data.get("import", 0.0))
            grid_export = data.get("grid_export", data.get("export", 0.0))
            solar = data.get("solar", 0.0)
            b_discharge = data.get("battery_discharge", 0.0)
            b_charge = data.get("battery_charge", 0.0)
            unit = data.get("power_unit", data.get("unit", "W"))
            for phase in ("a", "b", "c"):
                phase_key = f"phase_{phase}"
                if not any(k.startswith(phase_key) for k in data):
                    continue
                reading = self.normalize_net_load(
                    ts,
                    grid_import_w=data.get(f"{phase_key}_import", 0.0),
                    grid_export_w=data.get(f"{phase_key}_export", 0.0),
                    solar_w=data.get(f"{phase_key}_solar", 0.0),
                    battery_discharge_w=data.get(f"{phase_key}_battery_discharge", 0.0),
                    battery_charge_w=data.get(f"{phase_key}_battery_charge", 0.0),
                    phase=phase,
                    power_unit=unit,
                )
                if reading:
                    readings[phase] = reading
            if not readings:
                reading = self.normalize_net_load(
                    ts,
                    grid_import_w=grid_import,
                    grid_export_w=grid_export,
                    solar_w=solar,
                    battery_discharge_w=b_discharge,
                    battery_charge_w=b_charge,
                    phase="total",
                    power_unit=unit,
                )
                if reading:
                    readings["total"] = reading
            return readings

        for key, entry in data.items():
            phase = normalize_phase(key)
            if phase not in ("a", "b", "c", "total"):
                continue
            if isinstance(entry, dict):
                reading = self.normalize_reading(
                    ts,
                    phase=phase,
                    active_w=entry.get("active_w", entry.get("power", entry.get("w"))),
                    current_a=entry.get("current_a", entry.get("current")),
                    voltage_v=entry.get("voltage_v", entry.get("voltage")),
                    reactive_var=entry.get("reactive_var", entry.get("reactive")),
                    power_factor=entry.get("power_factor", entry.get("pf")),
                    power_unit=entry.get("power_unit", entry.get("unit", "W")),
                    current_unit=entry.get("current_unit", "A"),
                    voltage_unit=entry.get("voltage_unit", "V"),
                    reactive_unit=entry.get("reactive_unit", "var"),
                )
            else:
                reading = self.normalize_reading(ts, phase=phase, active_w=entry)
            if reading is not None:
                readings[phase] = reading
        return readings


__all__ = [
    "ElectricalNormalizer",
    "SAFE_CURRENT_LIMIT_A",
    "SAFE_POWER_LIMIT_W",
    "SAFE_VOLTAGE_LIMIT_V",
    "clamp",
    "compute_reactive_pf",
    "convert_current",
    "convert_power",
    "convert_voltage",
    "derive_net_load_w",
    "normalize_current",
    "normalize_phase",
    "normalize_power",
    "normalize_unit",
    "normalize_voltage",
    "phase_components",
]
