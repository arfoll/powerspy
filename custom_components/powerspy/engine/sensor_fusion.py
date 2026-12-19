"""Multi-sensor fusion: direct state->power learning and contextual cue bus."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .electrical import clamp
from .models import ContextCue, PowerEdge, SensorPowerModel


def _local_hour(ts: float, tz_name: str | None = None) -> int:
    if tz_name:
        try:
            return datetime.fromtimestamp(float(ts), tz=ZoneInfo(tz_name)).hour
        except (ZoneInfoNotFoundError, ValueError, OSError):
            pass
    return datetime.fromtimestamp(float(ts)).hour

OFF_STATES = {
    "off",
    "idle",
    "standby",
    "disabled",
    "closed",
    "locked",
    "docked",
    "not_home",
    "away",
    "false",
    "0",
    "none",
    "unavailable",
    "unknown",
    "sleeping",
}

UNUSABLE_STATES = {"unavailable", "unknown", ""}

DIRECT_DOMAINS = {
    "binary_sensor",
    "light",
    "switch",
    "media_player",
    "climate",
    "water_heater",
    "cover",
    "vacuum",
    "fan",
    "input_boolean",
    "humidifier",
    "siren",
    "lock",
}

NON_LOAD_BINARY_CLASSES = {
    "motion",
    "presence",
    "occupancy",
    "door",
    "window",
    "opening",
    "garage_door",
    "vibration",
    "connectivity",
    "battery",
    "battery_charging",
    "problem",
    "safety",
    "smoke",
    "gas",
    "moisture",
    "tamper",
    "update",
    "sound",
    "light",
    "carbon_monoxide",
    "lock",
}

NON_LOAD_BINARY_HINTS = (
    "motion",
    "presence",
    "occupancy",
    "door",
    "window",
    "vibration",
    "vibrate",
    "contact",
    "reed",
    "hall",
    "connectivity",
    "online",
    "wifi",
    "dhcp",
    "ping",
    "battery",
    "smoke",
    "leak",
    "moisture",
)

NUMERIC_DIRECT_HINTS = (
    "compressor",
    "thermal",
    "modulation",
    "heat_pump",
    "heatpump",
    "cu401b",
    "dhw",
    "heating_power",
    "heat_power",
    "heating_output",
    "thermal_kw",
    "output_power",
)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((len(ordered) - 1) * pct))
    return ordered[max(0, min(len(ordered) - 1, idx))]


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    xs = xs[:n]
    ys = ys[:n]
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def _try_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass
class StateLearnerConfig:
    match_before_s: float = 15.0
    match_after_s: float = 30.0
    min_transition_w: float = 20.0
    max_samples: int = 60
    min_samples: int = 3
    confidence_threshold: float = 0.5
    numeric_threshold: float = 0.05
    pending_ttl_s: float = 120.0
    claimable_edge_ttl_s: float = 180.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StateLearnerConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class CueBusConfig:
    water_ttl_s: float = 300.0
    humidity_ttl_s: float = 300.0
    humidity_window_s: float = 300.0
    humidity_rise_pct: float = 3.0
    air_ttl_s: float = 300.0
    air_window_s: float = 180.0
    temp_ttl_s: float = 300.0
    temp_window_s: float = 300.0
    temp_rise_c: float = 1.0
    outdoor_ttl_s: float = 900.0
    outdoor_cold_c: float = 10.0
    outdoor_hot_c: float = 24.0
    vibration_ttl_s: float = 120.0
    contact_ttl_s: float = 180.0
    network_ttl_s: float = 180.0
    acoustic_ttl_s: float = 120.0
    illuminance_ttl_s: float = 120.0
    motion_timeout_s: float = 900.0
    guest_timeout_s: float = 2700.0
    max_history: int = 120
    tz_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CueBusConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class _Transition:
    id: str
    entity_id: str
    ts: float
    prev_state_key: str
    new_state_key: str
    prev_active: bool
    new_active: bool
    domain: str
    area: str
    friendly_name: str
    brightness: float | None = None
    prev_brightness: float | None = None
    numeric_prev: float | None = None
    numeric_new: float | None = None
    is_modulation: bool = False
    direction_override: str | None = None

    @property
    def direction(self) -> str:
        if self.direction_override in ("on", "off"):
            return self.direction_override
        return "on" if self.new_active else "off"

    @property
    def state_key(self) -> str:
        return self.new_state_key if self.new_active else self.prev_state_key

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Transition:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class StatePowerLearner:
    """Learns (entity_id, state) -> (phase, watts) from unexplained edges."""

    def __init__(self, config: StateLearnerConfig | None = None) -> None:
        self.config = config or StateLearnerConfig()
        self._models: dict[str, SensorPowerModel] = {}
        self._pending: deque[_Transition] = deque(maxlen=200)
        self._claimable_edges: deque[dict[str, Any]] = deque(maxlen=400)
        self._last_states: dict[str, dict[str, Any]] = {}
        self._notifications: list[dict[str, Any]] = []
        self._transition_counts: dict[str, int] = {}
        self._residual_baselines: dict[str, dict[str, float]] = {}
        self._residual_samples: dict[str, dict[str, list[tuple[float, float]]]] = {}
        self._last_residual_obs_ts: float = -1e9
        self._counter = 0
        self._clock = 0.0

    # ------------------------------------------------------------------ helpers
    def _advance_clock(self, ts: float) -> None:
        if ts > self._clock:
            self._clock = ts

    def _prune(self, now_ts: float) -> None:
        self._advance_clock(now_ts)
        cutoff = self._clock - self.config.pending_ttl_s
        while self._pending and self._pending[0].ts < cutoff:
            self._pending.popleft()
        edge_cutoff = self._clock - self.config.claimable_edge_ttl_s
        keep: deque[dict[str, Any]] = deque(maxlen=self._claimable_edges.maxlen)
        for item in self._claimable_edges:
            if item["edge"]["ts"] >= edge_cutoff:
                keep.append(item)
        self._claimable_edges = keep

    def _friendly(self, entity_id: str, attrs: dict[str, Any]) -> str:
        name = attrs.get("friendly_name") if attrs else None
        if not name:
            model = self._models.get(entity_id)
            if model and model.name:
                return model.name
            return entity_id
        return str(name)

    @staticmethod
    def _infer_domain(entity_id: str, domain: str | None) -> str:
        return (domain or entity_id.split(".")[0]).lower()

    def _is_numeric_indicator(
        self, entity_id: str, domain: str, attrs: dict[str, Any], numeric_value: Any
    ) -> bool:
        if numeric_value is not None:
            return True
        if domain not in ("sensor", "number", "input_number"):
            return False
        dc = str(attrs.get("device_class") or "").lower() if attrs else ""
        unit_l = str(attrs.get("unit_of_measurement", "")).lower() if attrs else ""
        # Never treat ambient/pipe temperature, pressure, humidity, or energy counters
        # as direct electrical load indicators even when they carry HVAC prefixes.
        if dc in ("temperature", "pressure", "humidity", "energy", "voltage", "current", "frequency"):
            return False
        if unit_l in ("°c", "°f", "c", "f", "bar", "mbar", "kpa", "pa", "psi", "kwh", "wh", "v", "a", "hz"):
            return False
        id_l = entity_id.lower()
        name_l = str(attrs.get("friendly_name", "")).lower() if attrs else ""
        haystack = f"{id_l} {name_l}"
        if any(bad in haystack for bad in ("temperature", "pressure", "humidity", "energy")):
            return False
        return any(hint in haystack for hint in NUMERIC_DIRECT_HINTS) or unit_l in (
            "kw",
            "w",
        )

    def _classify_state(
        self,
        entity_id: str,
        state: Any,
        attrs: dict[str, Any],
        domain: str,
        numeric_value: Any = None,
    ) -> dict[str, Any]:
        state_str = "" if state is None else str(state).strip()
        lower = state_str.lower()
        usable = bool(state_str) and lower not in UNUSABLE_STATES
        friendly = self._friendly(entity_id, attrs)
        brightness: float | None = None
        if domain == "light" and "brightness" in attrs:
            b = _try_float(attrs.get("brightness"))
            if b is not None:
                brightness = clamp(b, 0.0, 255.0)

        numeric: float | None = None
        is_numeric_domain = domain in ("sensor", "number", "input_number")
        if numeric_value is not None:
            numeric = _try_float(numeric_value)
        elif is_numeric_domain:
            numeric = _try_float(state_str)

        if domain == "climate":
            action = attrs.get("hvac_action") if attrs else None
            raw_key = str(action if action not in (None, "") else state_str).strip().lower()
            usable = usable and bool(raw_key) and raw_key not in UNUSABLE_STATES
            state_key = raw_key
            active = usable and state_key not in OFF_STATES
            return {
                "usable": usable,
                "active": active,
                "state_key": state_key,
                "numeric": numeric,
                "brightness": brightness,
                "friendly_name": friendly,
                "kind": "climate",
            }

        if is_numeric_domain or numeric_value is not None:
            if numeric is None:
                return {
                    "usable": False,
                    "active": False,
                    "state_key": "off",
                    "numeric": None,
                    "brightness": brightness,
                    "friendly_name": friendly,
                    "kind": "numeric",
                }
            allowed = self._is_numeric_indicator(entity_id, domain, attrs, numeric_value)
            if not allowed:
                return {
                    "usable": False,
                    "active": False,
                    "state_key": "off",
                    "numeric": numeric,
                    "brightness": brightness,
                    "friendly_name": friendly,
                    "kind": "numeric",
                }
            active = numeric > self.config.numeric_threshold
            if not usable:
                active = False
            return {
                "usable": usable,
                "active": active,
                "state_key": "on" if active else "off",
                "numeric": numeric,
                "brightness": brightness,
                "friendly_name": friendly,
                "kind": "numeric",
            }

        if domain not in DIRECT_DOMAINS:
            return {
                "usable": False,
                "active": False,
                "state_key": lower or "off",
                "numeric": numeric,
                "brightness": brightness,
                "friendly_name": friendly,
                "kind": domain,
            }

        # Non-load binary sensors (motion, doors, presence, connectivity, etc.)
        # belong to the contextual cue bus, not direct wattage learning.
        if domain == "binary_sensor":
            dc = str(attrs.get("device_class") or "").strip().lower()
            haystack = f"{entity_id} {friendly}".lower()
            if dc in NON_LOAD_BINARY_CLASSES or (
                not dc and any(hint in haystack for hint in NON_LOAD_BINARY_HINTS)
            ):
                return {
                    "usable": False,
                    "active": False,
                    "state_key": lower or "off",
                    "numeric": numeric,
                    "brightness": brightness,
                    "friendly_name": friendly,
                    "kind": "non_load_binary",
                }

        state_key = lower
        active = usable and state_key not in OFF_STATES
        return {
            "usable": usable,
            "active": active,
            "state_key": state_key,
            "numeric": numeric,
            "brightness": brightness,
            "friendly_name": friendly,
            "kind": "light" if domain == "light" else "binary",
        }

    # --------------------------------------------------------------- state input
    def ingest_state(
        self,
        ts: float,
        entity_id: str,
        state: Any,
        attributes: dict[str, Any] | None = None,
        *,
        domain: str | None = None,
        area: str = "",
        numeric_value: Any = None,
    ) -> dict[str, Any] | None:
        """Process a state update; returns a transition notification if changed."""
        ts = float(ts)
        attrs = dict(attributes or {})
        domain = self._infer_domain(entity_id, domain)
        self._advance_clock(ts)
        self._prune(ts)

        info = self._classify_state(entity_id, state, attrs, domain, numeric_value)
        prev = self._last_states.get(entity_id)
        self._last_states[entity_id] = {
            "ts": ts,
            "state": None if state is None else str(state),
            "state_key": info["state_key"],
            "active": info["active"],
            "usable": info["usable"],
            "brightness": info["brightness"],
            "attributes": attrs,
            "domain": domain,
            "area": area,
            "numeric": info["numeric"],
            "friendly_name": info["friendly_name"],
            "kind": info["kind"],
        }
        if prev is None:
            return None

        prev_active = bool(prev.get("active"))
        new_active = bool(info["active"])
        same_state = prev.get("state_key") == info["state_key"] and prev_active == new_active

        # Detect mid-run modulation for lights (dimming) and numeric indicators
        # (e.g., modulating heat pump compressor kW) while staying active.
        light_dim_delta: float | None = None
        if (
            same_state
            and prev_active
            and domain == "light"
            and prev.get("brightness") is not None
            and info.get("brightness") is not None
        ):
            delta_b = float(info["brightness"]) - float(prev["brightness"])
            if abs(delta_b) >= 25.0:
                light_dim_delta = delta_b

        numeric_mod_delta: float | None = None
        if (
            same_state
            and prev_active
            and info["kind"] == "numeric"
            and prev.get("numeric") is not None
            and info.get("numeric") is not None
        ):
            prev_num = float(prev["numeric"])
            new_num = float(info["numeric"])
            delta_n = new_num - prev_num
            min_mod = max(self.config.numeric_threshold * 5.0, 0.25 * max(abs(prev_num), 1.0))
            if abs(delta_n) >= min_mod:
                numeric_mod_delta = delta_n

        if same_state and light_dim_delta is None and numeric_mod_delta is None:
            return None

        transition: _Transition | None = None
        if prev.get("usable", False) and info["usable"]:
            if prev_active != new_active:
                self._counter += 1
                effective_brightness = info["brightness"]
                if effective_brightness is None and prev_active and not new_active:
                    effective_brightness = prev.get("brightness")
                transition = _Transition(
                    id=f"st{self._counter:06d}",
                    entity_id=entity_id,
                    ts=ts,
                    prev_state_key=str(prev.get("state_key", "off")),
                    new_state_key=str(info["state_key"]),
                    prev_active=prev_active,
                    new_active=new_active,
                    domain=domain,
                    area=area,
                    friendly_name=info["friendly_name"],
                    brightness=effective_brightness,
                    prev_brightness=prev.get("brightness"),
                    numeric_prev=prev.get("numeric"),
                    numeric_new=info["numeric"],
                )
            elif prev_active and new_active and light_dim_delta is not None:
                self._counter += 1
                transition = _Transition(
                    id=f"st{self._counter:06d}",
                    entity_id=entity_id,
                    ts=ts,
                    prev_state_key=str(prev.get("state_key", "on")),
                    new_state_key=str(info["state_key"]),
                    prev_active=True,
                    new_active=True,
                    domain=domain,
                    area=area,
                    friendly_name=info["friendly_name"],
                    brightness=info["brightness"],
                    prev_brightness=prev.get("brightness"),
                    numeric_prev=prev.get("numeric"),
                    numeric_new=info["numeric"],
                    is_modulation=True,
                    direction_override="on" if light_dim_delta > 0 else "off",
                )
            elif prev_active and new_active and numeric_mod_delta is not None:
                self._counter += 1
                transition = _Transition(
                    id=f"st{self._counter:06d}",
                    entity_id=entity_id,
                    ts=ts,
                    prev_state_key=str(prev.get("state_key", "on")),
                    new_state_key=str(info["state_key"]),
                    prev_active=True,
                    new_active=True,
                    domain=domain,
                    area=area,
                    friendly_name=info["friendly_name"],
                    brightness=info["brightness"],
                    prev_brightness=prev.get("brightness"),
                    numeric_prev=prev.get("numeric"),
                    numeric_new=info["numeric"],
                    is_modulation=True,
                    direction_override="on" if numeric_mod_delta > 0 else "off",
                )
            elif (
                prev_active
                and new_active
                and domain == "climate"
                and prev.get("state_key") != info["state_key"]
            ):
                self._counter += 1
                transition = _Transition(
                    id=f"st{self._counter:06d}",
                    entity_id=entity_id,
                    ts=ts,
                    prev_state_key=str(prev.get("state_key", "off")),
                    new_state_key=str(info["state_key"]),
                    prev_active=True,
                    new_active=True,
                    domain=domain,
                    area=area,
                    friendly_name=info["friendly_name"],
                    brightness=info["brightness"],
                    prev_brightness=prev.get("brightness"),
                    numeric_prev=prev.get("numeric"),
                    numeric_new=info["numeric"],
                    is_modulation=True,
                )

        if transition is not None and not transition.is_modulation:
            self._transition_counts[entity_id] = (
                self._transition_counts.get(entity_id, 0) + 1
            )
            existing_model = self._models.get(entity_id)
            if existing_model is not None:
                existing_model.total_transitions = max(
                    existing_model.total_transitions + 1,
                    self._transition_counts[entity_id],
                )

        claim: dict[str, Any] | None = None
        edge_id: str | None = None
        if transition is not None:
            # A meter edge may have been ingested just before this state event.
            edge = self._find_matching_edge(transition)
            if edge is not None:
                edge_id = edge.id
                self._mark_edge_consumed(edge.id)
                claim = self._apply_learning(edge, transition)
            else:
                self._pending.append(transition)

        notification = self._build_notification(
            ts,
            entity_id,
            info,
            prev,
            transition,
            claim=claim,
            edge_id=edge_id,
            domain=domain,
            area=area,
        )
        self._notifications.append(notification)
        return notification

    def _build_notification(
        self,
        ts: float,
        entity_id: str,
        info: dict[str, Any],
        prev: dict[str, Any],
        transition: _Transition | None,
        *,
        claim: dict[str, Any] | None = None,
        edge_id: str | None = None,
        domain: str = "",
        area: str = "",
    ) -> dict[str, Any]:
        model = self._models.get(entity_id)
        active = bool(info["active"])
        key = info["state_key"] if active else (str(prev.get("state_key", "off")) if transition else info["state_key"])
        confident = False
        estimated_w: float | None = None
        phase: str | None = None
        confidence = 0.0
        reasons: list[str] = []
        explanation = ""
        friendly = info["friendly_name"]

        if claim is not None:
            confident = True
            estimated_w = claim["estimated_w"]
            phase = claim["phase"]
            confidence = claim["confidence"]
            reasons = claim["reasons"]
            explanation = claim["explanation"]
        elif model is not None and not model.dismissed:
            phase = model.phase
            confidence = self._state_confidence(model, key)
            if active and self.is_confident(model, key):
                confident = True
                estimated_w = self._estimate_watts(
                    model,
                    key,
                    info.get("brightness"),
                    numeric_value=info.get("numeric"),
                )
                label = "ON" if key == "on" else key.replace("_", " ").upper()
                phase_label = (phase or "?").upper()
                explanation = (
                    f"{friendly} {label} → ~{round(estimated_w)} W on Phase "
                    f"{phase_label} ({confidence * 100:.0f}%)"
                )
                reasons = self._model_reasons(model, key)
            elif not active and transition is not None:
                # An OFF transition is meaningful whenever the corresponding ON
                # footprint was learned, even if the state confidence is middling.
                watts = model.state_watts_map.get(key)
                if watts is not None and model.sample_count >= self.config.min_samples:
                    confident = True
                    estimated_w = 0.0
                    confidence = self._state_confidence(model, key)
                    explanation = (
                        f"{friendly} OFF → saved ~{round(watts)} W on Phase "
                        f"{(phase or '?').upper()}"
                    )
                    reasons = self._model_reasons(model, key)
        elif not info.get("usable"):
            explanation = f"{friendly} transitioned to {info.get('state_key') or 'unavailable'}"

        return {
            "type": "sensor_state",
            "ts": ts,
            "entity_id": entity_id,
            "domain": domain or entity_id.split(".")[0],
            "area": area,
            "state_key": key,
            "active": active,
            "usable": bool(info["usable"]),
            "confident": confident,
            "estimated_w": estimated_w,
            "phase": phase,
            "confidence": confidence,
            "reasons": reasons,
            "explanation": explanation,
            "friendly_name": friendly,
            "brightness": info.get("brightness"),
            "edge_id": edge_id or (claim.get("edge_id") if claim else None),
            "edge_ts": claim.get("ts") if claim else None,
            "model": model.to_dict() if model is not None else None,
            "transition_id": transition.id if transition else None,
            "from_state": prev.get("state"),
            "to_state": info.get("state_key"),
        }

    # --------------------------------------------------------------- edge learning
    def _store_claimable_edge(self, edge: PowerEdge) -> None:
        for item in self._claimable_edges:
            if item["edge"]["id"] == edge.id:
                return
        self._claimable_edges.append({"edge": edge.to_dict(), "consumed": False})

    def _mark_edge_consumed(self, edge_id: str) -> None:
        for item in self._claimable_edges:
            if item["edge"]["id"] == edge_id:
                item["consumed"] = True

    def _is_edge_consumed(self, edge_id: str) -> bool:
        return any(
            item["edge"]["id"] == edge_id and item["consumed"]
            for item in self._claimable_edges
        )

    def _find_matching_edge(self, transition: _Transition) -> PowerEdge | None:
        any_direction = (
            transition.is_modulation
            and transition.domain == "climate"
            and transition.direction_override is None
        )
        want_positive = transition.direction == "on"
        best: tuple[float, PowerEdge] | None = None
        model = self._models.get(transition.entity_id)
        for item in self._claimable_edges:
            if item["consumed"]:
                continue
            edge = PowerEdge.from_dict(item["edge"])
            if edge is None:
                continue
            if not any_direction and (edge.delta_w > 0) != want_positive:
                continue
            dt = edge.ts - transition.ts
            if dt < -self.config.match_before_s or dt > self.config.match_after_s:
                continue
            if abs(edge.delta_w) < self.config.min_transition_w:
                continue
            score = abs(dt)
            if model and model.phase and edge.phase == model.phase:
                score *= 0.5
            if best is None or score < best[0]:
                best = (score, edge)
        return best[1] if best else None

    def _find_matching_transition(self, edge: PowerEdge) -> _Transition | None:
        want_positive = edge.delta_w > 0
        best: tuple[float, _Transition] | None = None
        for transition in list(self._pending):
            any_direction = (
                transition.is_modulation
                and transition.domain == "climate"
                and transition.direction_override is None
            )
            if not any_direction and (transition.direction == "on") != want_positive:
                continue
            dt = edge.ts - transition.ts
            if dt < -self.config.match_before_s or dt > self.config.match_after_s:
                continue
            score = abs(dt)
            model = self._models.get(transition.entity_id)
            if model and model.phase and edge.phase == model.phase:
                score *= 0.5
            if best is None or score < best[0]:
                best = (score, transition)
        if best is None:
            return None
        transition = best[1]
        try:
            self._pending.remove(transition)
        except ValueError:
            pass
        return transition

    def _apply_learning(self, edge: PowerEdge, transition: _Transition) -> dict[str, Any] | None:
        entity_id = transition.entity_id
        key = transition.state_key
        watts = abs(edge.delta_w)
        if watts < self.config.min_transition_w:
            return None

        model = self._models.get(entity_id)
        if model is None:
            model = SensorPowerModel(
                entity_id=entity_id,
                domain=transition.domain,
                sensor_kind=(
                    "light"
                    if transition.domain == "light"
                    else "climate"
                    if transition.domain == "climate"
                    else "numeric"
                    if transition.domain in ("sensor", "number", "input_number")
                    else "binary"
                ),
                phase=edge.phase,
                name=transition.friendly_name,
            )
            self._models[entity_id] = model
        if not model.name or model.name == entity_id:
            model.name = transition.friendly_name

        was_confident = self.is_confident(model, key)
        prior_median = model.state_watts_map.get(key)

        if not transition.is_modulation:
            model.matched_transitions += 1
            model.total_transitions = max(
                model.total_transitions,
                self._transition_counts.get(entity_id, model.matched_transitions),
                model.matched_transitions,
            )

        # Phase vote for this state key.
        phase_counts = model.state_phases.setdefault(key, {})
        phase_counts[edge.phase] = phase_counts.get(edge.phase, 0.0) + 1.0

        # Handle mid-run modulation transitions separately from full ON/OFF steps.
        if transition.is_modulation:
            if (
                transition.domain == "light"
                and transition.brightness is not None
                and transition.prev_brightness is not None
            ):
                dx = abs(float(transition.brightness) - float(transition.prev_brightness)) / 255.0
                if dx > 0.02:
                    model.observation_values.append(dx)
                    model.observation_watts.append(watts)
                    model.observation_values = model.observation_values[-self.config.max_samples :]
                    model.observation_watts = model.observation_watts[-self.config.max_samples :]
                    denom = sum(v * v for v in model.observation_values)
                    if denom > 1e-9:
                        model.brightness_slope_w = round(
                            sum(
                                v * w
                                for v, w in zip(model.observation_values, model.observation_watts)
                            )
                            / denom,
                            3,
                        )
            elif (
                model.sensor_kind == "numeric"
                and transition.numeric_new is not None
                and transition.numeric_prev is not None
            ):
                dx = abs(float(transition.numeric_new) - float(transition.numeric_prev))
                if dx > self.config.numeric_threshold:
                    model.observation_values.append(dx)
                    model.observation_watts.append(watts)
                    model.observation_values = model.observation_values[-self.config.max_samples :]
                    model.observation_watts = model.observation_watts[-self.config.max_samples :]
                    self._fit_numeric_slope(model)
            elif transition.domain == "climate":
                prev_w = model.state_watts_map.get(transition.prev_state_key)
                if prev_w is not None:
                    new_state_w = max(0.0, float(prev_w) + edge.delta_w)
                    if new_state_w >= self.config.min_transition_w:
                        samples = list(model.state_samples.get(key, []))
                        samples.append(new_state_w)
                        model.state_samples[key] = samples[-self.config.max_samples :]
                        model.state_watts_map[key] = round(_median(model.state_samples[key]), 3)
        else:
            # For dimmable lights store full-brightness-equivalent samples so
            # confidence is not penalised by intentional brightness changes.
            full_equiv_watts = watts
            if (
                transition.domain == "light"
                and key == "on"
                and transition.brightness is not None
                and transition.brightness > 0.02
            ):
                full_equiv_watts = watts / (clamp(float(transition.brightness), 0.0, 255.0) / 255.0)

            # Off symmetry check against learned ON wattage.
            if transition.direction == "off" and prior_median is not None and prior_median > 0:
                ratio = clamp(
                    min(full_equiv_watts, prior_median)
                    / max(full_equiv_watts, prior_median),
                    0.0,
                    1.0,
                )
                total = model.off_count + 1
                model.off_symmetry = (
                    (model.off_symmetry * model.off_count) + ratio
                ) / total
                model.off_count = total

            samples = list(model.state_samples.get(key, []))
            samples.append(
                full_equiv_watts if transition.domain == "light" and key == "on" else watts
            )
            model.state_samples[key] = samples[-self.config.max_samples :]

            # Robust median wattage per state.
            state_samples = model.state_samples.get(key, [])
            med = _median(state_samples)
            model.state_watts_map[key] = round(med, 3)

            # Brightness slope for lights (through-origin linear fit).
            if transition.domain == "light" and transition.direction == "on":
                brightness = transition.brightness if transition.brightness is not None else 255.0
                x = clamp(float(brightness), 0.0, 255.0) / 255.0
                if x > 0.02:
                    model.observation_values.append(x)
                    model.observation_watts.append(watts)
                    model.observation_values = model.observation_values[-self.config.max_samples :]
                    model.observation_watts = model.observation_watts[-self.config.max_samples :]
                    denom = sum(v * v for v in model.observation_values)
                    if denom > 1e-9:
                        model.brightness_slope_w = round(
                            sum(
                                v * w
                                for v, w in zip(model.observation_values, model.observation_watts)
                            )
                            / denom,
                            3,
                        )

            # Numeric indicator linear relationship (e.g. thermal kW -> electrical W).
            if model.sensor_kind == "numeric":
                raw_num = (
                    transition.numeric_new
                    if transition.direction == "on"
                    else transition.numeric_prev
                )
                if raw_num is not None:
                    try:
                        numeric_val = abs(float(raw_num))
                        if numeric_val > self.config.numeric_threshold:
                            model.observation_values.append(numeric_val)
                            model.observation_watts.append(watts)
                            model.observation_values = model.observation_values[-self.config.max_samples :]
                            model.observation_watts = model.observation_watts[-self.config.max_samples :]
                            self._fit_numeric_slope(model)
                    except (TypeError, ValueError):
                        pass

        state_samples = model.state_samples.get(key, [])

        # Majority phase, confidence and correlation score.
        all_phase_counts: dict[str, float] = {}
        for counts in model.state_phases.values():
            for phase, count in counts.items():
                all_phase_counts[phase] = all_phase_counts.get(phase, 0.0) + count
        if all_phase_counts:
            model.phase = max(all_phase_counts, key=all_phase_counts.get)

        model.sample_count = sum(len(v) for v in model.state_samples.values())
        model.confidence = max(
            (self._state_confidence(model, k) for k in model.state_samples),
            default=0.0,
        )
        model.last_updated_ts = edge.ts

        # Correlation score: linear for numeric indicators, consistency otherwise.
        consistency = self._consistency(model, key)
        phase_total = sum(all_phase_counts.values()) or 1.0
        phase_purity = (
            max(all_phase_counts.values()) / phase_total if all_phase_counts else 0.0
        )
        fallback_corr = consistency * phase_purity * min(1.0, len(state_samples) / 5.0)
        if (
            model.sensor_kind == "numeric"
            and len(model.observation_values) >= 3
            and len(model.observation_watts) >= 3
        ):
            corr = max(0.0, _pearson(model.observation_values, model.observation_watts))
            if corr == 0.0:
                corr = fallback_corr
        else:
            corr = fallback_corr
        model.correlation_score = round(clamp(corr, 0.0, 1.0), 4)

        if not self.is_confident(model, key):
            return None

        confidence = self._state_confidence(model, key)
        estimated_w = self._estimate_watts(
            model,
            key,
            transition.brightness if transition.new_active else None,
            numeric_value=transition.numeric_new if transition.new_active else None,
        )
        phase = model.phase or edge.phase
        reasons = self._model_reasons(model, key)
        label = "ON" if key == "on" else key.replace("_", " ").upper()
        if not transition.new_active:
            explanation = (
                f"{transition.friendly_name} OFF → saved ~{round(estimated_w)} W on Phase "
                f"{phase.upper()}"
            )
        else:
            explanation = (
                f"{transition.friendly_name} {label} → ~{round(estimated_w)} W on Phase "
                f"{phase.upper()} ({confidence * 100:.0f}%)"
            )
        return {
            "entity_id": entity_id,
            "domain": transition.domain,
            "state_key": key,
            "phase": phase,
            "estimated_w": round(estimated_w, 3),
            "confidence": confidence,
            "reasons": reasons,
            "explanation": explanation,
            "model": model.to_dict(),
            "edge_id": edge.id,
            "ts": edge.ts,
            "active": transition.new_active,
            "newly_learned": not was_confident,
            "area": transition.area,
            "friendly_name": transition.friendly_name,
        }

    def observe_edge(self, edge: PowerEdge) -> dict[str, Any] | None:
        """Let the learner consume an unexplained edge.

        Returns a claim dict when a confident sensor power model explains the
        edge (so the pipeline should not treat it as an unknown appliance).
        """
        self._advance_clock(edge.ts)
        self._prune(edge.ts)
        self._store_claimable_edge(edge)
        transition = self._find_matching_transition(edge)
        if transition is None:
            return None
        self._mark_edge_consumed(edge.id)
        return self._apply_learning(edge, transition)

    @staticmethod
    def _fit_numeric_slope(model: SensorPowerModel) -> None:
        xs = model.observation_values
        ys = model.observation_watts
        n = min(len(xs), len(ys))
        if n == 0:
            return
        xs = xs[:n]
        ys = ys[:n]
        denom = sum(x * x for x in xs)
        if denom <= 1e-9:
            return
        through_origin_slope = sum(x * y for x, y in zip(xs, ys)) / denom
        slope = max(0.0, through_origin_slope)
        intercept = 0.0
        if n >= 4:
            x_span = max(xs) - min(xs)
            if x_span > 0.2 * max(abs(max(xs)), 1e-6):
                corr = _pearson(xs, ys)
                if corr >= 0.6:
                    mx = sum(xs) / n
                    my = sum(ys) / n
                    vx = sum((x - mx) ** 2 for x in xs)
                    if vx > 1e-9:
                        ols_slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx
                        ols_intercept = my - ols_slope * mx
                        if ols_slope > 0 and ols_intercept >= 0:
                            slope = ols_slope
                            intercept = ols_intercept
        model.numeric_slope_w = round(slope, 4)
        model.numeric_intercept_w = round(intercept, 3)

    def observe_residual(
        self, now_ts: float, phase_residuals: dict[str, float]
    ) -> list[str]:
        """Continuously correlate modulating numeric indicators against phase residual W.

        Allows smoothly ramping inverter loads (e.g. heat pump compressor modulation %)
        to learn their phase and linear W-per-unit slope even without sharp step edges.
        Returns entity_ids whose models were updated and are now confident.
        """
        now_ts = float(now_ts)
        if now_ts - self._last_residual_obs_ts < 30.0:
            return []
        self._last_residual_obs_ts = now_ts
        if not phase_residuals:
            return []

        updated_confident: list[str] = []
        for entity_id, rec in self._last_states.items():
            if rec.get("kind") != "numeric" or not rec.get("usable"):
                continue
            num = rec.get("numeric")
            if num is None:
                continue
            num_val = abs(float(num))
            existing = self._models.get(entity_id)
            if existing is not None and existing.dismissed:
                continue

            if not rec.get("active") or num_val <= self.config.numeric_threshold:
                # Track EMA baseline residual per phase while this numeric load is off.
                base_map = self._residual_baselines.setdefault(entity_id, {})
                for phase, res_w in phase_residuals.items():
                    if not math.isfinite(res_w):
                        continue
                    prev_b = base_map.get(phase)
                    base_map[phase] = (
                        float(res_w)
                        if prev_b is None
                        else 0.85 * prev_b + 0.15 * float(res_w)
                    )
                continue

            base_map = self._residual_baselines.get(entity_id)
            if not base_map:
                continue
            phase_bufs = self._residual_samples.setdefault(entity_id, {})
            best_phase: str | None = None
            best_score = 0.0
            best_xs: list[float] = []
            best_ys: list[float] = []
            for phase, res_w in phase_residuals.items():
                if phase not in base_map or not math.isfinite(res_w):
                    continue
                excess_w = float(res_w) - base_map[phase]
                if excess_w < self.config.min_transition_w:
                    continue
                buf = phase_bufs.setdefault(phase, [])
                buf.append((num_val, excess_w))
                if len(buf) > self.config.max_samples:
                    del buf[: len(buf) - self.config.max_samples]
                if len(buf) >= 6:
                    xs = [p[0] for p in buf]
                    ys = [p[1] for p in buf]
                    x_span = max(xs) - min(xs)
                    if x_span > 0.15 * max(max(xs), 1e-6):
                        corr = _pearson(xs, ys)
                    else:
                        # Constant active numeric level: evaluate tightness of excess_w.
                        med_y = _median(ys)
                        iqr = _percentile(ys, 0.75) - _percentile(ys, 0.25)
                        corr = clamp(1.0 - (iqr / max(med_y, 1.0)) * 1.5, 0.0, 1.0)
                    # Prefer higher correlation and stronger wattage signal.
                    if corr >= 0.65:
                        score = corr * min(1.0, len(buf) / 10.0)
                        if score > best_score:
                            best_score = score
                            best_phase = phase
                            best_xs = xs
                            best_ys = ys

            if best_phase is None:
                continue

            model = existing
            if model is None:
                model = SensorPowerModel(
                    entity_id=entity_id,
                    domain=str(rec.get("domain") or "sensor"),
                    sensor_kind="numeric",
                    phase=best_phase,
                    name=str(rec.get("friendly_name") or entity_id),
                )
                self._models[entity_id] = model
            model.phase = best_phase
            model.observation_values = list(best_xs[-self.config.max_samples :])
            model.observation_watts = list(best_ys[-self.config.max_samples :])
            self._fit_numeric_slope(model)
            model.state_samples["on"] = list(best_ys[-self.config.max_samples :])
            model.state_watts_map["on"] = round(_median(best_ys), 3)
            model.sample_count = len(model.state_samples["on"])
            model.correlation_score = round(clamp(best_score, 0.0, 1.0), 4)
            model.confidence = max(
                self._state_confidence(model, "on"),
                round(clamp(best_score * 0.9, 0.0, 0.92), 4),
            )
            model.last_updated_ts = now_ts
            if self.is_confident(model, "on"):
                updated_confident.append(entity_id)

        return updated_confident

    # -------------------------------------------------------------- model queries
    @staticmethod
    def _is_modulating_hvac_model(model: SensorPowerModel) -> bool:
        if model.domain == "climate":
            return True
        hay = f"{model.entity_id} {model.name}".lower()
        return any(hint in hay for hint in NUMERIC_DIRECT_HINTS)

    def _consistency(self, model: SensorPowerModel, key: str) -> float:
        samples = model.state_samples.get(key, [])
        if not samples:
            return 0.0
        med = _median(samples)
        if len(samples) < 2:
            return 0.0
        if len(samples) < 4:
            spread = (max(samples) - min(samples)) / max(abs(med), 1.0)
        else:
            spread = (_percentile(samples, 0.75) - _percentile(samples, 0.25)) / max(
                abs(med), 1.0
            )
        raw_consistency = clamp(1.0 - spread * 2.5, 0.0, 1.0)
        # Modulating HVAC/compressor binary/climate models legitimately vary wattage
        # between heating and DHW modes; when transition hit-rate proves causality,
        # use a gentler spread penalty instead of collapsing to 0.
        if self._is_modulating_hvac_model(model) and len(samples) >= self.config.min_samples:
            hit_rate = (
                (model.matched_transitions + 1.0) / (model.total_transitions + 1.0)
                if model.total_transitions > 0
                else 1.0
            )
            if hit_rate >= 0.45:
                floor = 0.62 if (hit_rate >= 0.6 and len(samples) >= 5) else 0.0
                hvac_consistency = clamp(1.0 - spread * 0.65, floor, 1.0)
                raw_consistency = max(raw_consistency, hvac_consistency)
        # For modulating numeric indicators (e.g. inverter heat pump thermal kW),
        # wattage varies proportionally with the numeric reading; evaluate fit
        # error against the learned linear slope so modulation isn't penalized.
        if (
            model.sensor_kind == "numeric"
            and key == "on"
            and model.numeric_slope_w > 0
            and len(model.observation_values) >= 2
            and len(model.observation_watts) >= 2
        ):
            n = min(len(model.observation_values), len(model.observation_watts))
            rel_errors = [
                abs(
                    w
                    - (model.numeric_intercept_w + model.numeric_slope_w * x)
                )
                / max(abs(w), 1.0)
                for x, w in zip(
                    model.observation_values[:n], model.observation_watts[:n]
                )
            ]
            linear_consistency = clamp(1.0 - _median(rel_errors) * 3.0, 0.0, 1.0)
            return max(raw_consistency, linear_consistency)
        return raw_consistency

    def _state_confidence(self, model: SensorPowerModel, key: str) -> float:
        samples = model.state_samples.get(key, [])
        n = len(samples)
        if n == 0:
            return 0.0
        if model.total_transitions > 0:
            hit_rate = clamp(
                (model.matched_transitions + 1.0) / (model.total_transitions + 1.0),
                0.0,
                1.0,
            )
            precision_factor = 0.2 + 0.8 * hit_rate
        else:
            precision_factor = 1.0
        if n < self.config.min_samples:
            # Still report a below-threshold value for UI/debugging.
            return round(
                min(
                    0.49,
                    (n / (self.config.min_samples + 1))
                    * self._consistency(model, key)
                    * precision_factor,
                ),
                4,
            )
        consistency = self._consistency(model, key)
        sample_factor = min(1.0, n / (self.config.min_samples + 1))
        sym = model.off_symmetry if model.off_count > 0 else 0.65
        sym_factor = 0.6 + 0.4 * clamp(sym, 0.0, 1.0)
        return round(
            clamp(sample_factor * consistency * sym_factor * precision_factor, 0.0, 1.0),
            4,
        )

    def is_confident(self, model: SensorPowerModel | None, key: str | None = None) -> bool:
        if model is None or model.dismissed:
            return False
        if key is not None:
            samples = model.state_samples.get(key, [])
            if len(samples) < self.config.min_samples:
                return False
            return self._state_confidence(model, key) >= self.config.confidence_threshold
        best_key = None
        best_conf = 0.0
        for candidate in model.state_samples:
            conf = self._state_confidence(model, candidate)
            if conf > best_conf:
                best_conf = conf
                best_key = candidate
        if best_key is None:
            return False
        return (
            len(model.state_samples.get(best_key, [])) >= self.config.min_samples
            and best_conf >= self.config.confidence_threshold
        )

    def _estimate_watts(
        self,
        model: SensorPowerModel,
        key: str,
        brightness: float | None = None,
        numeric_value: float | None = None,
    ) -> float:
        if (
            model.domain == "light"
            and key == "on"
            and model.brightness_slope_w > 0
            and brightness is not None
        ):
            return model.brightness_slope_w * clamp(float(brightness), 0.0, 255.0) / 255.0
        if (
            model.sensor_kind == "numeric"
            and key == "on"
            and model.numeric_slope_w > 0
            and numeric_value is not None
        ):
            return max(
                0.0,
                model.numeric_intercept_w + model.numeric_slope_w * abs(float(numeric_value)),
            )
        return float(model.state_watts_map.get(key, 0.0))

    def _model_reasons(self, model: SensorPowerModel, key: str) -> list[str]:
        samples = model.state_samples.get(key, [])
        confidence = self._state_confidence(model, key)
        reasons = [
            f"Learned from {len(samples)} transitions",
            f"Phase {(model.phase or '?').upper()}",
            f"{confidence * 100:.0f}% consistency",
        ]
        if model.off_count:
            reasons.append(f"On/off symmetry {model.off_symmetry * 100:.0f}%")
        return reasons

    def estimate_for_state(
        self,
        entity_id: str,
        state_key: str = "on",
        brightness: float | None = None,
        numeric_value: float | None = None,
    ) -> dict[str, Any] | None:
        model = self._models.get(entity_id)
        if not self.is_confident(model, state_key):
            return None
        assert model is not None
        estimated_w = self._estimate_watts(
            model, state_key, brightness, numeric_value=numeric_value
        )
        confidence = self._state_confidence(model, state_key)
        return {
            "entity_id": entity_id,
            "domain": model.domain,
            "state_key": state_key,
            "estimated_w": round(estimated_w, 3),
            "phase": model.phase,
            "confidence": confidence,
            "name": model.name or entity_id,
            "reasons": self._model_reasons(model, state_key),
            "model": model,
        }

    def current_estimate(self, entity_id: str) -> dict[str, Any] | None:
        record = self._last_states.get(entity_id)
        if not record or not record.get("active") or not record.get("usable"):
            return None
        key = str(record.get("state_key", "on"))
        return self.estimate_for_state(
            entity_id,
            key,
            record.get("brightness"),
            numeric_value=record.get("numeric"),
        )

    def pop_notifications(self) -> list[dict[str, Any]]:
        items = self._notifications
        self._notifications = []
        return items

    def models(self) -> dict[str, SensorPowerModel]:
        return self._models

    def get_model(self, entity_id: str) -> SensorPowerModel | None:
        return self._models.get(entity_id)

    def promote_model(
        self, entity_id: str, promoted: bool = True, name: str | None = None
    ) -> SensorPowerModel | None:
        model = self._models.get(entity_id)
        if model is None:
            return None
        model.promoted = bool(promoted)
        if promoted:
            model.dismissed = False
        if name:
            model.name = name
        return model

    def dismiss_model(
        self, entity_id: str, dismissed: bool = True
    ) -> SensorPowerModel | None:
        model = self._models.get(entity_id)
        if model is None:
            return None
        model.dismissed = bool(dismissed)
        if dismissed:
            model.promoted = False
        return model

    def prune(self, now_ts: float) -> None:
        self._prune(now_ts)

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "models": {k: v.to_dict() for k, v in self._models.items()},
            "pending": [t.to_dict() for t in self._pending],
            "claimable_edges": list(self._claimable_edges),
            "last_states": self._last_states,
            "transition_counts": dict(self._transition_counts),
            "counter": self._counter,
            "clock": self._clock,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StatePowerLearner:
        learner = cls(StateLearnerConfig.from_dict((data or {}).get("config")))
        if not data:
            return learner
        for entity_id, model_data in (data.get("models") or {}).items():
            model = SensorPowerModel.from_dict(model_data)
            if model:
                learner._models[entity_id] = model
        learner._pending = deque(
            [_Transition.from_dict(t) for t in data.get("pending", [])], maxlen=200
        )
        learner._claimable_edges = deque(
            list(data.get("claimable_edges", [])), maxlen=400
        )
        learner._last_states = dict(data.get("last_states") or {})
        learner._transition_counts = {
            str(k): int(v) for k, v in (data.get("transition_counts") or {}).items()
        }
        learner._counter = int(data.get("counter", 0))
        learner._clock = float(data.get("clock", 0.0))
        return learner


class ContextCueBus:
    """Turns slower/indirect specialized sensors into time-limited cues."""

    def __init__(self, config: CueBusConfig | None = None) -> None:
        self.config = config or CueBusConfig()
        self._active: list[ContextCue] = []
        self._history: dict[str, deque[tuple[float, float]]] = {}
        self._last_cues: dict[str, float] = {}
        self._last_values: dict[str, dict[str, Any]] = {}
        self._zone_home_count: float | None = None
        self._persons: dict[str, bool] = {}
        self._presence: dict[str, bool] = {}
        self._last_motion_ts: float | None = None
        self._last_human_activity_ts: float | None = None
        self._occupancy_mode = "unknown"
        self._owners: dict[str, str] = {}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _friendly(entity_id: str, attrs: dict[str, Any]) -> str:
        return str(attrs.get("friendly_name") or entity_id)

    @staticmethod
    def _infer_area(entity_id: str, area: str, attrs: dict[str, Any]) -> str:
        if area:
            return area
        for key in ("area", "suggested_area", "room"):
            if attrs.get(key):
                return str(attrs[key])
        haystack = f"{entity_id} {attrs.get('friendly_name', '')}".lower()
        area_words = [
            ("bathroom", ("bathroom", "bath", "ensuite", "shower")),
            ("kitchen", ("kitchen", "hob", "oven", "kettle")),
            ("washroom", ("washroom", "laundry", "utility", "dryer")),
            ("living", ("living", "lounge", "media", "tv")),
            ("bedroom", ("bedroom",)),
            ("office", ("office", "study")),
            ("garage", ("garage",)),
        ]
        for canonical, words in area_words:
            if any(word in haystack for word in words):
                return canonical
        return ""

    def _emit(
        self,
        ts: float,
        entity_id: str,
        cue_type: str,
        area: str,
        magnitude: float,
        ttl_s: float,
        label: str,
    ) -> ContextCue | None:
        gap_key = f"{entity_id}|{cue_type}"
        last = self._last_cues.get(gap_key)
        gap = 10.0 if cue_type in ("water_flow", "acoustic_spike", "illuminance_jump") else 30.0
        if cue_type in ("vibration", "contact_open", "network_active"):
            gap = 1.0
        if cue_type in ("outdoor_cold", "outdoor_hot"):
            gap = 300.0
        if last is not None and ts - last < gap:
            return None
        cue = ContextCue(
            ts=float(ts),
            entity_id=entity_id,
            cue_type=cue_type,
            area=area,
            magnitude=float(magnitude),
            ttl_s=float(ttl_s),
            label=label,
        )
        self._active.append(cue)
        self._last_cues[gap_key] = float(ts)
        return cue

    def _prior_points(self, entity_id: str, ts: float, window_s: float) -> list[tuple[float, float]]:
        history = self._history.get(entity_id)
        if not history:
            return []
        return [
            (h_ts, h_val)
            for h_ts, h_val in history
            if ts - window_s <= h_ts <= ts and h_ts <= ts
        ]

    def _append_history(self, entity_id: str, ts: float, value: float) -> None:
        history = self._history.get(entity_id)
        if history is None:
            history = deque(maxlen=self.config.max_history)
            self._history[entity_id] = history
        history.append((float(ts), float(value)))

    def _refresh_occupancy(self, ts: float) -> str:
        has_source = bool(
            self._zone_home_count is not None
            or self._persons
            or self._presence
            or self._last_motion_ts is not None
            or self._last_human_activity_ts is not None
        )
        if not has_source:
            self._occupancy_mode = "unknown"
            return self._occupancy_mode
        person_home = bool(self._zone_home_count and self._zone_home_count > 0)
        if any(self._persons.values()):
            person_home = True
        motion_home = any(self._presence.values()) or (
            self._last_motion_ts is not None
            and ts - self._last_motion_ts <= self.config.motion_timeout_s
        )
        guest_active = (
            self._last_human_activity_ts is not None
            and ts - self._last_human_activity_ts <= self.config.guest_timeout_s
        )
        if person_home or motion_home:
            hour = _local_hour(float(ts), self.config.tz_name)
            mode = "night" if hour >= 23 or hour < 6 else "home"
        elif guest_active:
            # No registered person is home, but recent indoor human activity
            # (lights, media, water flow, interior doors) indicates a guest.
            mode = "guest"
        else:
            mode = "away"
        changed = mode != self._occupancy_mode
        self._occupancy_mode = mode
        if changed and mode in ("home", "night", "guest"):
            # Occupancy cues are informational; classifier uses occupancy_mode.
            self._emit(
                ts,
                "zone.home",
                "occupancy",
                "",
                1.0,
                900.0,
                f"Occupancy: {mode}",
            )
        return mode

    @property
    def occupancy_mode(self) -> str:
        return self._occupancy_mode

    # ----------------------------------------------------------------- ingestion
    def ingest_state(
        self,
        ts: float,
        entity_id: str,
        state: Any,
        attributes: dict[str, Any] | None = None,
        *,
        domain: str | None = None,
        area: str = "",
        numeric_value: Any = None,
    ) -> list[ContextCue]:
        ts = float(ts)
        attrs = dict(attributes or {})
        domain = (domain or entity_id.split(".")[0]).lower()
        area = self._infer_area(entity_id, area, attrs)
        state_str = "" if state is None else str(state).strip()
        lower = state_str.lower()
        value = numeric_value if numeric_value is not None else _try_float(state_str)
        try:
            value = float(value) if value is not None else None
        except (TypeError, ValueError):
            value = None
        if value is not None and not math.isfinite(value):
            value = None
        prev = self._last_values.get(entity_id)
        self._last_values[entity_id] = {
            "ts": ts,
            "state": state_str,
            "lower": lower,
            "value": value,
            "attributes": attrs,
            "domain": domain,
            "area": area,
        }
        cues: list[ContextCue] = []
        friendly = self._friendly(entity_id, attrs)
        if lower in UNUSABLE_STATES:
            # Preserve state but do not generate evidence from unavailable data.
            return cues

        dc = str(attrs.get("device_class") or "").lower()
        unit_raw = str(attrs.get("unit_of_measurement") or "").strip()
        unit = unit_raw.lower()
        id_l = entity_id.lower()
        name_l = str(attrs.get("friendly_name") or "").lower()
        haystack = f"{id_l} {name_l}"

        # ---- Occupancy sources
        is_motion = (
            domain == "binary_sensor"
            and dc in ("motion", "presence", "occupancy")
        ) or any(word in haystack for word in ("motion", "presence", "occupancy")) and domain in ("binary_sensor",)
        if domain == "zone" or entity_id.startswith("zone."):
            if value is not None:
                self._zone_home_count = value
            self._refresh_occupancy(ts)
            return cues
        if domain == "person":
            self._persons[entity_id] = lower == "home"
            self._refresh_occupancy(ts)
            return cues
        if is_motion:
            active = lower in ("on", "true", "home", "occupied", "detected", "1")
            self._presence[entity_id] = active
            if active:
                self._last_motion_ts = ts
            self._refresh_occupancy(ts)
            return cues

        # ---- Indoor human-activity transitions (guest presence fallback)
        if domain == "light" and prev is not None:
            if lower == "on" and prev.get("lower") in OFF_STATES:
                self._last_human_activity_ts = ts
                self._refresh_occupancy(ts)
        elif domain == "media_player" and prev is not None:
            if lower == "playing" and prev.get("lower") != "playing":
                self._last_human_activity_ts = ts
                self._refresh_occupancy(ts)

        # ---- Water flow cues
        is_water_unit = unit in {
            "l/min",
            "l/h",
            "l/s",
            "m3/h",
            "m³/h",
            "gal/min",
            "gpm",
            "ml/min",
        }
        is_water_id = any(
            hint in haystack
            for hint in ("water_flow", "water flow", "flow_rate", "flow rate", "water_meter", "water pulse")
        )
        if domain == "sensor" and (is_water_unit or is_water_id or dc in ("volume_flow_rate", "water")):
            if value is not None:
                prev_val = prev.get("value") if prev else None
                prev_active = bool(prev_val is not None and prev_val > 0)
                active = value > 0
                if active and (prev is None or not prev_active):
                    if prev is not None:
                        self._last_human_activity_ts = ts
                        self._refresh_occupancy(ts)
                    label = f"Water flow {value:g} {unit_raw}".strip()
                    cue = self._emit(
                        ts, entity_id, "water_flow", area, value, self.config.water_ttl_s, label
                    )
                    if cue:
                        cues.append(cue)
            return cues
        if (
            domain == "binary_sensor"
            and is_water_id
            and lower in ("on", "true", "1")
        ):
            cue = self._emit(
                ts, entity_id, "water_flow", area, 1.0, self.config.water_ttl_s, f"{friendly} pulse"
            )
            if cue:
                cues.append(cue)
            return cues

        # ---- Humidity rate-of-rise
        is_humidity = domain == "sensor" and (
            dc == "humidity" or "humidity" in haystack or (unit == "%" and "rh" in haystack)
        )
        if is_humidity:
            if value is not None:
                prior = self._prior_points(entity_id, ts, self.config.humidity_window_s)
                if prior:
                    min_ts, min_val = min(prior, key=lambda item: item[1])
                    delta = value - min_val
                    if delta >= self.config.humidity_rise_pct and ts - min_ts >= 0:
                        label = f"Humidity +{delta:.1f}% in {area or friendly}"
                        cue = self._emit(
                            ts,
                            entity_id,
                            "humidity_rise",
                            area,
                            delta,
                            self.config.humidity_ttl_s,
                            label,
                        )
                        if cue:
                            cues.append(cue)
                self._append_history(entity_id, ts, value)
            return cues

        # ---- Air quality spikes
        aq_classes = {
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
        is_aq = domain == "sensor" and (
            dc in aq_classes
            or unit in ("µg/m³", "ug/m3", "ppm", "ppb")
            or any(word in haystack for word in ("pm25", "pm2.5", "pm10", "voc", "co2", "air_quality", "aqi"))
        )
        if is_aq:
            if value is not None:
                kind = "pm"
                if "co2" in haystack or dc == "carbon_dioxide" or (unit == "ppm" and "co2" in haystack):
                    kind = "co2"
                elif "voc" in haystack or "volatile" in dc or unit == "ppb":
                    kind = "voc"
                thresholds = {
                    "co2": (150.0, 1.20),
                    "voc": (100.0, 1.50),
                    "pm": (15.0, 1.50),
                }
                abs_threshold, ratio_threshold = thresholds[kind]
                prior = self._prior_points(entity_id, ts, self.config.air_window_s)
                if prior:
                    min_ts, min_val = min(prior, key=lambda item: item[1])
                    delta = value - min_val
                    ratio = value / max(min_val, 1e-6) if min_val > 0 else 0.0
                    if delta >= abs_threshold or (min_val > 0 and ratio >= ratio_threshold and delta > abs_threshold * 0.3):
                        name = {"co2": "CO₂", "voc": "VOC", "pm": "PM2.5"}[kind]
                        suffix = f" {unit_raw}" if unit_raw else ""
                        label = f"{name} spike +{delta:g}{suffix}".strip()
                        cue = self._emit(
                            ts,
                            entity_id,
                            "air_quality_spike",
                            area,
                            delta,
                            self.config.air_ttl_s,
                            label,
                        )
                        if cue:
                            cues.append(cue)
                self._append_history(entity_id, ts, value)
            return cues

        # ---- Temperature rise / outdoor demand cues
        is_temperature = domain == "sensor" and (
            dc == "temperature"
            or unit in ("°c", "°f")
            or "temperature" in haystack
        )
        if is_temperature:
            if value is not None:
                is_outdoor = any(
                    word in haystack for word in ("outdoor", "outside", "weather")
                )
                if is_outdoor:
                    if value <= self.config.outdoor_cold_c:
                        label = (
                            f"Outdoor cold {value:g}{unit_raw or '°C'} "
                            "(heating demand)"
                        )
                        cue = self._emit(
                            ts,
                            entity_id,
                            "outdoor_cold",
                            area,
                            value,
                            self.config.outdoor_ttl_s,
                            label,
                        )
                        if cue:
                            cues.append(cue)
                    elif value >= self.config.outdoor_hot_c:
                        label = (
                            f"Outdoor hot {value:g}{unit_raw or '°C'} "
                            "(cooling demand)"
                        )
                        cue = self._emit(
                            ts,
                            entity_id,
                            "outdoor_hot",
                            area,
                            value,
                            self.config.outdoor_ttl_s,
                            label,
                        )
                        if cue:
                            cues.append(cue)
                    return cues
                prior = self._prior_points(entity_id, ts, self.config.temp_window_s)
                if prior:
                    min_ts, min_val = min(prior, key=lambda item: item[1])
                    delta = value - min_val
                    if delta >= self.config.temp_rise_c:
                        label = f"Temperature +{delta:.1f}{unit_raw or '°C'} in {area or friendly}"
                        cue = self._emit(
                            ts,
                            entity_id,
                            "temp_rise",
                            area,
                            delta,
                            self.config.temp_ttl_s,
                            label,
                        )
                        if cue:
                            cues.append(cue)
                self._append_history(entity_id, ts, value)
            return cues

        # ---- Vibration
        if domain == "binary_sensor" and (
            dc == "vibration" or "vibration" in haystack or "vibrate" in haystack
        ):
            if lower in ("on", "true", "detected", "1"):
                cue = self._emit(
                    ts,
                    entity_id,
                    "vibration",
                    area,
                    1.0,
                    self.config.vibration_ttl_s,
                    f"{friendly} vibration",
                )
                if cue:
                    cues.append(cue)
            return cues

        # ---- Appliance door / contact
        if domain == "binary_sensor" and (
            dc in ("door", "opening", "window", "garage_door")
            or any(word in haystack for word in ("door", "window", "contact", "reed", "hall"))
        ):
            if lower in ("on", "open", "true", "1"):
                label = f"{friendly} opened"
                cue = self._emit(
                    ts,
                    entity_id,
                    "contact_open",
                    area,
                    1.0,
                    self.config.contact_ttl_s,
                    label,
                )
                if cue:
                    cues.append(cue)
            return cues

        # ---- Acoustic SPL spike
        is_acoustic = domain == "sensor" and (
            dc == "sound_pressure"
            or unit in ("db", "dba")
            or any(word in haystack for word in ("sound", "acoustic", "noise", "spl"))
        )
        if is_acoustic:
            if value is not None:
                prior = self._prior_points(entity_id, ts, 120.0)
                if prior:
                    min_ts, min_val = min(prior, key=lambda item: item[1])
                    delta = value - min_val
                    if delta >= 10.0:
                        cue = self._emit(
                            ts,
                            entity_id,
                            "acoustic_spike",
                            area,
                            delta,
                            self.config.acoustic_ttl_s,
                            f"{friendly} +{delta:.0f} dB",
                        )
                        if cue:
                            cues.append(cue)
                self._append_history(entity_id, ts, value)
            return cues

        # ---- Illuminance jump
        is_illuminance = domain == "sensor" and (
            dc == "illuminance" or unit in ("lx", "lux")
        )
        if is_illuminance:
            if value is not None:
                prior = self._prior_points(entity_id, ts, 120.0)
                if prior:
                    min_ts, min_val = min(prior, key=lambda item: item[1])
                    delta = value - min_val
                    ratio = value / max(min_val, 1e-6) if min_val > 0 else 0.0
                    if delta >= 80.0 and (min_val <= 0 or ratio >= 1.8) or (
                        min_val > 0 and ratio >= 2.5 and delta >= 25.0
                    ):
                        cue = self._emit(
                            ts,
                            entity_id,
                            "illuminance_jump",
                            area,
                            delta,
                            self.config.illuminance_ttl_s,
                            f"{friendly} +{delta:.0f} lx",
                        )
                        if cue:
                            cues.append(cue)
                self._append_history(entity_id, ts, value)
            return cues

        # ---- Network / device online cues
        if domain == "device_tracker":
            active = lower in ("home", "on", "connected")
            prev_active = bool(prev and prev.get("lower") in ("home", "on", "connected"))
            if active and not prev_active:
                cue = self._emit(
                    ts,
                    entity_id,
                    "network_active",
                    area,
                    1.0,
                    self.config.network_ttl_s,
                    f"{friendly} online",
                )
                if cue:
                    cues.append(cue)
            return cues
        if domain == "binary_sensor" and any(
            word in haystack for word in ("network", "online", "connected", "wifi", "dhcp", "ping")
        ):
            if lower in ("on", "true", "connected", "1"):
                prev_on = bool(prev and prev.get("lower") in ("on", "true", "connected", "1"))
                if not prev_on:
                    cue = self._emit(
                        ts,
                        entity_id,
                        "network_active",
                        area,
                        1.0,
                        self.config.network_ttl_s,
                        f"{friendly} online",
                    )
                    if cue:
                        cues.append(cue)
            return cues

        return cues

    # ---------------------------------------------------------------- cue queries
    def prune(self, now_ts: float) -> None:
        self._active = [cue for cue in self._active if cue.expires_ts >= now_ts]
        self._refresh_occupancy(now_ts)

    def active_cues(self, now_ts: float | None = None) -> list[ContextCue]:
        if now_ts is not None:
            self.prune(now_ts)
        return list(self._active)

    def inject_cue(self, cue: ContextCue) -> None:
        self._active.append(cue)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "active_cues": [c.to_dict() for c in self._active],
            "history": {
                k: [[ts, val] for ts, val in v] for k, v in self._history.items()
            },
            "last_cues": dict(self._last_cues),
            "last_values": self._last_values,
            "zone_home_count": self._zone_home_count,
            "persons": dict(self._persons),
            "presence": dict(self._presence),
            "last_motion_ts": self._last_motion_ts,
            "last_human_activity_ts": self._last_human_activity_ts,
            "occupancy_mode": self._occupancy_mode,
            "owners": dict(self._owners),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ContextCueBus:
        bus = cls(CueBusConfig.from_dict((data or {}).get("config")))
        if not data:
            return bus
        bus._active = [
            cue
            for cue in (ContextCue.from_dict(c) for c in data.get("active_cues", []))
            if cue is not None
        ]
        bus._history = {
            k: deque(
                [(float(ts), float(val)) for ts, val in v],
                maxlen=bus.config.max_history,
            )
            for k, v in (data.get("history") or {}).items()
        }
        bus._last_cues = {k: float(v) for k, v in (data.get("last_cues") or {}).items()}
        bus._last_values = dict(data.get("last_values") or {})
        bus._zone_home_count = data.get("zone_home_count")
        bus._persons = {k: bool(v) for k, v in (data.get("persons") or {}).items()}
        bus._presence = {k: bool(v) for k, v in (data.get("presence") or {}).items()}
        bus._last_motion_ts = data.get("last_motion_ts")
        bus._last_human_activity_ts = data.get("last_human_activity_ts")
        bus._occupancy_mode = str(data.get("occupancy_mode") or "unknown")
        bus._owners = dict(data.get("owners") or {})
        return bus


class SensorFusion:
    """Facade combining the direct state learner and contextual cue bus."""

    def __init__(
        self,
        learner_config: StateLearnerConfig | CueBusConfig | None = None,
        cue_config: CueBusConfig | None = None,
    ) -> None:
        if isinstance(learner_config, CueBusConfig):
            cue_config = learner_config
            learner_config = None
        self.learner = StatePowerLearner(learner_config)
        self.bus = ContextCueBus(cue_config)

    def ingest_state(
        self,
        ts: float,
        entity_id: str,
        state: Any,
        attributes: dict[str, Any] | None = None,
        *,
        domain: str | None = None,
        area: str = "",
        numeric_value: Any = None,
    ) -> list[ContextCue]:
        self.learner.ingest_state(
            ts,
            entity_id,
            state,
            attributes,
            domain=domain,
            area=area,
            numeric_value=numeric_value,
        )
        return self.bus.ingest_state(
            ts,
            entity_id,
            state,
            attributes,
            domain=domain,
            area=area,
            numeric_value=numeric_value,
        )

    def observe_edge(self, edge: PowerEdge) -> dict[str, Any] | None:
        return self.learner.observe_edge(edge)

    def observe_residual(
        self, now_ts: float, phase_residuals: dict[str, float]
    ) -> list[str]:
        return self.learner.observe_residual(now_ts, phase_residuals)

    def pop_state_notifications(self) -> list[dict[str, Any]]:
        return self.learner.pop_notifications()

    def active_cues(self, now_ts: float | None = None) -> list[ContextCue]:
        return self.bus.active_cues(now_ts)

    def prune(self, now_ts: float) -> None:
        self.learner.prune(now_ts)
        self.bus.prune(now_ts)

    @property
    def occupancy_mode(self) -> str:
        return self.bus.occupancy_mode

    def models(self) -> dict[str, SensorPowerModel]:
        return self.learner.models()

    def get_model(self, entity_id: str) -> SensorPowerModel | None:
        return self.learner.get_model(entity_id)

    def is_confident(self, model: SensorPowerModel | None, key: str | None = None) -> bool:
        return self.learner.is_confident(model, key)

    def estimate_for_state(
        self,
        entity_id: str,
        state_key: str = "on",
        brightness: float | None = None,
        numeric_value: float | None = None,
    ) -> dict[str, Any] | None:
        return self.learner.estimate_for_state(
            entity_id, state_key, brightness, numeric_value=numeric_value
        )

    def current_estimate(self, entity_id: str) -> dict[str, Any] | None:
        return self.learner.current_estimate(entity_id)

    def promote_model(
        self, entity_id: str, promoted: bool = True, name: str | None = None
    ) -> SensorPowerModel | None:
        return self.learner.promote_model(entity_id, promoted, name)

    def dismiss_model(
        self, entity_id: str, dismissed: bool = True
    ) -> SensorPowerModel | None:
        return self.learner.dismiss_model(entity_id, dismissed)

    def sensor_models(self) -> list[dict[str, Any]]:
        result = []
        for model in self.learner.models().values():
            data = model.to_dict()
            data["confident"] = self.learner.is_confident(model)
            data["state_confidences"] = {
                key: self.learner._state_confidence(model, key)
                for key in model.state_samples
            }
            result.append(data)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {"learner": self.learner.to_dict(), "bus": self.bus.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SensorFusion:
        fusion = cls()
        if not data:
            return fusion
        fusion.learner = StatePowerLearner.from_dict(data.get("learner"))
        fusion.bus = ContextCueBus.from_dict(data.get("bus"))
        return fusion


__all__ = [
    "ContextCueBus",
    "CueBusConfig",
    "SensorFusion",
    "StateLearnerConfig",
    "StatePowerLearner",
]
