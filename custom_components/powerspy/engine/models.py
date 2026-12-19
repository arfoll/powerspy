"""Core data models for the PowerSpy inference engine.

Everything in the engine package is pure Python (stdlib only) and completely
independent from Home Assistant so that it can be exercised both inside Home
Assistant Core and in the offline replay harness.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

PhaseId = Literal["total", "a", "b", "c", "ab", "ac", "bc", "abc"]


def _clean(value: Any) -> Any:
    """Recursively convert dataclasses/tuples to JSON-friendly primitives."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    return value


def _to_dict(obj: Any) -> dict[str, Any]:
    return {f.name: _clean(getattr(obj, f.name)) for f in fields(obj)}


def _from_dict(cls: type, data: dict[str, Any] | None) -> Any:
    """Construct a dataclass, ignoring unknown keys and filling defaults."""
    if not data:
        return None
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class PhaseReading:
    """One normalized electrical reading for a phase (or derived total)."""

    ts: float
    active_w: float = 0.0
    current_a: float | None = None
    voltage_v: float | None = None
    reactive_var: float | None = None
    power_factor: float | None = None
    phase: str = "total"

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PhaseReading | None:
        return _from_dict(cls, data)


@dataclass
class PowerEdge:
    """A settled step change detected on an electrical phase."""

    id: str
    ts: float
    phase: str
    delta_w: float
    delta_var: float = 0.0
    pf: float | None = None
    inrush_ratio: float = 1.0
    rise_time_s: float = 0.0
    pre_w: float = 0.0
    post_w: float = 0.0
    attribution: str = "unexplained"
    detected_ts: float | None = None
    sensor_entity_id: str | None = None
    matched_submeters: list[str] = field(default_factory=list)
    phases: list[str] = field(default_factory=list)

    @property
    def is_on(self) -> bool:
        return self.delta_w >= 0

    @property
    def direction(self) -> str:
        return "on" if self.delta_w >= 0 else "off"

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PowerEdge | None:
        return _from_dict(cls, data)


@dataclass
class LoadCycle:
    """A completed ON -> OFF appliance cycle."""

    id: str
    phase: str
    start_ts: float
    end_ts: float
    steady_w: float
    peak_w: float
    reactive_var: float = 0.0
    pf: float | None = None
    duration_s: float = 0.0
    cluster_id: str | None = None
    matched_sensor_id: str | None = None
    on_edge_id: str | None = None
    off_edge_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LoadCycle | None:
        return _from_dict(cls, data)


@dataclass
class AppliancePrior:
    """Built-in catalog signature template."""

    id: str
    name: str
    category: str
    power_min_w: float
    power_max_w: float
    pf_min: float = 0.55
    pf_max: float = 1.0
    duration_min_s: float = 30.0
    duration_max_s: float = 7200.0
    cues: list[str] = field(default_factory=list)
    periodic: bool = False
    typical_period_s: float | None = None
    period_min_s: float | None = None
    period_max_s: float | None = None
    inrush_expected: bool = False
    away_allowed: bool = True
    night_boost: bool = False
    morning_boost: bool = False
    multi_stage: bool = False
    slow_ramp: bool = False
    notes: str = ""
    typical_pf: float | None = None

    @property
    def power_geomean(self) -> float:
        return (max(1.0, self.power_min_w) * max(1.0, self.power_max_w)) ** 0.5

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppliancePrior | None:
        return _from_dict(cls, data)


@dataclass
class LearnedCluster:
    """A recurring cluster of load cycles (or a labeled virtual appliance)."""

    cluster_id: str
    name: str
    category: str
    phase: str
    mean_w: float
    std_w: float
    mean_var: float = 0.0
    mean_pf: float = 0.85
    mean_duration_s: float = 0.0
    typical_period_s: float | None = None
    count: int = 0
    confirmed: bool = False
    track_energy: bool = False
    linked_entity_id: str | None = None
    # Streaming statistics (log-space Welford) used by the online clusterer.
    log_w_mean: float = 0.0
    log_w_m2: float = 0.0
    log_pf_mean: float = 0.0
    log_pf_m2: float = 0.0
    log_duration_mean: float = 0.0
    log_duration_m2: float = 0.0
    m2_w: float = 0.0
    m2_pf: float = 0.0
    m2_duration: float = 0.0
    period_std_s: float = 0.0
    period_m2_s: float = 0.0
    period_count: int = 0
    last_cycle_ts: float | None = None
    created_ts: float | None = None
    last_updated_ts: float | None = None
    dismissed: bool = False
    suggested_category: str = ""
    phases: list[str] = field(default_factory=list)
    negative_feedback: int = 0

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LearnedCluster | None:
        return _from_dict(cls, data)


@dataclass
class SensorPowerModel:
    """Learned electrical footprint of a non-power entity/state."""

    entity_id: str
    domain: str
    sensor_kind: str
    phase: str | None = None
    state_watts_map: dict[str, float] = field(default_factory=dict)
    brightness_slope_w: float = 0.0
    sample_count: int = 0
    confidence: float = 0.0
    correlation_score: float = 0.0
    promoted: bool = False
    name: str = ""
    off_count: int = 0
    off_symmetry: float = 0.0
    state_samples: dict[str, list[float]] = field(default_factory=dict)
    state_phases: dict[str, dict[str, float]] = field(default_factory=dict)
    observation_values: list[float] = field(default_factory=list)
    observation_watts: list[float] = field(default_factory=list)
    numeric_slope_w: float = 0.0
    numeric_intercept_w: float = 0.0
    total_transitions: int = 0
    matched_transitions: int = 0
    last_updated_ts: float | None = None
    dismissed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SensorPowerModel | None:
        return _from_dict(cls, data)


@dataclass
class ActiveLoad:
    """An inferred load active right now."""

    load_id: str
    name: str
    source: str
    phase: str
    estimated_w: float
    confidence: float
    started_ts: float
    reasons: list[str] = field(default_factory=list)
    cluster_id: str | None = None
    entity_id: str | None = None
    edge_id: str | None = None
    virtual_key: str | None = None
    category: str = ""
    phases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ActiveLoad | None:
        return _from_dict(cls, data)


@dataclass
class ContextCue:
    """A time-limited contextual evidence cue emitted by a specialized sensor."""

    ts: float
    entity_id: str
    cue_type: str
    area: str = ""
    magnitude: float = 0.0
    ttl_s: float = 300.0
    label: str = ""

    @property
    def expires_ts(self) -> float:
        return self.ts + self.ttl_s

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ContextCue | None:
        return _from_dict(cls, data)


@dataclass
class ApplianceGuess:
    """One ranked explanation for an edge/cycle."""

    name: str
    confidence: float
    source: str
    phase: str
    reasons: list[str] = field(default_factory=list)
    cluster_id: str | None = None
    entity_id: str | None = None
    prior_id: str | None = None
    estimated_w: float = 0.0
    category: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ApplianceGuess | None:
        return _from_dict(cls, data)


@dataclass
class PowerSpyEvent:
    """A timeline event emitted for detections and user feedback."""

    id: str
    ts: float
    event_type: str
    phase: str = "total"
    delta_w: float = 0.0
    name: str = ""
    confidence: float = 0.0
    reasons: list[str] = field(default_factory=list)
    top_guesses: list[dict[str, Any]] = field(default_factory=list)
    cluster_id: str | None = None
    linked_entity_id: str | None = None
    attribution: str = "unexplained"
    pf: float | None = None
    inrush_ratio: float = 1.0
    feedback: dict[str, Any] | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    detected_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PowerSpyEvent | None:
        return _from_dict(cls, data)


@dataclass
class DisaggregationSnapshot:
    """Live state snapshot consumed by HA sensors, WebSocket API and frontend."""

    ts: float
    total_w: float = 0.0
    submetered_w: float = 0.0
    inferred_w: float = 0.0
    guessed_w: float = 0.0
    unexplained_w: float = 0.0
    residual_w: float = 0.0
    per_phase: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_loads: list[dict[str, Any]] = field(default_factory=list)
    active_cues: list[dict[str, Any]] = field(default_factory=list)
    last_event: dict[str, Any] | None = None
    occupancy_mode: str = "unknown"
    percent_explained: float = 0.0
    virtual_meters: dict[str, dict[str, Any]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DisaggregationSnapshot | None:
        return _from_dict(cls, data)


def serialize(value: Any) -> Any:
    """Public helper for engine persistence."""
    return _clean(value)


__all__ = [
    "ActiveLoad",
    "ApplianceGuess",
    "AppliancePrior",
    "ContextCue",
    "DisaggregationSnapshot",
    "LearnedCluster",
    "LoadCycle",
    "PhaseId",
    "PhaseReading",
    "PowerEdge",
    "PowerSpyEvent",
    "SensorPowerModel",
    "serialize",
]
