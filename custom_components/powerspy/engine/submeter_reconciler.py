"""Sub-meter reconciliation: phase discovery, jitter matching and residual power."""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from .electrical import normalize_phase, phase_components
from .models import PowerEdge


@dataclass
class ReconcilerConfig:
    min_change_w: float = 20.0
    correlation_window_s: float = 25.0
    reconcile_before_s: float = 15.0
    reconcile_after_s: float = 25.0
    tolerance_abs_w: float = 15.0
    tolerance_frac: float = 0.15
    residual_hold_s: float = 25.0
    residual_tolerance_w: float = 15.0
    phase_lock_confidence: float = 0.65
    history_size: int = 300

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ReconcilerConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class SubmeterChange:
    id: str
    submeter_id: str
    ts: float
    delta_w: float
    matched_edge_id: str | None = None
    phase_correlated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubmeterChange:
        return cls(
            id=data["id"],
            submeter_id=data["submeter_id"],
            ts=float(data["ts"]),
            delta_w=float(data["delta_w"]),
            matched_edge_id=data.get("matched_edge_id"),
            phase_correlated=bool(data.get("phase_correlated", False)),
        )


@dataclass
class _PhaseDelta:
    ts: float
    phase: str
    delta_w: float
    correlated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _PhaseDelta:
        return cls(
            ts=float(data["ts"]),
            phase=str(data["phase"]),
            delta_w=float(data["delta_w"]),
            correlated=bool(data.get("correlated", False)),
        )


@dataclass
class SubmeterState:
    submeter_id: str
    power_w: float = 0.0
    last_ts: float | None = None
    last_delta_w: float = 0.0
    phase: str | None = None
    phase_confidence: float = 0.0
    phase_scores: dict[str, float] = field(default_factory=dict)
    pinned_phase: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubmeterState:
        return cls(
            submeter_id=data["submeter_id"],
            power_w=float(data.get("power_w", 0.0)),
            last_ts=data.get("last_ts"),
            last_delta_w=float(data.get("last_delta_w", 0.0)),
            phase=data.get("phase"),
            phase_confidence=float(data.get("phase_confidence", 0.0)),
            phase_scores={k: float(v) for k, v in (data.get("phase_scores") or {}).items()},
            pinned_phase=data.get("pinned_phase"),
        )


class SubmeterReconciler:
    """Tracks sub-meters (smart plugs / circuit meters) alongside aggregate phases."""

    def __init__(
        self,
        config: ReconcilerConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(config, dict):
            config = ReconcilerConfig.from_dict({**config, **kwargs})
        elif config is not None and kwargs:
            config = ReconcilerConfig.from_dict({**asdict(config), **kwargs})
        elif config is None and kwargs:
            config = ReconcilerConfig.from_dict(kwargs)
        self.config = config or ReconcilerConfig()
        self._submeters: dict[str, SubmeterState] = {}
        self._changes: deque[SubmeterChange] = deque(
            maxlen=max(50, self.config.history_size)
        )
        self._phase_deltas: deque[_PhaseDelta] = deque(
            maxlen=max(50, self.config.history_size)
        )
        self._counter = 0
        self._aggregate: dict[str, float] = {}
        self._aggregate_ts: dict[str, float] = {}
        self._pending_edges: dict[str, PowerEdge] = {}
        self._edge_order: deque[str] = deque(maxlen=max(50, self.config.history_size))
        self._stable_residual: dict[str, float] = {}
        self._hold_started: dict[str, float] = {}
        self._last_residual_ts: dict[str, float] = {}
        self._attributed_edge_ids: deque[str] = deque(maxlen=300)

    # ------------------------------------------------------------------ sub-meter input
    def ingest_submeter(self, ts: float, submeter_id: str, active_w: float) -> list[PowerEdge]:
        """Feed a normalized sub-meter power reading in watts.

        Returns any previously emitted unexplained edges that are now
        retroactively re-attributed thanks to this reading.
        """
        ts = float(ts)
        w = float(active_w)
        if not math.isfinite(w):
            return []

        state = self._submeters.get(submeter_id)
        if state is None:
            state = SubmeterState(submeter_id=submeter_id, power_w=w, last_ts=ts)
            self._submeters[submeter_id] = state
            return []

        previous_ts = state.last_ts
        delta = w - state.power_w
        state.power_w = w
        state.last_ts = ts if previous_ts is None or ts >= previous_ts else previous_ts

        if abs(delta) >= self.config.min_change_w:
            self._counter += 1
            change = SubmeterChange(
                id=f"sc{self._counter:06d}",
                submeter_id=submeter_id,
                ts=ts,
                delta_w=delta,
            )
            self._changes.append(change)
            state.last_delta_w = delta
            self._correlate_changes()
            return self._reconcile_pending_edges(now_ts=ts)

        return self._reconcile_pending_edges(now_ts=ts)

    def ingest_submeter_reading(
        self, ts: float, submeter_id: str, active_w: float, unit: str = "W"
    ) -> list[PowerEdge]:
        """Convenience wrapper that normalizes units before ingesting."""
        from .electrical import convert_power

        converted = convert_power(active_w, unit)
        if converted is None:
            return []
        return self.ingest_submeter(ts, submeter_id, converted)

    def observe_phase_delta(self, ts: float, phase: str, delta_w: float) -> None:
        """Feed an aggregate/phase change for online sub-meter phase discovery."""
        delta = float(delta_w)
        if abs(delta) < self.config.min_change_w:
            return
        self._phase_deltas.append(
            _PhaseDelta(ts=float(ts), phase=normalize_phase(phase), delta_w=delta)
        )
        self._correlate_changes()

    def _correlate_changes(self) -> None:
        """Match un-correlated sub-meter changes to nearby phase deltas."""
        for change in self._changes:
            if change.phase_correlated:
                continue
            best: tuple[float, _PhaseDelta] | None = None
            for pd in self._phase_deltas:
                if pd.correlated:
                    continue
                if pd.phase not in ("a", "b", "c"):
                    continue
                dt = pd.ts - change.ts
                if abs(dt) > self.config.correlation_window_s:
                    continue
                if (pd.delta_w > 0) != (change.delta_w > 0):
                    continue
                tolerance = max(
                    self.config.tolerance_abs_w,
                    0.25 * max(abs(change.delta_w), abs(pd.delta_w)),
                )
                diff = abs(abs(change.delta_w) - abs(pd.delta_w))
                if diff > tolerance:
                    continue
                time_score = max(0.0, 1.0 - abs(dt) / self.config.correlation_window_s)
                mag_score = max(0.0, 1.0 - diff / tolerance)
                # Keep a meaningful floor for jittered polling inside the window:
                # an exact magnitude match at 20 s lag (of a 25 s window) still
                # scores ~0.52, while a perfect zero-lag match scores 1.0.
                score = 0.4 + 0.6 * time_score * (0.5 + 0.5 * mag_score)
                if best is None or score > best[0]:
                    best = (score, pd)
            if best is None:
                continue
            score, pd = best
            pd.correlated = True
            change.phase_correlated = True
            state = self._submeters.get(change.submeter_id)
            if state is None:
                continue
            state.phase_scores[pd.phase] = state.phase_scores.get(pd.phase, 0.0) + score
            self._update_phase_estimate(state)

    def pin_phase(self, submeter_id: str, phase: str | None) -> SubmeterState:
        """Manually pin (or unpin) a sub-meter to an electrical phase."""
        state = self._submeters.get(submeter_id)
        if state is None:
            state = SubmeterState(submeter_id=submeter_id)
            self._submeters[submeter_id] = state
        if phase is None or str(phase).strip() == "":
            state.pinned_phase = None
            self._update_phase_estimate(state)
        else:
            canonical = normalize_phase(phase)
            state.pinned_phase = canonical
            state.phase = canonical
            state.phase_confidence = 1.0
        return state

    @staticmethod
    def _update_phase_estimate(state: SubmeterState) -> None:
        if state.pinned_phase:
            state.phase = state.pinned_phase
            state.phase_confidence = 1.0
            return
        if not state.phase_scores:
            return
        best_phase = max(state.phase_scores, key=state.phase_scores.get)
        best = state.phase_scores[best_phase]
        total = sum(max(0.0, v) for v in state.phase_scores.values())
        if total <= 0:
            return
        share = best / total
        confidence = share * (1.0 - math.exp(-total / 1.8))
        state.phase = best_phase
        state.phase_confidence = round(min(1.0, max(0.0, confidence)), 4)

    # --------------------------------------------------------------- edge attribution
    def attribute_edge(self, edge: PowerEdge) -> bool:
        """Try to attribute an edge to matching sub-meter changes.

        If no matching change is present yet the edge is retained so a lagging
        sub-meter can re-attribute it later. Returns True when matched now.
        """
        if self._match_edge(edge):
            edge.attribution = f"submeter:{','.join(edge.matched_submeters)}"
            if edge.id not in self._attributed_edge_ids:
                self._attributed_edge_ids.append(edge.id)
            return True

        self._pending_edges[edge.id] = edge
        if edge.id not in self._edge_order:
            self._edge_order.append(edge.id)
        # Drop anything too old to be re-attributed.
        cutoff = edge.ts - max(
            self.config.reconcile_before_s, self.config.reconcile_after_s
        )
        while self._edge_order and self._edge_order[0] not in self._pending_edges:
            self._edge_order.popleft()
        for edge_id in list(self._pending_edges):
            pending = self._pending_edges[edge_id]
            if pending.ts < cutoff:
                self._pending_edges.pop(edge_id, None)
        return False

    def _phase_compatible(self, submeter_id: str, edge_phase: str) -> bool:
        edge_p = normalize_phase(edge_phase)
        if edge_p == "total":
            return True
        state = self._submeters.get(submeter_id)
        if state is None or not state.phase:
            return True
        sub_p = normalize_phase(state.phase)
        if sub_p == "total":
            return True
        # Respect pinned phases and high-confidence learned phases.
        locked = bool(state.pinned_phase) or (
            state.phase_confidence >= self.config.phase_lock_confidence
        )
        if not locked:
            return True
        edge_parts = set(phase_components(edge_p))
        sub_parts = set(phase_components(sub_p))
        if edge_parts and sub_parts:
            return bool(edge_parts & sub_parts)
        return sub_p == edge_p

    def _candidate_changes_for(self, edge: PowerEdge) -> list[SubmeterChange]:
        candidates = []
        for change in self._changes:
            if change.matched_edge_id is not None:
                continue
            dt = change.ts - edge.ts
            if dt < -self.config.reconcile_before_s:
                continue
            if dt > self.config.reconcile_after_s:
                continue
            if (change.delta_w > 0) != (edge.delta_w > 0):
                continue
            if not self._phase_compatible(change.submeter_id, edge.phase):
                continue
            candidates.append(change)
        candidates.sort(key=lambda c: (abs(c.ts - edge.ts), abs(abs(c.delta_w) - abs(edge.delta_w))))
        return candidates

    def _match_edge(self, edge: PowerEdge) -> bool:
        tolerance = max(
            self.config.tolerance_abs_w,
            self.config.tolerance_frac * abs(edge.delta_w),
        )
        candidates = self._candidate_changes_for(edge)
        if not candidates:
            return False

        # 1. Single sub-meter change match first (closest in time/amount).
        for change in candidates:
            if abs(abs(change.delta_w) - abs(edge.delta_w)) <= tolerance:
                change.matched_edge_id = edge.id
                edge.matched_submeters = [change.submeter_id]
                return True

        # 2. Same sub-meter ramping in multiple steps within the window.
        by_submeter: dict[str, list[SubmeterChange]] = {}
        for change in candidates:
            by_submeter.setdefault(change.submeter_id, []).append(change)
        for sub_id, group in by_submeter.items():
            if len(group) < 2:
                continue
            total = sum(c.delta_w for c in group)
            if (total > 0) == (edge.delta_w > 0) and abs(abs(total) - abs(edge.delta_w)) <= tolerance:
                for c in group:
                    c.matched_edge_id = edge.id
                edge.matched_submeters = [sub_id]
                return True

        # 3. Multiple sub-meters switching together (subset-sum up to 3).
        # Collapse ramp steps per sub-meter so each sub-meter contributes one unit.
        units: list[tuple[str, float, list[SubmeterChange], float]] = []
        for sub_id, group in by_submeter.items():
            total_w = sum(c.delta_w for c in group)
            min_dt = min(abs(c.ts - edge.ts) for c in group)
            units.append((sub_id, total_w, group, min_dt))
        units.sort(key=lambda item: item[3])
        top_units = units[:6]
        if len(top_units) >= 2:
            best_combo: tuple[float, list[tuple[str, float, list[SubmeterChange], float]]] | None = None
            for size in (2, 3):
                if len(top_units) < size:
                    break
                for combo in itertools.combinations(top_units, size):
                    total = sum(item[1] for item in combo)
                    if (total > 0) != (edge.delta_w > 0):
                        continue
                    err = abs(abs(total) - abs(edge.delta_w))
                    if err <= tolerance:
                        if best_combo is None or err < best_combo[0]:
                            best_combo = (err, list(combo))
            if best_combo is not None:
                chosen_ids: list[str] = []
                for sub_id, _w, group, _dt in best_combo[1]:
                    for c in group:
                        c.matched_edge_id = edge.id
                    chosen_ids.append(sub_id)
                edge.matched_submeters = chosen_ids
                return True
        return False

    def _reconcile_pending_edges(self, now_ts: float | None = None) -> list[PowerEdge]:
        matched_edges: list[PowerEdge] = []
        now = float(now_ts) if now_ts is not None else None
        for edge_id in list(self._pending_edges):
            edge = self._pending_edges[edge_id]
            if self._match_edge(edge):
                self._pending_edges.pop(edge_id, None)
                edge.attribution = f"submeter:{','.join(edge.matched_submeters)}"
                self._attributed_edge_ids.append(edge.id)
                matched_edges.append(edge)
            elif now is not None and edge.ts < now - max(
                self.config.reconcile_before_s, self.config.reconcile_after_s
            ):
                # Keep pending edges only for the re-attribution window.
                self._pending_edges.pop(edge_id, None)
        return matched_edges

    def reconcile_recent_edges(self, now_ts: float | None = None) -> list[PowerEdge]:
        """Public hook for periodic reconciliation of lagging sub-meters."""
        return self._reconcile_pending_edges(now_ts)

    def pending_edge_ids(self) -> list[str]:
        return list(self._pending_edges)

    # ----------------------------------------------------------------- residual power
    def update_aggregate(self, ts: float, phase: str, active_w: float) -> None:
        phase = normalize_phase(phase)
        if not math.isfinite(float(active_w)):
            return
        self._aggregate[phase] = float(active_w)
        self._aggregate_ts[phase] = float(ts)

    def submetered_power(self, phase: str | None = None) -> float:
        if phase is None or normalize_phase(phase) == "total":
            return sum(state.power_w for state in self._submeters.values())
        phase = normalize_phase(phase)
        return sum(
            state.power_w
            for state in self._submeters.values()
            if state.phase == phase
        )

    def _raw_residual(self, phase: str) -> float:
        if phase == "total":
            if "total" in self._aggregate:
                aggregate = self._aggregate["total"]
            else:
                aggregate = sum(
                    self._aggregate.get(p, 0.0) for p in ("a", "b", "c")
                )
            return aggregate - self.submetered_power(None)
        aggregate = self._aggregate.get(phase, 0.0)
        return aggregate - self.submetered_power(phase)

    def _damped_residual(self, phase: str, now_ts: float | None = None) -> float:
        raw = self._raw_residual(phase)
        latest_ts = [
            t for t in self._aggregate_ts.values() if t is not None
        ]
        if not latest_ts and now_ts is None:
            return raw
        now = float(now_ts) if now_ts is not None else max(latest_ts)
        prev = self._stable_residual.get(phase)
        if prev is None:
            self._stable_residual[phase] = raw
            self._last_residual_ts[phase] = now
            return raw

        tolerance = max(
            self.config.residual_tolerance_w,
            0.03 * max(abs(prev), abs(raw)),
        )
        if abs(raw - prev) <= tolerance:
            self._stable_residual[phase] = raw
            self._last_residual_ts[phase] = now
            self._hold_started.pop(phase, None)
            return raw

        started = self._hold_started.get(phase)
        if started is None:
            self._hold_started[phase] = now
            return prev
        if now - started >= self.config.residual_hold_s:
            self._stable_residual[phase] = raw
            self._last_residual_ts[phase] = now
            self._hold_started.pop(phase, None)
            return raw
        return prev

    def residual_power(self, phase: str | None = None, now_ts: float | None = None) -> float:
        """Return spike-damped residual load (aggregate minus sub-meters)."""
        if phase is None:
            phase = "total"
        phase = normalize_phase(phase)
        if phase == "total":
            return self._damped_residual("total", now_ts)
        if phase in ("a", "b", "c") and phase in self._aggregate:
            return self._damped_residual(phase, now_ts)
        return 0.0

    def accept_residual_change(self, phase: str | None = None, now_ts: float | None = None) -> None:
        """Immediately accept a confirmed residual change (e.g. after edge/fusion).

        Damping only suppresses speculative spikes caused by staggered polling.
        Once an edge is confirmed as a real (un-metered or sensor-inferred) load
        change we release the hold so snapshots and energy stats update promptly.
        """
        phases = ["total"] if phase is None or normalize_phase(phase) == "total" else [
            "total",
            normalize_phase(phase),
        ]
        for target in phases:
            if target == "total" or target in self._aggregate:
                raw = self._raw_residual(target)
                self._stable_residual[target] = raw
                if now_ts is not None:
                    self._last_residual_ts[target] = float(now_ts)
                self._hold_started.pop(target, None)

    def latest_aggregate(self, phase: str = "total") -> float:
        phase = normalize_phase(phase)
        if phase == "total":
            if "total" in self._aggregate:
                return self._aggregate["total"]
            return sum(self._aggregate.get(p, 0.0) for p in ("a", "b", "c"))
        return self._aggregate.get(phase, 0.0)

    def phase_map(self) -> dict[str, dict[str, Any]]:
        return {
            sid: {
                "phase": state.phase,
                "confidence": state.phase_confidence,
                "scores": dict(state.phase_scores),
                "power_w": state.power_w,
                "last_ts": state.last_ts,
                "last_delta_w": state.last_delta_w,
                "pinned_phase": state.pinned_phase,
            }
            for sid, state in self._submeters.items()
        }

    def submeter_state(self, submeter_id: str) -> SubmeterState | None:
        return self._submeters.get(submeter_id)

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "submeters": {k: v.to_dict() for k, v in self._submeters.items()},
            "changes": [c.to_dict() for c in self._changes],
            "phase_deltas": [p.to_dict() for p in self._phase_deltas],
            "counter": self._counter,
            "aggregate": dict(self._aggregate),
            "aggregate_ts": dict(self._aggregate_ts),
            "pending_edges": {k: v.to_dict() for k, v in self._pending_edges.items()},
            "stable_residual": dict(self._stable_residual),
            "hold_started": dict(self._hold_started),
            "last_residual_ts": dict(self._last_residual_ts),
            "attributed_edge_ids": list(self._attributed_edge_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SubmeterReconciler:
        if not data:
            return cls()
        rec = cls(ReconcilerConfig.from_dict(data.get("config")))
        rec._submeters = {
            k: SubmeterState.from_dict(v)
            for k, v in (data.get("submeters") or {}).items()
        }
        rec._changes = deque(
            [SubmeterChange.from_dict(c) for c in data.get("changes", [])],
            maxlen=max(50, rec.config.history_size),
        )
        rec._phase_deltas = deque(
            [_PhaseDelta.from_dict(p) for p in data.get("phase_deltas", [])],
            maxlen=max(50, rec.config.history_size),
        )
        rec._counter = int(data.get("counter", 0))
        rec._aggregate = {str(k): float(v) for k, v in (data.get("aggregate") or {}).items()}
        rec._aggregate_ts = {
            str(k): float(v) for k, v in (data.get("aggregate_ts") or {}).items()
        }
        rec._pending_edges = {}
        for edge_id, edge_data in (data.get("pending_edges") or {}).items():
            edge = PowerEdge.from_dict(edge_data)
            if edge is not None:
                rec._pending_edges[edge_id] = edge
        rec._edge_order = deque(rec._pending_edges.keys(), maxlen=max(50, rec.config.history_size))
        rec._stable_residual = {
            str(k): float(v) for k, v in (data.get("stable_residual") or {}).items()
        }
        rec._hold_started = {
            str(k): float(v) for k, v in (data.get("hold_started") or {}).items()
        }
        rec._last_residual_ts = {
            str(k): float(v) for k, v in (data.get("last_residual_ts") or {}).items()
        }
        rec._attributed_edge_ids = deque(
            data.get("attributed_edge_ids", []), maxlen=300
        )
        return rec


__all__ = [
    "ReconcilerConfig",
    "SubmeterChange",
    "SubmeterReconciler",
    "SubmeterState",
]
