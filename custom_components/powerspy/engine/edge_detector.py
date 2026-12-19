"""Adaptive electrical step/edge detector with settling-plateau merging."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from .electrical import normalize_phase
from .models import PowerEdge


@dataclass
class EdgeDetectorConfig:
    min_step_w: float = 25.0
    baseline_window: int = 12
    baseline_window_s: float = 60.0
    noise_sigma_multiplier: float = 4.5
    min_noise_w: float = 1.0
    settling_window_s: float = 18.0
    max_settling_s: float = 60.0
    min_plateau_samples: int = 2
    plateau_noise_multiplier: float = 3.0
    sigma_ema_alpha: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EdgeDetectorConfig:
        if not data:
            return cls()
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


@dataclass
class _PendingEvent:
    start_ts: float
    pre_w: float
    pre_q: float | None
    pre_pf: float | None
    samples: list[list[float | None]] = field(default_factory=list)
    peak_delta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _PendingEvent:
        return cls(
            start_ts=float(data["start_ts"]),
            pre_w=float(data["pre_w"]),
            pre_q=data.get("pre_q"),
            pre_pf=data.get("pre_pf"),
            samples=[list(s) for s in data.get("samples", [])],
            peak_delta=float(data.get("peak_delta", 0.0)),
        )


@dataclass
class _PhaseState:
    history: deque[list[float | None]] = field(
        default_factory=lambda: deque(maxlen=64)
    )
    pending: _PendingEvent | None = None
    sigma_ema: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "history": [list(s) for s in self.history],
            "pending": self.pending.to_dict() if self.pending else None,
            "sigma_ema": float(self.sigma_ema),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _PhaseState:
        state = cls()
        state.history = deque(
            [list(s) for s in data.get("history", [])], maxlen=64
        )
        pending = data.get("pending")
        state.pending = _PendingEvent.from_dict(pending) if pending else None
        state.sigma_ema = float(data.get("sigma_ema", 0.0) or 0.0)
        return state


class EdgeDetector:
    """Per-phase adaptive step-change detector.

    The detector maintains a rolling robust baseline (median + MAD noise floor),
    waits for a settling plateau after an initial jump (capturing inrush peaks
    and slow inverter ramps as a single edge), and emits synchronized
    ``PowerEdge`` records with delta reactive power and edge-level PF.
    """

    def __init__(
        self,
        config: EdgeDetectorConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(config, dict):
            config = EdgeDetectorConfig.from_dict({**config, **kwargs})
        elif config is not None and kwargs:
            config = EdgeDetectorConfig.from_dict({**asdict(config), **kwargs})
        elif config is None and kwargs:
            config = EdgeDetectorConfig.from_dict(kwargs)
        self.config = config or EdgeDetectorConfig()
        self._phases: dict[str, _PhaseState] = {}
        self._edge_counter = 0

    # ------------------------------------------------------------------ helpers
    def _phase(self, phase: str) -> _PhaseState:
        canonical = normalize_phase(phase)
        state = self._phases.get(canonical)
        if state is None:
            state = _PhaseState()
            state.history = deque(maxlen=max(64, self.config.baseline_window * 4))
            self._phases[canonical] = state
        return state

    def _window_samples(self, state: _PhaseState) -> list[list[float | None]]:
        """Select a time- and sample-bounded window from recent stable history."""
        if not state.history:
            return []
        all_samples = list(state.history)
        if self.config.baseline_window_s > 0 and len(all_samples) > self.config.baseline_window:
            latest_ts = float(all_samples[-1][0] or 0.0)
            cutoff = latest_ts - self.config.baseline_window_s
            in_window = [s for s in all_samples if float(s[0] or 0.0) >= cutoff]
            if len(in_window) >= self.config.baseline_window:
                return in_window
        return all_samples[-self.config.baseline_window :]

    def _baseline(self, state: _PhaseState) -> tuple[float, float]:
        """Return (median baseline W, robust noise sigma W) from stable history."""
        window = self._window_samples(state)
        ws = [float(s[1]) for s in window if s[1] is not None]
        if not ws:
            return 0.0, state.sigma_ema
        base = _median(ws)
        deviations = [abs(w - base) for w in ws]
        mad = _median(deviations)
        robust_sigma = 1.4826 * mad
        if len(ws) >= 2:
            try:
                stdev = statistics.pstdev(ws)
            except statistics.StatisticsError:
                stdev = 0.0
            robust_sigma = max(robust_sigma, 0.5 * stdev)
        # Preserve smoothed noise floor right after an edge when history only
        # holds a short freshly seeded plateau.
        if len(ws) < max(4, self.config.baseline_window // 2) and state.sigma_ema > 0:
            robust_sigma = max(robust_sigma, state.sigma_ema)
        return base, robust_sigma

    def _update_sigma_ema(self, state: _PhaseState, sigma: float) -> None:
        if not math.isfinite(sigma) or sigma < 0:
            return
        alpha = max(0.05, min(1.0, float(self.config.sigma_ema_alpha)))
        if state.sigma_ema <= 0:
            state.sigma_ema = sigma
        else:
            state.sigma_ema = (1.0 - alpha) * state.sigma_ema + alpha * sigma

    def _threshold(self, sigma: float) -> float:
        return max(
            self.config.min_step_w,
            self.config.noise_sigma_multiplier * max(sigma, self.config.min_noise_w),
        )

    @staticmethod
    def _median_optional(values: list[float]) -> float | None:
        return _median(values) if values else None

    def _plateau_suffix(
        self, samples: list[list[float | None]], tolerance: float, max_len: int = 5
    ) -> list[list[float | None]]:
        if not samples:
            return []
        last_w = float(samples[-1][1])
        suffix: list[list[float | None]] = []
        for sample in reversed(samples[-max_len:]):
            if abs(float(sample[1]) - last_w) <= tolerance:
                suffix.append(sample)
            else:
                break
        suffix.reverse()
        if len(suffix) < 2 and len(samples) >= 2:
            return samples[-2:]
        return suffix or samples[-1:]

    def _is_stable(self, samples: list[list[float | None]], sigma: float) -> bool:
        needed = max(2, self.config.min_plateau_samples)
        if len(samples) < needed:
            return False
        tail = samples[-needed:]
        ws = [float(s[1]) for s in tail]
        span = max(ws) - min(ws)
        tolerance = max(
            self.config.min_step_w * 0.35,
            self.config.plateau_noise_multiplier * max(sigma, self.config.min_noise_w),
        )
        return span <= tolerance

    def _seed_history(
        self, state: _PhaseState, sample_subset: list[list[float | None]], post_w: float, sigma: float
    ) -> None:
        tolerance = max(
            self.config.min_step_w * 0.5,
            self.config.plateau_noise_multiplier * max(sigma, self.config.min_noise_w),
        )
        seed = [
            list(s) for s in sample_subset if abs(float(s[1]) - post_w) <= tolerance
        ]
        if not seed:
            seed = sample_subset[-2:] if len(sample_subset) >= 2 else sample_subset[-1:]
        state.history.clear()
        max_len = state.history.maxlen or max(32, self.config.baseline_window * 2)
        for sample in seed[-max_len:]:
            state.history.append(list(sample))

    def _finalize(
        self, phase: str, state: _PhaseState, pending: _PendingEvent, detected_ts: float
    ) -> PowerEdge | None:
        cfg = self.config
        _, sigma = self._baseline(state) if state.history else (pending.pre_w, 0.0)
        samples = pending.samples
        if not samples:
            state.pending = None
            return None

        # Compute final plateau from the tail of the candidate event. Allow
        # the tolerance to scale with observed movement so a ramp settles cleanly.
        last_w = float(samples[-1][1])
        rough_delta = abs(last_w - pending.pre_w)
        plateau_tol = max(
            cfg.min_step_w * 0.25,
            cfg.plateau_noise_multiplier * max(sigma, cfg.min_noise_w),
            rough_delta * 0.08,
        )
        plateau = self._plateau_suffix(samples, plateau_tol, max_len=5)
        post_w = _median([float(s[1]) for s in plateau])
        steady_delta = post_w - pending.pre_w

        q_values = [float(s[2]) for s in plateau if s[2] is not None]
        post_q = self._median_optional(q_values)
        pf_values = [float(s[3]) for s in plateau if s[3] is not None]
        post_pf = self._median_optional(pf_values)

        # Reset state for next event even if this candidate is discarded.
        self._update_sigma_ema(state, sigma)
        self._seed_history(state, plateau, post_w, sigma)
        state.pending = None

        if abs(steady_delta) < cfg.min_step_w:
            return None

        delta_q: float | None = None
        if pending.pre_q is not None and post_q is not None:
            delta_q = post_q - pending.pre_q

        if delta_q is not None and math.hypot(steady_delta, delta_q) > 1e-9:
            edge_pf: float | None = abs(steady_delta) / math.hypot(steady_delta, delta_q)
        elif post_pf is not None:
            edge_pf = post_pf
        elif pending.pre_pf is not None:
            edge_pf = pending.pre_pf
        else:
            edge_pf = None

        # Rise time: first sample reaching within 10% of the final plateau.
        band = max(cfg.min_step_w * 0.1, abs(steady_delta) * 0.1)
        rise_ts = pending.start_ts
        for sample in samples:
            if abs(float(sample[1]) - post_w) <= band:
                rise_ts = float(sample[0])
                break
        else:
            rise_ts = float(samples[-1][0])
        rise_time = max(0.0, rise_ts - pending.start_ts)

        peak_delta = max(pending.peak_delta, abs(steady_delta))
        inrush_ratio = max(1.0, peak_delta / max(abs(steady_delta), 1e-6))

        self._edge_counter += 1
        edge_id = f"e{self._edge_counter:06d}"
        return PowerEdge(
            id=edge_id,
            ts=pending.start_ts,
            phase=phase,
            delta_w=steady_delta,
            delta_var=delta_q if delta_q is not None else 0.0,
            pf=edge_pf,
            inrush_ratio=round(inrush_ratio, 4),
            rise_time_s=round(rise_time, 3),
            pre_w=pending.pre_w,
            post_w=post_w,
            attribution="unexplained",
            detected_ts=detected_ts,
        )

    # ----------------------------------------------------------------- public API
    def add_sample(
        self,
        phase: str,
        ts: float,
        active_w: float,
        reactive_var: float | None = None,
        power_factor: float | None = None,
    ) -> list[PowerEdge]:
        """Feed one normalized sample; returns any settled edges emitted."""
        phase = normalize_phase(phase)
        if active_w is None or not math.isfinite(float(active_w)):
            return []
        w = float(active_w)
        ts = float(ts)
        q = float(reactive_var) if reactive_var is not None else None
        pf = float(power_factor) if power_factor is not None else None
        sample: list[float | None] = [ts, w, q, pf]

        state = self._phase(phase)
        emitted: list[PowerEdge] = []

        if state.pending is None:
            # Need at least two stabilized readings before trusting a baseline
            # (avoids a spurious startup edge from a single zero sample).
            if len(state.history) < 2:
                state.history.append(sample)
                return emitted

            base_w, sigma = self._baseline(state)
            threshold = self._threshold(sigma)
            if abs(w - base_w) > threshold:
                qs = [float(s[2]) for s in state.history if s[2] is not None]
                pfs = [float(s[3]) for s in state.history if s[3] is not None]
                pending = _PendingEvent(
                    start_ts=ts,
                    pre_w=base_w,
                    pre_q=self._median_optional(qs),
                    pre_pf=self._median_optional(pfs),
                    samples=[sample],
                    peak_delta=abs(w - base_w),
                )
                state.pending = pending
            else:
                state.history.append(sample)
                if len(state.history) >= max(4, self.config.baseline_window // 2):
                    self._update_sigma_ema(state, sigma)
            return emitted

        # Currently settling a candidate event.
        pending = state.pending
        pending.samples.append(sample)
        pending.peak_delta = max(pending.peak_delta, abs(w - pending.pre_w))
        elapsed = ts - pending.start_ts
        if elapsed < 0:
            return emitted

        _, sigma = self._baseline(state) if state.history else (pending.pre_w, 0.0)
        stable = self._is_stable(pending.samples, sigma)
        if (elapsed >= self.config.settling_window_s and stable) or (
            elapsed >= self.config.max_settling_s
        ):
            edge = self._finalize(phase, state, pending, detected_ts=ts)
            if edge is not None:
                emitted.append(edge)
        return emitted

    def tick(self, now_ts: float) -> list[PowerEdge]:
        """Finalize stale candidates whose settling window has elapsed."""
        emitted: list[PowerEdge] = []
        for phase, state in self._phases.items():
            pending = state.pending
            if pending is None:
                continue
            elapsed = float(now_ts) - pending.start_ts
            if elapsed < self.config.settling_window_s:
                continue
            _, sigma = self._baseline(state) if state.history else (pending.pre_w, 0.0)
            stable = self._is_stable(pending.samples, sigma)
            enough_samples = len(pending.samples) >= max(
                2, self.config.min_plateau_samples
            )
            if (stable and enough_samples) or elapsed >= self.config.max_settling_s:
                edge = self._finalize(phase, state, pending, detected_ts=float(now_ts))
                if edge is not None:
                    emitted.append(edge)
        return emitted

    def flush(self, now_ts: float | None = None) -> list[PowerEdge]:
        """Force-finalize all pending events (used at end of offline replay)."""
        edge_ts = float(now_ts) if now_ts is not None else None
        emitted: list[PowerEdge] = []
        for phase, state in list(self._phases.items()):
            pending = state.pending
            if pending is None:
                continue
            detected = edge_ts if edge_ts is not None else (
                float(pending.samples[-1][0]) if pending.samples else pending.start_ts
            )
            edge = self._finalize(phase, state, pending, detected_ts=detected)
            if edge is not None:
                emitted.append(edge)
        return emitted

    def reset_phase(self, phase: str) -> None:
        self._phases.pop(normalize_phase(phase), None)

    def baseline_w(self, phase: str) -> float | None:
        state = self._phases.get(normalize_phase(phase))
        if not state or not state.history:
            return None
        return self._baseline(state)[0]

    def has_pending(self, phase: str | None = None) -> bool:
        if phase is not None:
            state = self._phases.get(normalize_phase(phase))
            return bool(state and state.pending)
        return any(state.pending for state in self._phases.values())

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "edge_counter": self._edge_counter,
            "phases": {p: state.to_dict() for p, state in self._phases.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EdgeDetector:
        if not data:
            return cls()
        detector = cls(EdgeDetectorConfig.from_dict(data.get("config")))
        detector._edge_counter = int(data.get("edge_counter", 0))
        maxlen = max(64, detector.config.baseline_window * 4)
        for phase, phase_data in (data.get("phases") or {}).items():
            state = _PhaseState.from_dict(phase_data)
            state.history = deque(list(state.history), maxlen=maxlen)
            detector._phases[phase] = state
        return detector


__all__ = ["EdgeDetector", "EdgeDetectorConfig"]
