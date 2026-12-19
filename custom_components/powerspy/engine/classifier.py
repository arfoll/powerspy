"""Bayesian evidence fusion appliance classifier."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .catalog import all_priors
from .electrical import clamp, normalize_phase
from .models import (
    ActiveLoad,
    ApplianceGuess,
    AppliancePrior,
    ContextCue,
    LearnedCluster,
    LoadCycle,
    PowerEdge,
    SensorPowerModel,
)


def _local_hour(ts: float, tz_name: str | None = None) -> int:
    if tz_name:
        try:
            return datetime.fromtimestamp(float(ts), tz=ZoneInfo(tz_name)).hour
        except (ZoneInfoNotFoundError, ValueError, OSError):
            pass
    return datetime.fromtimestamp(float(ts)).hour


@dataclass
class ClassifierConfig:
    top_n: int = 3
    softmax_temperature: float = 0.9
    confirmed_cluster_prior: float = 4.2
    sensor_model_prior: float = 4.2
    unconfirmed_cluster_prior: float = 0.8
    unknown_log_score: float = 0.0
    cue_boost: float = 1.15
    cue_boost_cap: float = 2.6
    away_penalty: float = 4.0
    region: str = "eu_230v"
    tz_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ClassifierConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class _Candidate:
    name: str
    source: str
    score: float
    reasons: list[str]
    phase: str
    category: str = ""
    cluster_id: str | None = None
    entity_id: str | None = None
    prior_id: str | None = None
    estimated_w: float = 0.0


def _fmt_duration_range(min_s: float, max_s: float) -> str:
    if max_s <= 120:
        return f"{min_s:.0f}–{max_s:.0f} s"
    if max_s <= 7200:
        return f"{min_s / 60:.0f}–{max_s / 60:.0f} min"
    return f"{min_s / 3600:.1f}–{max_s / 3600:.1f} h"


def _safe_pf(pf: float | None) -> float:
    if pf is None or not math.isfinite(pf):
        return 0.85
    return clamp(abs(float(pf)), 0.05, 1.0)


class BayesianClassifier:
    """Ranks appliance hypotheses using electrical, learned, cue and context evidence."""

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self.config = config or ClassifierConfig()
        self._priors: list[AppliancePrior] = all_priors(self.config.region)
        self._prior_adjustments: dict[str, float] = {}

    def set_region(self, region: str) -> None:
        self.config.region = str(region or "eu_230v")
        self._priors = all_priors(self.config.region)

    def record_prior_feedback(self, prior_id: str, delta: float) -> None:
        """Apply bounded user feedback adjustment to a catalog prior."""
        if not prior_id:
            return
        current = self._prior_adjustments.get(prior_id, 0.0)
        self._prior_adjustments[prior_id] = round(clamp(current + float(delta), -2.5, 1.5), 4)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _power_reason(edge: PowerEdge, cycle: LoadCycle | None = None) -> str:
        watts = round(abs(edge.delta_w))
        pf = edge.pf
        parts = [f"+{watts} W"]
        if pf is not None:
            if pf >= 0.93:
                parts.append("resistive")
            elif pf <= 0.75:
                parts.append("inductive/motor")
            parts.append(f"(PF {pf:.2f})")
        if edge.inrush_ratio and edge.inrush_ratio >= 1.5:
            parts.append(f"inrush {edge.inrush_ratio:.1f}x")
        if cycle is not None and cycle.duration_s > 0:
            parts.append(f"{cycle.duration_s / 60:.1f} min cycle")
        return " ".join(parts)

    @staticmethod
    def _is_cluster_periodic(cluster: LearnedCluster) -> bool:
        if cluster.period_count < 2 or not cluster.typical_period_s:
            return False
        cv = cluster.period_std_s / max(cluster.typical_period_s, 1.0)
        return cv <= 0.35

    def _heat_pump_signature(
        self,
        edge: PowerEdge,
        cycle: LoadCycle | None,
        periodic_cluster: LearnedCluster | None,
    ) -> list[str]:
        """Collect electrical signs typical of a heat pump compressor/cycle."""
        signals: list[str] = []
        if edge.rise_time_s and edge.rise_time_s >= 8.0:
            signals.append("slow ramp")
        if edge.pf is not None and 0.55 <= abs(edge.pf) <= 0.97:
            signals.append("inductive PF")
        if cycle is not None and cycle.duration_s >= 900:
            signals.append("long run")
        if periodic_cluster is not None and self._is_cluster_periodic(periodic_cluster):
            period = periodic_cluster.typical_period_s or 0.0
            if 300.0 <= period <= 5400.0:
                signals.append("periodic cycling")
        if edge.inrush_ratio and edge.inrush_ratio >= 1.5:
            signals.append("compressor inrush")
        return signals

    def _cue_reasons(
        self, prior: AppliancePrior, cues: list[ContextCue], ref_ts: float
    ) -> tuple[float, list[str]]:
        boost = 0.0
        reasons: list[str] = []
        seen_types: dict[str, int] = {}
        for cue in cues:
            if cue.cue_type == "occupancy":
                continue
            age = max(0.0, ref_ts - cue.ts)
            if age > cue.ttl_s:
                continue
            area = cue.area.lower() if cue.area else ""
            type_match = cue.cue_type in prior.cues
            area_match = bool(area) and any(area == token or area in token for token in prior.cues)
            if not type_match and not area_match:
                continue
            # Avoid stacking many cues of the same type.
            if seen_types.get(cue.cue_type, 0) >= 2:
                continue
            seen_types[cue.cue_type] = seen_types.get(cue.cue_type, 0) + 1
            relevance = self.config.cue_boost if (type_match and (area_match or not area)) else (
                0.8 * self.config.cue_boost if type_match else 0.45 * self.config.cue_boost
            )
            boost += relevance
            label = cue.label or cue.cue_type.replace("_", " ")
            if area and area not in label.lower():
                label = f"{label} ({area.title()})"
            if age >= 1:
                label = f"{label}, {age:.0f}s ago"
            reasons.append(label)
        return min(boost, self.config.cue_boost_cap), reasons

    def _occupancy_score(
        self, prior: AppliancePrior, occupancy_mode: str, ref_ts: float
    ) -> tuple[float, list[str]]:
        score = 0.0
        reasons: list[str] = []
        if occupancy_mode == "away" and not prior.away_allowed:
            return -self.config.away_penalty, []
        if occupancy_mode == "away" and prior.away_allowed:
            score += 0.15
        hour = _local_hour(float(ref_ts), self.config.tz_name)
        if hour >= 23 or hour < 6:
            if prior.night_boost:
                score += 0.35
                reasons.append("Night/evening pattern")
        elif 5 <= hour < 11:
            if prior.morning_boost:
                score += 0.35
                reasons.append("Morning pattern")
        if occupancy_mode in ("home", "night", "guest") and "occupancy_home" in prior.cues:
            score += 0.1
        return score, reasons

    # ------------------------------------------------------------- candidate scoring
    def _candidate_confirmed_cluster(
        self, edge: PowerEdge, cluster: LearnedCluster, cycle: LoadCycle | None
    ) -> _Candidate | None:
        if cluster.dismissed or not cluster.confirmed:
            return None
        if normalize_phase(cluster.phase) != normalize_phase(edge.phase):
            return None
        w = max(abs(edge.delta_w), 1.0)
        dw = math.log(w / max(abs(cluster.mean_w), 1.0)) / 0.3
        if abs(dw) > 4.0:
            return None
        score = self.config.confirmed_cluster_prior - 0.5 * dw * dw
        reasons = [
            f"Confirmed cluster: {cluster.name}",
            self._power_reason(edge, cycle),
            f"Mean {cluster.mean_w:.0f} W ± {cluster.std_w:.0f} W",
            f"Phase {normalize_phase(edge.phase).upper()}",
        ]
        if edge.pf is not None:
            dpf = (edge.pf - cluster.mean_pf) / 0.18
            if abs(dpf) <= 2.5:
                score += 0.3 - 0.25 * abs(dpf)
            else:
                score -= 0.6
        if cycle is not None and cluster.mean_duration_s > 0:
            dd = math.log(max(cycle.duration_s, 1.0) / max(cluster.mean_duration_s, 1.0)) / 0.7
            score -= 0.25 * min(dd * dd, 4.0)
            if abs(dd) <= 0.6:
                reasons.append(f"Duration matches ~{cluster.mean_duration_s:.0f} s")
        if self._is_cluster_periodic(cluster):
            reasons.append(f"Periodic ~{cluster.typical_period_s / 60:.1f} min")
            score += 0.25
        if cluster.negative_feedback > 0:
            score -= min(2.0, 0.5 * cluster.negative_feedback)
        return _Candidate(
            name=cluster.name,
            source="confirmed_cluster",
            score=score,
            reasons=reasons,
            phase=normalize_phase(edge.phase),
            category=cluster.category,
            cluster_id=cluster.cluster_id,
            estimated_w=cluster.mean_w,
        )

    def _candidate_sensor_model(
        self, edge: PowerEdge, model: SensorPowerModel
    ) -> _Candidate | None:
        if model.dismissed or not model.state_watts_map:
            return None
        if model.confidence < 0.5:
            return None
        if model.phase and normalize_phase(model.phase) != normalize_phase(edge.phase):
            return None
        w = max(abs(edge.delta_w), 1.0)
        # Choose the state key nearest the observed edge (prefer "on").
        best_key: str | None = None
        best_watts = 0.0
        best_diff = math.inf
        for key, watts in model.state_watts_map.items():
            samples = model.state_samples.get(key, [])
            count = len(samples) if model.state_samples else model.sample_count
            if count < 3 or watts <= 0:
                continue
            ratio = abs(math.log(w / max(watts, 1.0)))
            if key == "on" and edge.delta_w > 0:
                ratio *= 0.8
            if ratio < best_diff:
                best_diff = ratio
                best_key = key
                best_watts = float(watts)
        if best_key is None:
            return None
        dw = math.log(w / max(best_watts, 1.0)) / 0.3
        if abs(dw) > 3.5:
            return None
        score = self.config.sensor_model_prior - 0.5 * dw * dw
        reasons = [
            f"Sensor model: {model.name or model.entity_id}",
            self._power_reason(edge),
            f"Learned ~{best_watts:.0f} W from {model.sample_count} transitions",
            f"Model confidence {model.confidence * 100:.0f}%",
            f"Phase {normalize_phase(edge.phase).upper()}",
        ]
        return _Candidate(
            name=model.name or model.entity_id,
            source="sensor_model",
            score=score,
            reasons=reasons,
            phase=normalize_phase(edge.phase),
            category="sensor",
            entity_id=model.entity_id,
            estimated_w=best_watts,
        )

    def _candidate_unconfirmed_cluster(
        self, edge: PowerEdge, cluster: LearnedCluster, cycle: LoadCycle | None
    ) -> _Candidate | None:
        if cluster.dismissed or cluster.confirmed:
            return None
        if normalize_phase(cluster.phase) != normalize_phase(edge.phase):
            return None
        w = max(abs(edge.delta_w), 1.0)
        dw = math.log(w / max(abs(cluster.mean_w), 1.0)) / 0.28
        if abs(dw) > 2.5:
            return None
        dpf = 0.0
        if edge.pf is not None:
            dpf = math.log(_safe_pf(edge.pf) / _safe_pf(cluster.mean_pf)) / 0.14
        dist = math.sqrt(dw * dw + dpf * dpf)
        score = self.config.unconfirmed_cluster_prior - 0.45 * dist * dist
        score += 0.15 * math.log1p(max(0, cluster.count - 1))
        reasons = [
            f"Recurring unknown load seen {cluster.count}x",
            self._power_reason(edge, cycle),
            f"~{cluster.mean_w:.0f} W on Phase {normalize_phase(cluster.phase).upper()}",
        ]
        if self._is_cluster_periodic(cluster):
            score += 0.25
            reasons.append(f"Periodic ~{cluster.typical_period_s / 60:.1f} min")
        if cluster.negative_feedback > 0:
            score -= min(2.0, 0.6 * cluster.negative_feedback)
        return _Candidate(
            name=cluster.name,
            source="unconfirmed_cluster",
            score=score,
            reasons=reasons,
            phase=normalize_phase(edge.phase),
            category=cluster.category or cluster.suggested_category,
            cluster_id=cluster.cluster_id,
            estimated_w=cluster.mean_w,
        )

    def _candidate_prior(
        self,
        edge: PowerEdge,
        prior: AppliancePrior,
        cycle: LoadCycle | None,
        periodic_cluster: LearnedCluster | None,
        cues: list[ContextCue],
        occupancy_mode: str,
        ref_ts: float,
    ) -> _Candidate:
        w = max(abs(edge.delta_w), 1.0)
        # --- electrical power range fit
        if prior.power_min_w <= w <= prior.power_max_w:
            center = prior.power_geomean
            log_ratio = abs(math.log(w / max(center, 1.0)))
            score = 0.95 + 0.3 * math.exp(-((log_ratio / 0.55) ** 2))
            power_fit = True
        else:
            bound = prior.power_max_w if w > prior.power_max_w else prior.power_min_w
            excess = max(w / max(bound, 1.0), bound / max(w, 1.0))
            score = -0.4 - 2.2 * math.log(max(excess, 1.0))
            power_fit = False

        reasons: list[str] = []
        if power_fit:
            reasons.append(self._power_reason(edge, cycle))
        else:
            reasons.append(self._power_reason(edge))

        # --- PF match
        if edge.pf is not None:
            pf = clamp(abs(edge.pf), 0.0, 1.0)
            if prior.pf_min - 0.04 <= pf <= prior.pf_max + 0.04:
                score += 0.55
            else:
                nearest = prior.pf_min if pf < prior.pf_min else prior.pf_max
                dist = abs(pf - nearest)
                score -= min(1.8, dist / 0.12)

        # --- inrush
        if edge.inrush_ratio and edge.inrush_ratio >= 1.5:
            if prior.inrush_expected:
                score += 0.55
                reasons.append(f"Inrush spike {edge.inrush_ratio:.1f}x typical of motor/compressor")
            else:
                score -= 0.25

        # --- rise time (slow inverter/VFD ramp vs instant resistive step)
        if edge.rise_time_s and edge.rise_time_s >= 8.0:
            if prior.slow_ramp:
                score += 0.55
                reasons.append(f"Slow ramp ({edge.rise_time_s:.0f}s) typical of inverter/VFD")
            elif prior.pf_min >= 0.94:
                score -= 0.35

        # --- heat pump signature detection
        if prior.id.startswith("heat_pump"):
            signals = self._heat_pump_signature(edge, cycle, periodic_cluster)
            if len(signals) >= 2:
                score += 0.18 * min(4, len(signals))
                reasons.append("Heat pump signature: " + ", ".join(signals))

        # --- user feedback adjustment for catalog priors
        adj = self._prior_adjustments.get(prior.id, 0.0)
        if adj != 0.0:
            score += adj

        # --- duration / periodicity
        if cycle is not None:
            dur = max(cycle.duration_s, 1.0)
            in_range = prior.duration_min_s * 0.75 <= dur <= prior.duration_max_s * 1.3
            if in_range:
                score += 0.55
                reasons.append(
                    f"Typical {_fmt_duration_range(prior.duration_min_s, prior.duration_max_s)} duration"
                )
            else:
                if dur < prior.duration_min_s:
                    excess = math.log(max(prior.duration_min_s / dur, 1.0))
                else:
                    excess = math.log(max(dur / prior.duration_max_s, 1.0))
                score -= min(1.6, 0.9 * excess)
        if periodic_cluster is not None and self._is_cluster_periodic(periodic_cluster):
            period = periodic_cluster.typical_period_s or 0.0
            if prior.periodic:
                score += 0.45
                if (
                    prior.period_min_s
                    and prior.period_max_s
                    and prior.period_min_s * 0.6 <= period <= prior.period_max_s * 1.5
                ):
                    score += 0.3
                reasons.append(f"Periodic cycling ~{period / 60:.1f} min")
            else:
                score -= 0.2

        # --- contextual cues
        cue_score, cue_reasons = self._cue_reasons(prior, cues, ref_ts)
        score += cue_score
        reasons.extend(cue_reasons)

        # --- occupancy / time-of-day
        occ_score, occ_reasons = self._occupancy_score(prior, occupancy_mode, ref_ts)
        score += occ_score
        reasons.extend(occ_reasons)

        # Phase is always informative for the explanation; catalog priors are
        # phase-agnostic so no phase penalty is applied.
        phase = normalize_phase(edge.phase)
        reasons.append(f"Phase {phase.upper()}")

        # De-duplicate reasons while preserving order.
        deduped: list[str] = []
        for reason in reasons:
            if reason and reason not in deduped:
                deduped.append(reason)

        return _Candidate(
            name=prior.name,
            source="catalog",
            score=score,
            reasons=deduped,
            phase=phase,
            category=prior.category,
            prior_id=prior.id,
            estimated_w=w,
        )

    # ------------------------------------------------------------------- classify
    def classify_edge(
        self,
        edge: PowerEdge,
        clusters: Iterable[LearnedCluster] | None = None,
        sensor_models: Iterable[SensorPowerModel] | dict[str, SensorPowerModel] | None = None,
        cues: Iterable[ContextCue] | None = None,
        occupancy_mode: str = "unknown",
        cycle: LoadCycle | None = None,
        now_ts: float | None = None,
    ) -> list[ApplianceGuess]:
        """Return Top-N ranked guesses with calibrated probabilities."""
        cluster_list = list(clusters or [])
        if isinstance(sensor_models, dict):
            model_list = list(sensor_models.values())
        else:
            model_list = list(sensor_models or [])
        cue_list = list(cues or [])
        ref_ts = float(now_ts if now_ts is not None else (
            cycle.end_ts if cycle is not None else edge.ts
        ))

        candidates: list[_Candidate] = []
        seen_cluster_ids: set[str] = set()

        for cluster in cluster_list:
            if cluster.cluster_id in seen_cluster_ids:
                continue
            seen_cluster_ids.add(cluster.cluster_id)
            confirmed = self._candidate_confirmed_cluster(edge, cluster, cycle)
            if confirmed is not None:
                candidates.append(confirmed)
                continue
            unconfirmed = self._candidate_unconfirmed_cluster(edge, cluster, cycle)
            if unconfirmed is not None:
                candidates.append(unconfirmed)

        for model in model_list:
            candidate = self._candidate_sensor_model(edge, model)
            if candidate is not None:
                candidates.append(candidate)

        periodic_cluster: LearnedCluster | None = None
        if cycle is not None and cycle.cluster_id:
            for cluster in cluster_list:
                if cluster.cluster_id == cycle.cluster_id:
                    periodic_cluster = cluster
                    break

        for prior in self._priors:
            candidates.append(
                self._candidate_prior(
                    edge,
                    prior,
                    cycle,
                    periodic_cluster,
                    cue_list,
                    occupancy_mode,
                    ref_ts,
                )
            )

        # "Unknown" candidate reserves probability mass so weak evidence does
        # not produce over-confident guesses.
        unknown = _Candidate(
            name="Unknown / other",
            source="unknown",
            score=self.config.unknown_log_score,
            reasons=["No strong signature match"],
            phase=normalize_phase(edge.phase),
            estimated_w=abs(edge.delta_w),
        )
        all_candidates = candidates + [unknown]
        max_score = max(c.score for c in all_candidates)
        temp = max(self.config.softmax_temperature, 1e-3)
        weights = [math.exp((c.score - max_score) / temp) for c in all_candidates]
        total = sum(weights) or 1.0
        scored = sorted(zip(all_candidates, weights), key=lambda item: item[1], reverse=True)

        guesses: list[ApplianceGuess] = []
        for cand, weight in scored:
            if cand is unknown:
                continue
            confidence = round(clamp(weight / total, 0.0, 1.0), 4)
            guesses.append(
                ApplianceGuess(
                    name=cand.name,
                    confidence=confidence,
                    source=cand.source,
                    phase=cand.phase,
                    reasons=list(cand.reasons)[:6],
                    cluster_id=cand.cluster_id,
                    entity_id=cand.entity_id,
                    prior_id=cand.prior_id,
                    estimated_w=round(cand.estimated_w, 2),
                    category=cand.category,
                )
            )
            if len(guesses) >= max(1, self.config.top_n):
                break
        return guesses

    def classify_cycle(
        self,
        cycle: LoadCycle,
        edge: PowerEdge | None,
        clusters: Iterable[LearnedCluster] | None = None,
        sensor_models: Iterable[SensorPowerModel] | dict[str, SensorPowerModel] | None = None,
        cues: Iterable[ContextCue] | None = None,
        occupancy_mode: str = "unknown",
        now_ts: float | None = None,
    ) -> list[ApplianceGuess]:
        """Refine a classification once the OFF edge completes a cycle."""
        if edge is None:
            edge = PowerEdge(
                id=cycle.on_edge_id or f"cycle:{cycle.id}",
                ts=cycle.start_ts,
                phase=cycle.phase,
                delta_w=cycle.steady_w,
                delta_var=cycle.reactive_var,
                pf=cycle.pf,
                inrush_ratio=max(1.0, cycle.peak_w / max(cycle.steady_w, 1.0)),
                pre_w=0.0,
                post_w=cycle.steady_w,
            )
        return self.classify_edge(
            edge,
            clusters=clusters,
            sensor_models=sensor_models,
            cues=cues,
            occupancy_mode=occupancy_mode,
            cycle=cycle,
            now_ts=now_ts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "prior_adjustments": dict(self._prior_adjustments),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> BayesianClassifier:
        classifier = cls(ClassifierConfig.from_dict((data or {}).get("config")))
        if data:
            classifier._prior_adjustments = {
                str(k): float(v)
                for k, v in (data.get("prior_adjustments") or {}).items()
            }
        return classifier


__all__ = ["BayesianClassifier", "ClassifierConfig"]
