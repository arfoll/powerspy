"""ON/OFF edge pairing, online load clustering and periodicity detection."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from .electrical import clamp, normalize_phase, phase_components
from .models import LearnedCluster, LoadCycle, PowerEdge


@dataclass
class PairerConfig:
    max_mismatch_w: float = 30.0
    max_mismatch_frac: float = 0.25
    max_cycle_s: float = 24 * 3600.0
    min_cycle_s: float = 0.0
    reactive_weight: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PairerConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


class EdgePairer:
    """Matches each OFF edge against active unexplained ON edges on its phase."""

    def __init__(self, config: PairerConfig | None = None) -> None:
        self.config = config or PairerConfig()
        self._active: dict[str, PowerEdge] = {}
        self._order: deque[str] = deque()
        self._counter = 0

    def observe(self, edge: PowerEdge) -> LoadCycle | None:
        phase = normalize_phase(edge.phase)
        if edge.delta_w > 0:
            self._active[edge.id] = edge
            self._order.append(edge.id)
            return None
        if edge.delta_w == 0:
            return None

        best: tuple[float, PowerEdge] | None = None
        for on_edge in self._active.values():
            if normalize_phase(on_edge.phase) != phase:
                continue
            if abs(on_edge.delta_w + edge.delta_w) > max(
                self.config.max_mismatch_w,
                self.config.max_mismatch_frac * abs(on_edge.delta_w),
            ):
                continue
            duration = edge.ts - on_edge.ts
            if duration < self.config.min_cycle_s or duration > self.config.max_cycle_s:
                continue
            cost = (
                abs(on_edge.delta_w + edge.delta_w) / max(abs(on_edge.delta_w), 50.0)
                + self.config.reactive_weight
                * abs((on_edge.delta_var or 0.0) + (edge.delta_var or 0.0))
                / max(
                    abs(on_edge.delta_var or 0.0) + abs(edge.delta_var or 0.0), 50.0
                )
                + 1e-4 * duration
            )
            if best is None or cost < best[0]:
                best = (cost, on_edge)

        if best is None:
            return None

        on_edge = best[1]
        self._active.pop(on_edge.id, None)
        self._counter += 1
        steady = abs(on_edge.delta_w)
        peak = steady * max(1.0, on_edge.inrush_ratio or 1.0)
        cycle_pf = on_edge.pf
        if cycle_pf is None:
            cycle_pf = edge.pf
        return LoadCycle(
            id=f"cy{self._counter:06d}",
            phase=phase,
            start_ts=on_edge.ts,
            end_ts=edge.ts,
            steady_w=steady,
            peak_w=peak,
            reactive_var=on_edge.delta_var or 0.0,
            pf=cycle_pf,
            duration_s=max(0.0, edge.ts - on_edge.ts),
            matched_sensor_id=on_edge.sensor_entity_id,
            on_edge_id=on_edge.id,
            off_edge_id=edge.id,
        )

    def active_on_edges(self) -> list[PowerEdge]:
        return list(self._active.values())

    def cancel_edge(self, edge_id: str) -> PowerEdge | None:
        edge = self._active.pop(edge_id, None)
        return edge

    def prune(self, now_ts: float) -> list[str]:
        removed: list[str] = []
        cutoff = now_ts - self.config.max_cycle_s
        for edge_id, edge in list(self._active.items()):
            if edge.ts < cutoff:
                self._active.pop(edge_id, None)
                removed.append(edge_id)
        while self._order and self._order[0] not in self._active:
            self._order.popleft()
        return removed

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "active": {k: v.to_dict() for k, v in self._active.items()},
            "order": list(self._order),
            "counter": self._counter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EdgePairer:
        pairer = cls(PairerConfig.from_dict((data or {}).get("config")))
        if not data:
            return pairer
        for edge_id, edge_data in (data.get("active") or {}).items():
            edge = PowerEdge.from_dict(edge_data)
            if edge:
                pairer._active[edge_id] = edge
        pairer._order = deque(data.get("order", []), maxlen=len(pairer._active) + 10)
        pairer._counter = int(data.get("counter", 0))
        return pairer


@dataclass
class ClustererConfig:
    distance_threshold: float = 1.8
    log_w_scale: float = 0.28
    pf_scale: float = 0.14
    log_duration_scale: float = 0.65
    max_clusters: int = 100
    periodic_cv_threshold: float = 0.35
    edge_match_threshold: float = 1.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ClustererConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


class LoadClusterer:
    """Online clusterer over (phase, log_watts, PF, log_duration)."""

    def __init__(
        self,
        config: ClustererConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(config, dict):
            config = ClustererConfig.from_dict({**config, **kwargs})
        elif config is not None and kwargs:
            config = ClustererConfig.from_dict({**asdict(config), **kwargs})
        elif config is None and kwargs:
            config = ClustererConfig.from_dict(kwargs)
        self.config = config or ClustererConfig()
        self._clusters: dict[str, LearnedCluster] = {}
        self._counter = 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _safe_pf(pf: float | None) -> float:
        if pf is None or not math.isfinite(pf):
            return 0.85
        return clamp(float(pf), 0.05, 1.0)

    def _effective_scales(self, cluster: LearnedCluster) -> tuple[float, float, float]:
        """Blend prior distance scales with each cluster's learned log-space variance."""
        w_scale = self.config.log_w_scale
        pf_scale = self.config.pf_scale
        dur_scale = self.config.log_duration_scale
        if cluster.count >= 3:
            dof = max(1, cluster.count - 1)
            weight = min(0.5, dof / (dof + 4.0))
            if cluster.log_w_m2 > 0:
                emp_w = clamp(math.sqrt(cluster.log_w_m2 / dof), w_scale * 0.6, w_scale * 2.5)
                w_scale = (1.0 - weight) * w_scale + weight * emp_w
            if cluster.log_pf_m2 > 0:
                emp_pf = clamp(math.sqrt(cluster.log_pf_m2 / dof), pf_scale * 0.6, pf_scale * 2.5)
                pf_scale = (1.0 - weight) * pf_scale + weight * emp_pf
            if cluster.log_duration_m2 > 0:
                emp_d = clamp(
                    math.sqrt(cluster.log_duration_m2 / dof),
                    dur_scale * 0.6,
                    dur_scale * 2.5,
                )
                dur_scale = (1.0 - weight) * dur_scale + weight * emp_d
        return w_scale, pf_scale, dur_scale

    def _distance_values(
        self,
        cluster: LearnedCluster,
        phase: str,
        watts: float,
        pf: float | None,
        duration_s: float,
    ) -> float:
        if normalize_phase(phase) != normalize_phase(cluster.phase):
            return math.inf
        w = max(abs(watts), 1.0)
        cw = max(abs(cluster.mean_w), 1.0)
        w_scale, pf_scale, dur_scale = self._effective_scales(cluster)
        log_w_center = cluster.log_w_mean if cluster.count >= 2 and cluster.log_w_mean != 0.0 else math.log(cw)
        log_pf_center = cluster.log_pf_mean if cluster.count >= 2 and cluster.log_pf_mean != 0.0 else math.log(self._safe_pf(cluster.mean_pf))
        log_d_center = cluster.log_duration_mean if cluster.count >= 2 and cluster.log_duration_mean != 0.0 else math.log(max(cluster.mean_duration_s, 1.0))
        dw = (math.log(w) - log_w_center) / w_scale
        dpf = (math.log(self._safe_pf(pf)) - log_pf_center) / pf_scale
        dd = (math.log(max(duration_s, 1.0)) - log_d_center) / dur_scale
        return math.sqrt(dw * dw + dpf * dpf + dd * dd)

    def _edge_distance(self, cluster: LearnedCluster, edge: PowerEdge) -> float:
        if normalize_phase(edge.phase) != normalize_phase(cluster.phase):
            return math.inf
        w = max(abs(edge.delta_w), 1.0)
        cw = max(abs(cluster.mean_w), 1.0)
        w_scale, pf_scale, _ = self._effective_scales(cluster)
        log_w_center = cluster.log_w_mean if cluster.count >= 2 and cluster.log_w_mean != 0.0 else math.log(cw)
        dw = (math.log(w) - log_w_center) / max(w_scale, 0.18)
        dpf = 0.0
        if edge.pf is not None:
            log_pf_center = cluster.log_pf_mean if cluster.count >= 2 and cluster.log_pf_mean != 0.0 else math.log(self._safe_pf(cluster.mean_pf))
            dpf = (math.log(self._safe_pf(edge.pf)) - log_pf_center) / max(pf_scale, 0.1)
        return math.sqrt(dw * dw + dpf * dpf)

    def _suggested_category(
        self, watts: float, pf: float, duration: float, phase: str
    ) -> tuple[str, str]:
        if watts >= 1500 and pf >= 0.93:
            return "heating / kitchen", "Resistive high-power load"
        if watts >= 3500:
            return "ev / heating", "Very high continuous load"
        if watts < 260 and duration >= 600:
            return "appliance", "Low-power periodic or background load"
        if 500 <= watts <= 2500 and duration >= 900:
            return "laundry / hvac", "Long multi-stage cycle"
        if watts < 300:
            return "electronics / lighting", "Small electronic or lighting load"
        return "unknown", "Recurring load"

    @staticmethod
    def _welford_update(mean: float, m2: float, count: int, value: float) -> tuple[float, float]:
        delta = value - mean
        new_mean = mean + delta / count
        new_m2 = m2 + delta * (value - new_mean)
        return new_mean, new_m2

    # ------------------------------------------------------------------ observe
    def observe_cycle(self, cycle: LoadCycle) -> LearnedCluster:
        phase = normalize_phase(cycle.phase)
        watts = max(abs(cycle.steady_w), 1.0)
        pf = self._safe_pf(cycle.pf)
        duration = max(cycle.duration_s, 1.0)

        best_cluster: LearnedCluster | None = None
        best_distance = math.inf
        for cluster in self._clusters.values():
            if cluster.dismissed:
                continue
            distance = self._distance_values(
                cluster, phase, watts, pf, duration
            )
            if distance <= self.config.distance_threshold and distance < best_distance:
                best_distance = distance
                best_cluster = cluster

        if best_cluster is None:
            active_clusters = [c for c in self._clusters.values() if not c.dismissed]
            if len(active_clusters) >= max(1, int(self.config.max_clusters)):
                # Bound memory: attach to the nearest existing cluster even if
                # slightly outside the normal threshold, preferring same phase.
                same_phase = [
                    c
                    for c in active_clusters
                    if normalize_phase(c.phase) == phase
                ]
                pool = same_phase or active_clusters
                best_cluster = min(
                    pool,
                    key=lambda c: self._distance_values(c, phase, watts, pf, duration),
                )
                self._update_cluster(best_cluster, cycle, watts, pf, duration)
            else:
                best_cluster = self._create_cluster(cycle, phase, watts, pf, duration)
        else:
            self._update_cluster(best_cluster, cycle, watts, pf, duration)

        cycle.cluster_id = best_cluster.cluster_id
        return best_cluster

    def _create_cluster(
        self, cycle: LoadCycle, phase: str, watts: float, pf: float, duration: float
    ) -> LearnedCluster:
        self._counter += 1
        cluster_id = f"c{self._counter:04d}"
        category, _ = self._suggested_category(watts, pf, duration, phase)
        cluster = LearnedCluster(
            cluster_id=cluster_id,
            name=f"Load {phase.upper()} ~{round(watts)} W",
            category="unknown",
            phase=phase,
            mean_w=watts,
            std_w=0.0,
            mean_var=cycle.reactive_var or 0.0,
            mean_pf=pf,
            mean_duration_s=duration,
            typical_period_s=None,
            count=1,
            confirmed=False,
            track_energy=False,
            linked_entity_id=cycle.matched_sensor_id,
            log_w_mean=math.log(watts),
            log_w_m2=0.0,
            log_pf_mean=math.log(pf),
            log_pf_m2=0.0,
            log_duration_mean=math.log(duration),
            log_duration_m2=0.0,
            m2_w=0.0,
            m2_pf=0.0,
            m2_duration=0.0,
            period_std_s=0.0,
            period_m2_s=0.0,
            period_count=0,
            last_cycle_ts=cycle.start_ts,
            created_ts=cycle.start_ts,
            last_updated_ts=cycle.end_ts,
            suggested_category=category,
            phases=phase_components(phase),
        )
        self._clusters[cluster_id] = cluster
        return cluster

    def create_confirmed_cluster(
        self,
        *,
        name: str,
        phase: str,
        watts: float,
        pf: float | None = None,
        duration_s: float = 300.0,
        category: str = "unknown",
        track_energy: bool = False,
        linked_entity_id: str | None = None,
        ts: float = 0.0,
    ) -> LearnedCluster:
        """Create a confirmed cluster directly from user event feedback."""
        canonical = normalize_phase(phase)
        safe_w = max(abs(float(watts)), 1.0)
        safe_pf = self._safe_pf(pf)
        safe_dur = max(float(duration_s), 1.0)
        self._counter += 1
        cluster_id = f"c{self._counter:04d}"
        suggested, _ = self._suggested_category(safe_w, safe_pf, safe_dur, canonical)
        cluster = LearnedCluster(
            cluster_id=cluster_id,
            name=name,
            category=category or suggested or "unknown",
            phase=canonical,
            mean_w=safe_w,
            std_w=0.0,
            mean_pf=safe_pf,
            mean_duration_s=safe_dur,
            count=1,
            confirmed=True,
            track_energy=bool(track_energy),
            linked_entity_id=linked_entity_id,
            log_w_mean=math.log(safe_w),
            log_pf_mean=math.log(safe_pf),
            log_duration_mean=math.log(safe_dur),
            last_cycle_ts=ts,
            created_ts=ts,
            last_updated_ts=ts,
            suggested_category=suggested,
            phases=phase_components(canonical),
        )
        self._clusters[cluster_id] = cluster
        return cluster

    def _update_cluster(
        self,
        cluster: LearnedCluster,
        cycle: LoadCycle,
        watts: float,
        pf: float,
        duration: float,
    ) -> None:
        old_count = max(1, cluster.count)
        new_count = old_count + 1

        # Arithmetic Welford updates for user-facing mean/std fields.
        delta = watts - cluster.mean_w
        cluster.mean_w = cluster.mean_w + delta / new_count
        cluster.m2_w += delta * (watts - cluster.mean_w)
        cluster.mean_w = round(cluster.mean_w, 4)
        cluster.std_w = round(
            math.sqrt(cluster.m2_w / (new_count - 1)) if new_count > 1 else 0.0, 4
        )

        # PF and duration means (with running variance).
        pf_delta = pf - cluster.mean_pf
        cluster.mean_pf = cluster.mean_pf + pf_delta / new_count
        cluster.m2_pf += pf_delta * (pf - cluster.mean_pf)
        cluster.mean_pf = round(clamp(cluster.mean_pf, 0.05, 1.0), 4)

        dur_delta = duration - cluster.mean_duration_s
        cluster.mean_duration_s = cluster.mean_duration_s + dur_delta / new_count
        cluster.m2_duration += dur_delta * (duration - cluster.mean_duration_s)
        cluster.mean_duration_s = round(cluster.mean_duration_s, 2)

        # Throttled reactive energy average.
        cluster.mean_var = round(
            ((cluster.mean_var * old_count) + (cycle.reactive_var or 0.0)) / new_count,
            3,
        )

        # Log-space Welford updates used by the normalized distance metric.
        for attr_mean, attr_m2, value in (
            ("log_w_mean", "log_w_m2", math.log(watts)),
            ("log_pf_mean", "log_pf_m2", math.log(pf)),
            ("log_duration_mean", "log_duration_m2", math.log(duration)),
        ):
            old_mean = getattr(cluster, attr_mean)
            old_m2 = getattr(cluster, attr_m2)
            new_mean, new_m2 = self._welford_update(old_mean, old_m2, new_count, value)
            setattr(cluster, attr_mean, new_mean)
            setattr(cluster, attr_m2, new_m2)

        # Periodicity: track inter-arrival intervals between cycle starts.
        if cluster.last_cycle_ts is not None:
            interval = cycle.start_ts - cluster.last_cycle_ts
            if interval > 5.0:
                p_count = cluster.period_count + 1
                if cluster.period_count == 0:
                    old_mean = interval
                    old_m2 = 0.0
                else:
                    old_mean = cluster.typical_period_s or interval
                    old_m2 = cluster.period_m2_s
                new_mean, new_m2 = self._welford_update(old_mean, old_m2, p_count, interval)
                cluster.typical_period_s = round(new_mean, 3)
                cluster.period_m2_s = new_m2
                cluster.period_count = p_count
                cluster.period_std_s = round(
                    math.sqrt(new_m2 / (p_count - 1)) if p_count > 1 else 0.0, 3
                )
        cluster.last_cycle_ts = cycle.start_ts
        cluster.count = new_count
        cluster.last_updated_ts = cycle.end_ts
        category, _ = self._suggested_category(
            cluster.mean_w, cluster.mean_pf, cluster.mean_duration_s, cluster.phase
        )
        cluster.suggested_category = category
        if cycle.matched_sensor_id and not cluster.linked_entity_id:
            cluster.linked_entity_id = cycle.matched_sensor_id

    # ------------------------------------------------------------ user workflows
    def label_cluster(
        self,
        cluster_id: str,
        name: str,
        category: str | None = None,
        track_energy: bool | None = None,
        linked_entity_id: str | None = None,
        confirmed: bool = True,
    ) -> LearnedCluster | None:
        cluster = self._clusters.get(cluster_id)
        if cluster is None:
            return None
        cluster.name = name
        if category is not None:
            cluster.category = category
        if track_energy is not None:
            cluster.track_energy = bool(track_energy)
        if linked_entity_id is not None:
            cluster.linked_entity_id = linked_entity_id
        cluster.confirmed = confirmed
        cluster.dismissed = False
        return cluster

    def merge_clusters(self, source_id: str, target_id: str) -> LearnedCluster | None:
        if source_id == target_id:
            return self._clusters.get(target_id)
        source = self._clusters.get(source_id)
        target = self._clusters.get(target_id)
        if source is None or target is None:
            return None
        n1, n2 = max(1, target.count), max(1, source.count)
        n = n1 + n2

        def combine(mean1: float, m2_1: float, mean2: float, m2_2: float) -> tuple[float, float]:
            delta = mean2 - mean1
            mean = mean1 + delta * n2 / n
            m2 = m2_1 + m2_2 + delta * delta * n1 * n2 / n
            return mean, m2

        target.mean_w, target.m2_w = combine(target.mean_w, target.m2_w, source.mean_w, source.m2_w)
        target.mean_w = round(target.mean_w, 4)
        target.std_w = round(math.sqrt(target.m2_w / (n - 1)) if n > 1 else 0.0, 4)
        target.mean_pf, target.m2_pf = combine(
            target.mean_pf, target.m2_pf, source.mean_pf, source.m2_pf
        )
        target.mean_duration_s, target.m2_duration = combine(
            target.mean_duration_s,
            target.m2_duration,
            source.mean_duration_s,
            source.m2_duration,
        )
        target.mean_var = round(
            (target.mean_var * n1 + source.mean_var * n2) / n, 3
        )
        for attr_mean, attr_m2 in (
            ("log_w_mean", "log_w_m2"),
            ("log_pf_mean", "log_pf_m2"),
            ("log_duration_mean", "log_duration_m2"),
        ):
            mean, m2 = combine(
                getattr(target, attr_mean),
                getattr(target, attr_m2),
                getattr(source, attr_mean),
                getattr(source, attr_m2),
            )
            setattr(target, attr_mean, mean)
            setattr(target, attr_m2, m2)
        target.count = n
        # Preserve periodicity from whichever cluster has more periodic evidence.
        if source.period_count > target.period_count and source.typical_period_s is not None:
            target.typical_period_s = source.typical_period_s
            target.period_std_s = source.period_std_s
            target.period_m2_s = source.period_m2_s
            target.period_count = source.period_count
            target.last_cycle_ts = source.last_cycle_ts
        target.confirmed = target.confirmed or source.confirmed
        target.track_energy = target.track_energy or source.track_energy
        target.linked_entity_id = target.linked_entity_id or source.linked_entity_id
        if (target.name.startswith("Load ") or target.name.startswith("Unknown")) and not (
            source.name.startswith("Load ") or source.name.startswith("Unknown")
        ):
            target.name = source.name
            target.category = source.category
        target.last_updated_ts = max(
            target.last_updated_ts or 0.0, source.last_updated_ts or 0.0
        )
        self._clusters.pop(source_id, None)
        return target

    def dismiss_cluster(self, cluster_id: str) -> bool:
        cluster = self._clusters.get(cluster_id)
        if cluster is None:
            return False
        cluster.dismissed = True
        cluster.confirmed = False
        cluster.track_energy = False
        return True

    def promote_cluster(self, cluster_id: str, track_energy: bool = True) -> LearnedCluster | None:
        cluster = self._clusters.get(cluster_id)
        if cluster is None:
            return None
        cluster.confirmed = True
        cluster.track_energy = bool(track_energy)
        cluster.dismissed = False
        if cluster.category == "unknown":
            cluster.category = cluster.suggested_category or "unknown"
        return cluster

    def unpromote_cluster(self, cluster_id: str) -> LearnedCluster | None:
        cluster = self._clusters.get(cluster_id)
        if cluster is None:
            return None
        cluster.track_energy = False
        return cluster

    # ------------------------------------------------------------------ queries
    def get_cluster(self, cluster_id: str) -> LearnedCluster | None:
        return self._clusters.get(cluster_id)

    def clusters(self, include_dismissed: bool = False) -> list[LearnedCluster]:
        items = [
            c
            for c in self._clusters.values()
            if include_dismissed or not c.dismissed
        ]
        items.sort(key=lambda c: (not c.confirmed, -c.count, c.cluster_id))
        return items

    def is_periodic(self, cluster: LearnedCluster) -> bool:
        if cluster.period_count < 2 or not cluster.typical_period_s:
            return False
        cv = cluster.period_std_s / max(cluster.typical_period_s, 1.0)
        return cv <= self.config.periodic_cv_threshold

    def match_edge(self, edge: PowerEdge) -> LearnedCluster | None:
        """Find the closest cluster for an ON edge (used for early/pre-cycle IDs)."""
        best: tuple[float, LearnedCluster] | None = None
        for cluster in self._clusters.values():
            if cluster.dismissed:
                continue
            distance = self._edge_distance(cluster, edge)
            if distance > self.config.edge_match_threshold:
                continue
            # Prefer confirmed clusters when both are plausible.
            score = distance - (0.15 if cluster.confirmed else 0.0)
            if best is None or score < best[0]:
                best = (score, cluster)
        return best[1] if best else None

    def cluster_stats(self) -> list[dict[str, Any]]:
        result = []
        for cluster in self.clusters():
            data = cluster.to_dict()
            data["periodic"] = self.is_periodic(cluster)
            result.append(data)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "clusters": {k: v.to_dict() for k, v in self._clusters.items()},
            "counter": self._counter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> LoadClusterer:
        clusterer = cls(ClustererConfig.from_dict((data or {}).get("config")))
        if not data:
            return clusterer
        for cluster_id, cluster_data in (data.get("clusters") or {}).items():
            cluster = LearnedCluster.from_dict(cluster_data)
            if cluster:
                clusterer._clusters[cluster_id] = cluster
        clusterer._counter = int(data.get("counter", 0))
        return clusterer


__all__ = [
    "ClustererConfig",
    "EdgePairer",
    "LoadClusterer",
    "PairerConfig",
]
