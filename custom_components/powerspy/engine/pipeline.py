"""Top-level PowerSpyEngine facade tying all inference stages together."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from .catalog import get_prior
from .classifier import BayesianClassifier, ClassifierConfig
from .clustering import (
    ClustererConfig,
    EdgePairer,
    LoadClusterer,
    PairerConfig,
)
from .edge_detector import EdgeDetector, EdgeDetectorConfig
from .electrical import (
    ElectricalNormalizer,
    clamp,
    normalize_phase,
    phase_components,
)
from .models import (
    ActiveLoad,
    ApplianceGuess,
    ContextCue,
    DisaggregationSnapshot,
    LearnedCluster,
    LoadCycle,
    PhaseReading,
    PowerEdge,
    PowerSpyEvent,
    SensorPowerModel,
)
from .sensor_fusion import CueBusConfig, SensorFusion
from .submeter_reconciler import ReconcilerConfig, SubmeterReconciler


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")
    return slug or "load"


@dataclass
class PowerSpyConfig:
    topology: str = "single_phase"
    min_edge_w: float = 25.0
    sensitivity: str = "balanced"
    settling_window_s: float = 18.0
    reconcile_window_s: float = 25.0
    reconcile_before_s: float = 15.0
    max_clusters: int = 100
    max_events: int = 300
    residual_hold_s: float = 25.0
    region: str = "eu_230v"
    tz_name: str | None = None
    max_integrate_dt_s: float = 300.0
    multiphase_window_s: float = 4.0

    @property
    def effective_min_edge_w(self) -> float:
        preset = str(self.sensitivity or "balanced").lower()
        if preset == "high":
            return max(5.0, self.min_edge_w * 0.6)
        if preset == "low":
            return self.min_edge_w * 1.6
        return self.min_edge_w

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PowerSpyConfig:
        if not data:
            return cls()
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})


class PowerSpyEngine:
    """Pure-Python power disaggregation and multi-sensor fusion engine."""

    def __init__(
        self,
        config: PowerSpyConfig | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(config, dict):
            self.config = PowerSpyConfig.from_dict({**config, **kwargs})
        elif config is not None and kwargs:
            self.config = PowerSpyConfig.from_dict(
                {**config.to_dict(), **kwargs}
            )
        elif config is not None:
            self.config = config
        elif kwargs:
            self.config = PowerSpyConfig.from_dict(kwargs)
        else:
            self.config = PowerSpyConfig()
        min_step = self.config.effective_min_edge_w
        self.normalizer = ElectricalNormalizer(self.config.topology)
        self.detector = EdgeDetector(
            EdgeDetectorConfig(
                min_step_w=min_step,
                settling_window_s=self.config.settling_window_s,
                max_settling_s=max(60.0, self.config.settling_window_s * 3.0),
            )
        )
        self.reconciler = SubmeterReconciler(
            ReconcilerConfig(
                reconcile_before_s=self.config.reconcile_before_s,
                reconcile_after_s=self.config.reconcile_window_s,
                residual_hold_s=self.config.residual_hold_s,
            )
        )
        self.fusion = SensorFusion(cue_config=CueBusConfig(tz_name=self.config.tz_name))
        self.pairer = EdgePairer(PairerConfig())
        self.clusterer = LoadClusterer(
            ClustererConfig(max_clusters=self.config.max_clusters)
        )
        self.classifier = BayesianClassifier(
            ClassifierConfig(region=self.config.region, tz_name=self.config.tz_name)
        )

        self._latest_readings: dict[str, PhaseReading] = {}
        self._active_loads: dict[str, ActiveLoad] = {}
        self._virtual_meters: dict[str, dict[str, Any]] = {}
        self._events: list[PowerSpyEvent] = []
        self._event_counter = 0
        self._last_clock: float | None = None
        self._conservation_deficit_since: dict[str, float] = {}
        self._pending_multiphase_off: dict[str, list[PowerEdge]] = {}
        self._energy_kwh: dict[str, float] = {
            "total": 0.0,
            "submetered": 0.0,
            "inferred": 0.0,
            "guessed": 0.0,
            "unexplained": 0.0,
        }
        self._stats: dict[str, int] = {
            "edges_detected": 0,
            "edges_attributed_submeter": 0,
            "edges_attributed_sensor": 0,
            "edges_unexplained": 0,
            "cycles_completed": 0,
        }

    # ------------------------------------------------------------------ utilities
    @property
    def last_clock(self) -> float | None:
        return self._last_clock

    @property
    def energy_kwh(self) -> dict[str, float]:
        return dict(self._energy_kwh)

    @property
    def events(self) -> list[PowerSpyEvent]:
        return list(self._events)

    @property
    def active_loads(self) -> dict[str, ActiveLoad]:
        return self._active_loads

    @property
    def virtual_meters(self) -> dict[str, dict[str, Any]]:
        return self._virtual_meters

    def _now(self, ts: float | None) -> float:
        if ts is not None:
            return float(ts)
        return float(self._last_clock or 0.0)

    def _prune_events(self) -> None:
        limit = max(10, int(self.config.max_events))
        if len(self._events) > limit:
            self._events = self._events[-limit:]

    def _emit_event(
        self,
        ts: float,
        event_type: str,
        *,
        phase: str = "total",
        delta_w: float = 0.0,
        name: str = "",
        confidence: float = 0.0,
        reasons: list[str] | None = None,
        top_guesses: list[dict[str, Any]] | None = None,
        cluster_id: str | None = None,
        linked_entity_id: str | None = None,
        attribution: str = "unexplained",
        pf: float | None = None,
        inrush_ratio: float = 1.0,
        source: str = "",
        detected_ts: float | None = None,
        payload: dict[str, Any] | None = None,
    ) -> PowerSpyEvent:
        self._event_counter += 1
        event = PowerSpyEvent(
            id=f"ev{self._event_counter:06d}",
            ts=float(ts),
            event_type=event_type,
            phase=normalize_phase(phase),
            delta_w=float(delta_w),
            name=name,
            confidence=float(confidence),
            reasons=list(reasons or []),
            top_guesses=list(top_guesses or []),
            cluster_id=cluster_id,
            linked_entity_id=linked_entity_id,
            attribution=attribution,
            pf=pf,
            inrush_ratio=float(inrush_ratio or 1.0),
            source=source,
            detected_ts=detected_ts,
            payload=dict(payload or {}),
        )
        self._events.append(event)
        self._prune_events()
        return event

    def _find_event(self, event_id: str) -> PowerSpyEvent | None:
        for event in reversed(self._events):
            if event.id == event_id:
                return event
        return None

    def _update_event_for_edge_claim(
        self,
        edge_id: str,
        *,
        attribution: str,
        source: str,
        name: str,
        linked_entity_id: str,
        confidence: float,
        reasons: list[str],
    ) -> bool:
        for event in reversed(self._events):
            if event.payload.get("edge_id") == edge_id and event.source != "sensor":
                event.attribution = attribution
                event.source = source
                event.name = name
                event.linked_entity_id = linked_entity_id
                event.confidence = float(confidence)
                event.reasons = list(reasons)
                return True
        return False

    # ------------------------------------------------------------- virtual meters
    def _unique_slug(self, base: str, key: str) -> str:
        base_slug = slugify(base)
        existing = {
            vm["slug"]
            for k, vm in self._virtual_meters.items()
            if k != key and vm.get("slug")
        }
        if base_slug not in existing:
            return base_slug
        suffix = 2
        while f"{base_slug}_{suffix}" in existing:
            suffix += 1
        return f"{base_slug}_{suffix}"

    def _ensure_virtual_meter(
        self,
        key: str,
        name: str,
        source: str,
        *,
        cluster_id: str | None = None,
        entity_id: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        vm = self._virtual_meters.get(key)
        if vm is None:
            vm = {
                "key": key,
                "name": name or key,
                "slug": self._unique_slug(name or key, key),
                "source": source,
                "cluster_id": cluster_id,
                "entity_id": entity_id,
                "power_w": 0.0,
                "energy_kwh": 0.0,
                "active": False,
                "created_ts": self._now(now_ts),
                "updated_ts": self._now(now_ts),
            }
            self._virtual_meters[key] = vm
        else:
            if name:
                vm["name"] = name
            if cluster_id is not None:
                vm["cluster_id"] = cluster_id
            if entity_id is not None:
                vm["entity_id"] = entity_id
            vm["updated_ts"] = self._now(now_ts)
        return vm

    def _remove_virtual_meter(self, key: str) -> dict[str, Any] | None:
        return self._virtual_meters.pop(key, None)

    def _sync_cluster_vm(
        self, cluster: LearnedCluster, now_ts: float | None = None
    ) -> dict[str, Any] | None:
        key = f"cluster:{cluster.cluster_id}"
        if cluster.track_energy and not cluster.dismissed:
            return self._ensure_virtual_meter(
                key,
                cluster.name,
                "cluster",
                cluster_id=cluster.cluster_id,
                now_ts=now_ts,
            )
        self._remove_virtual_meter(key)
        return None

    def _sync_sensor_vm(
        self, model: SensorPowerModel, now_ts: float | None = None
    ) -> dict[str, Any] | None:
        key = f"sensor:{model.entity_id}"
        if model.promoted and not model.dismissed:
            return self._ensure_virtual_meter(
                key,
                model.name or model.entity_id,
                "sensor",
                entity_id=model.entity_id,
                now_ts=now_ts,
            )
        self._remove_virtual_meter(key)
        return None

    def _adjust_vm_energy(self, key: str, delta_kwh: float) -> None:
        vm = self._virtual_meters.get(key)
        if vm is None or not math.isfinite(delta_kwh):
            return
        value = float(vm.get("energy_kwh", 0.0)) + delta_kwh
        vm["energy_kwh"] = round(max(0.0, value), 9)

    def restore_virtual_energy(self, key: str, energy_kwh: float) -> None:
        """Restore a persisted total_increasing energy value (never decrease)."""
        vm = self._virtual_meters.get(key)
        if vm is None or not math.isfinite(float(energy_kwh)):
            return
        vm["energy_kwh"] = round(
            max(float(vm.get("energy_kwh", 0.0)), max(0.0, float(energy_kwh))), 9
        )

    def _update_virtual_powers(self, now_ts: float | None = None) -> None:
        ts = self._now(now_ts)
        for key, vm in self._virtual_meters.items():
            power = 0.0
            if vm["source"] == "cluster":
                cluster_id = vm.get("cluster_id")
                for load in self._active_loads.values():
                    if load.cluster_id == cluster_id and load.source != "sensor":
                        power += max(0.0, load.estimated_w)
            elif vm["source"] == "sensor":
                entity_id = vm.get("entity_id")
                est = self.fusion.current_estimate(entity_id) if entity_id else None
                if est:
                    power = max(0.0, float(est.get("estimated_w", 0.0)))
            vm["power_w"] = round(power, 3)
            vm["active"] = power > 0.0
            vm["updated_ts"] = ts

    # ------------------------------------------------------------- energy integration
    @staticmethod
    def _split_residual(
        residual: float, loads: list[ActiveLoad]
    ) -> tuple[float, float, float]:
        available = max(0.0, residual)
        inferred_sum = sum(
            max(0.0, load.estimated_w)
            for load in loads
            if load.source in ("sensor", "confirmed")
        )
        guessed_sum = sum(
            max(0.0, load.estimated_w)
            for load in loads
            if load.source in ("cluster", "signature")
        )
        inferred = min(available, inferred_sum)
        guessed = min(max(0.0, available - inferred), guessed_sum)
        unexplained = max(0.0, available - inferred - guessed)
        return inferred, guessed, unexplained

    def _integrate_to(self, ts: float) -> None:
        ts = float(ts)
        if self._last_clock is None:
            self._last_clock = ts
            return
        dt = ts - self._last_clock
        if dt <= 0:
            return
        # Guard against large downtime/restart gaps (e.g. HA offline for hours)
        # inflating monotonic total_increasing virtual energy meters.
        if self.config.max_integrate_dt_s > 0 and dt > self.config.max_integrate_dt_s:
            self._last_clock = ts
            return
        hours_factor = dt / 3_600_000.0  # W -> kWh
        for vm in self._virtual_meters.values():
            vm["energy_kwh"] = round(
                float(vm.get("energy_kwh", 0.0))
                + max(0.0, float(vm.get("power_w", 0.0))) * hours_factor,
                9,
            )
        total_w = max(0.0, self.reconciler.latest_aggregate("total"))
        sub_w = max(0.0, self.reconciler.submetered_power(None))
        residual = self.reconciler.residual_power("total", now_ts=ts)
        loads = list(self._active_loads.values())
        inferred, guessed, unexplained = self._split_residual(residual, loads)
        self._energy_kwh["total"] += total_w * hours_factor
        self._energy_kwh["submetered"] += min(sub_w, total_w if total_w > 0 else sub_w) * hours_factor
        self._energy_kwh["inferred"] += inferred * hours_factor
        self._energy_kwh["guessed"] += guessed * hours_factor
        self._energy_kwh["unexplained"] += unexplained * hours_factor
        self._last_clock = ts

    # ------------------------------------------------------------- electrical input
    def _ingest_reading(self, reading: PhaseReading, now_ts: float) -> list[PowerEdge]:
        phase = normalize_phase(reading.phase or "total")
        reading.phase = phase
        self._latest_readings[phase] = reading
        # In 3-phase mode, avoid running a duplicate detector on "total" when
        # individual phase meters (a/b/c) are already active, which would
        # double-count edges, active loads, and discovered clusters.
        if (
            self.config.topology == "3_phase"
            and phase == "total"
            and any(p in self._latest_readings for p in ("a", "b", "c"))
        ):
            return []
        self.reconciler.update_aggregate(now_ts, phase, reading.active_w)
        edges = self.detector.add_sample(
            phase,
            now_ts,
            reading.active_w,
            reading.reactive_var,
            reading.power_factor,
        )
        if edges:
            self._handle_edges(edges, now_ts=now_ts)
        return edges

    def ingest_meter_reading(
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
        **kwargs: Any,
    ) -> list[PowerEdge]:
        """Ingest one normalized/raw meter reading; returns settled edges emitted."""
        ts = float(ts)
        if active_w is None:
            for alias in ("active_power", "power", "power_w", "watts"):
                if alias in kwargs:
                    active_w = kwargs.get(alias)
                    break
        flow_keys = (
            "grid_import_w",
            "grid_export_w",
            "solar_w",
            "battery_discharge_w",
            "battery_charge_w",
        )
        if active_w is None and any(key in kwargs for key in flow_keys):
            return self.ingest_net_load_reading(
                ts,
                grid_import_w=kwargs.get("grid_import_w", 0.0),
                grid_export_w=kwargs.get("grid_export_w", 0.0),
                solar_w=kwargs.get("solar_w", 0.0),
                battery_discharge_w=kwargs.get("battery_discharge_w", 0.0),
                battery_charge_w=kwargs.get("battery_charge_w", 0.0),
                phase=phase,
                power_unit=power_unit,
            )
        self._integrate_to(ts)
        reading = self.normalizer.normalize_reading(
            ts,
            phase,
            active_w,
            current_a,
            voltage_v,
            reactive_var,
            power_factor,
            power_unit=power_unit,
            current_unit=current_unit,
            voltage_unit=voltage_unit,
            reactive_unit=reactive_unit,
        )
        if reading is None:
            return []
        edges = self._ingest_reading(reading, ts)
        self._update_virtual_powers(ts)
        return edges

    def ingest_net_load_reading(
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
    ) -> list[PowerEdge]:
        """Derive and ingest a net-load reading from grid/solar/battery flows."""
        ts = float(ts)
        self._integrate_to(ts)
        reading = self.normalizer.normalize_net_load(
            ts,
            grid_import_w=grid_import_w,
            grid_export_w=grid_export_w,
            solar_w=solar_w,
            battery_discharge_w=battery_discharge_w,
            battery_charge_w=battery_charge_w,
            current_a=current_a,
            voltage_v=voltage_v,
            phase=phase,
            power_unit=power_unit,
            current_unit=current_unit,
            voltage_unit=voltage_unit,
        )
        if reading is None:
            return []
        edges = self._ingest_reading(reading, ts)
        self._update_virtual_powers(ts)
        return edges

    def ingest_meter_bundle(
        self, ts: float, data: dict[str, Any], *, source: str = "direct"
    ) -> dict[str, list[PowerEdge]]:
        """Ingest a flexible bundle of phase readings (see ElectricalNormalizer)."""
        ts = float(ts)
        self._integrate_to(ts)
        readings = self.normalizer.normalize_bundle(ts, data, source=source)
        result: dict[str, list[PowerEdge]] = {}
        for phase, reading in readings.items():
            result[phase] = self._ingest_reading(reading, ts)
        self._update_virtual_powers(ts)
        return result

    # ------------------------------------------------------------- sub-meter input
    def ingest_submeter_reading(
        self,
        ts: float,
        submeter_id: str | None = None,
        active_w: Any = None,
        unit: str = "W",
        **kwargs: Any,
    ) -> list[PowerEdge]:
        ts = float(ts)
        if submeter_id is None:
            for alias in ("entity_id", "submeter", "id"):
                if alias in kwargs:
                    submeter_id = kwargs.get(alias)
                    break
        if active_w is None:
            for alias in ("power_w", "power", "watts", "value"):
                if alias in kwargs:
                    active_w = kwargs.get(alias)
                    break
        if submeter_id is None or active_w is None:
            return []
        submeter_id = str(submeter_id)
        self._integrate_to(ts)
        reattributed = self.reconciler.ingest_submeter_reading(
            ts, submeter_id, active_w, unit
        )
        if reattributed:
            self._handle_reattributed_edges(reattributed, now_ts=ts)
        self._update_virtual_powers(ts)
        return reattributed

    def _handle_reattributed_edges(
        self, edges: list[PowerEdge], now_ts: float
    ) -> None:
        for edge in edges:
            self._stats["edges_attributed_submeter"] += 1
            # Remove a phantom unexplained active load if present.
            key = f"edge:{edge.id}"
            load = self._active_loads.pop(key, None)
            if load is not None:
                self.pairer.cancel_edge(edge.id)
                if load.cluster_id:
                    vm_key = f"cluster:{load.cluster_id}"
                    if vm_key in self._virtual_meters:
                        self._adjust_vm_energy(
                            vm_key,
                            -load.estimated_w * max(0.0, now_ts - edge.ts) / 3_600_000.0,
                        )
            if self._virtual_meters:
                self._update_virtual_powers(now_ts)
            # Annotate recent events that referenced this edge.
            for event in reversed(self._events):
                if event.payload.get("edge_id") == edge.id:
                    event.attribution = edge.attribution
                    event.source = "submeter"
                    event.payload["reattributed"] = True
        if edges:
            phases = {edge.phase for edge in edges}
            if "total" in phases or any(p in ("a", "b", "c") for p in phases):
                self.reconciler.accept_residual_change("total", now_ts=now_ts)
            for phase in phases:
                self.reconciler.accept_residual_change(phase, now_ts=now_ts)

    # ------------------------------------------------------------- context input
    def ingest_context_state(
        self,
        ts: float,
        entity_id: str,
        state: Any,
        attributes: dict[str, Any] | None = None,
        *,
        domain: str | None = None,
        area: str = "",
        numeric_value: Any = None,
        **kwargs: Any,
    ) -> list[ContextCue]:
        ts = float(ts)
        if attributes is None:
            attributes = kwargs.get("attrs", kwargs.get("state_attributes"))
        self._integrate_to(ts)
        cues = self.fusion.ingest_state(
            ts,
            entity_id,
            state,
            attributes,
            domain=domain,
            area=area,
            numeric_value=numeric_value,
        )
        self._process_sensor_notifications(ts)
        # Light brightness / state changes while active can alter estimated W
        # without producing an on/off notification.
        self._refresh_sensor_load(entity_id, ts)
        self._update_virtual_powers(ts)
        return cues

    def _refresh_sensor_load(self, entity_id: str, ts: float) -> None:
        key = f"sensor:{entity_id}"
        load = self._active_loads.get(key)
        if load is None:
            return
        est = self.fusion.current_estimate(entity_id)
        if est is None:
            return
        load.estimated_w = float(est["estimated_w"])
        load.confidence = float(est["confidence"])
        load.phase = est.get("phase") or load.phase

    def _process_sensor_notifications(self, ts: float) -> None:
        notifications = self.fusion.pop_state_notifications()
        if not notifications:
            self._update_virtual_powers(ts)
            return
        backfills: list[tuple[str, float, float]] = []  # key, watts, start_ts
        changed = False
        for note in notifications:
            entity_id = note.get("entity_id")
            if not entity_id:
                continue
            key = f"sensor:{entity_id}"
            active = bool(note.get("active"))
            confident = bool(note.get("confident"))
            usable = bool(note.get("usable"))
            friendly = note.get("friendly_name") or entity_id
            edge_id = note.get("edge_id")
            edge_ts = note.get("edge_ts")
            phase = normalize_phase(note.get("phase") or "total")
            reasons = list(note.get("reasons") or [])
            confidence = float(note.get("confidence") or 0.0)
            estimated_w = note.get("estimated_w")

            existing = self._active_loads.get(key)
            if not usable and existing is not None and not active:
                self._active_loads.pop(key, None)
                changed = True
                self._emit_event(
                    ts,
                    "load_off",
                    phase=existing.phase,
                    delta_w=-existing.estimated_w,
                    name=existing.name,
                    confidence=existing.confidence,
                    reasons=reasons or ["Entity became unavailable"],
                    linked_entity_id=entity_id,
                    attribution=f"sensor:{entity_id}",
                    source="sensor",
                    detected_ts=ts,
                    payload={"entity_id": entity_id, "explanation": note.get("explanation", "")},
                )
                continue

            if active and confident and estimated_w is not None:
                started_ts = float(edge_ts) if edge_ts is not None else float(note.get("ts", ts))
                prior_claimed = False
                if edge_id:
                    # If this edge was already processed as unknown, remove the
                    # phantom load and annotate the existing event.
                    phantom = self._active_loads.pop(f"edge:{edge_id}", None)
                    if phantom is not None:
                        self.pairer.cancel_edge(edge_id)
                        if phantom.cluster_id:
                            vm_key = f"cluster:{phantom.cluster_id}"
                            if vm_key in self._virtual_meters:
                                self._adjust_vm_energy(
                                    vm_key,
                                    -phantom.estimated_w
                                    * max(0.0, ts - phantom.started_ts)
                                    / 3_600_000.0,
                                )
                    prior_claimed = self._update_event_for_edge_claim(
                        edge_id,
                        attribution=f"sensor:{entity_id}",
                        source="sensor",
                        name=friendly,
                        linked_entity_id=entity_id,
                        confidence=confidence,
                        reasons=reasons,
                    )
                if existing is None:
                    load = ActiveLoad(
                        load_id=key,
                        name=friendly,
                        source="sensor",
                        phase=phase,
                        estimated_w=float(estimated_w),
                        confidence=confidence,
                        started_ts=started_ts,
                        reasons=reasons,
                        cluster_id=None,
                        entity_id=entity_id,
                        edge_id=edge_id,
                        category="sensor",
                    )
                    self._active_loads[key] = load
                    changed = True
                    backfills.append((f"sensor:{entity_id}", float(estimated_w), started_ts))
                    if not prior_claimed:
                        self._emit_event(
                            started_ts if edge_ts is not None else ts,
                            "load_on",
                            phase=phase,
                            delta_w=float(estimated_w),
                            name=friendly,
                            confidence=confidence,
                            reasons=reasons,
                            top_guesses=[],
                            linked_entity_id=entity_id,
                            attribution=f"sensor:{entity_id}",
                            source="sensor",
                            detected_ts=ts,
                            payload={
                                "edge_id": edge_id,
                                "explanation": note.get("explanation", ""),
                                "entity_id": entity_id,
                            },
                        )
                else:
                    existing.estimated_w = float(estimated_w)
                    existing.confidence = confidence
                    existing.reasons = reasons
                    existing.name = friendly
                    if edge_id and not existing.edge_id:
                        existing.edge_id = edge_id
                    changed = True
                continue

            if not active and (confident or not usable):
                existing = self._active_loads.pop(key, None)
                if existing is not None:
                    changed = True
                    self._emit_event(
                        float(edge_ts) if edge_ts is not None and confident else ts,
                        "load_off",
                        phase=existing.phase,
                        delta_w=-existing.estimated_w,
                        name=existing.name,
                        confidence=confidence or existing.confidence,
                        reasons=reasons,
                        linked_entity_id=entity_id,
                        attribution=f"sensor:{entity_id}",
                        source="sensor",
                        detected_ts=ts,
                        payload={
                            "entity_id": entity_id,
                            "explanation": note.get("explanation", ""),
                        },
                    )
        if changed:
            self._update_virtual_powers(ts)
        for vm_key, watts, started_ts in backfills:
            if vm_key in self._virtual_meters:
                duration = max(0.0, ts - started_ts)
                if duration > 0:
                    self._adjust_vm_energy(
                        vm_key, watts * duration / 3_600_000.0
                    )

    # ------------------------------------------------------------- edge processing
    def _handle_edges(self, edges: list[PowerEdge], now_ts: float) -> None:
        for edge in edges:
            self._stats["edges_detected"] += 1
            # Online sub-meter phase discovery uses every detected phase edge.
            self.reconciler.observe_phase_delta(edge.ts, edge.phase, edge.delta_w)

            if self.reconciler.attribute_edge(edge):
                self._stats["edges_attributed_submeter"] += 1
                continue

            claim = self.fusion.observe_edge(edge)
            if claim is not None:
                self._stats["edges_attributed_sensor"] += 1
                edge.attribution = f"sensor:{claim['entity_id']}"
                edge.sensor_entity_id = claim["entity_id"]
                self.reconciler.accept_residual_change(edge.phase, now_ts=now_ts)
                self._handle_sensor_claim(edge, claim, now_ts)
                continue

            self._stats["edges_unexplained"] += 1
            self.reconciler.accept_residual_change(edge.phase, now_ts=now_ts)
            if edge.delta_w > 0:
                self._process_unexplained_on(edge, now_ts)
            elif edge.delta_w < 0:
                self._process_unexplained_off(edge, now_ts)

    def _handle_sensor_claim(
        self, edge: PowerEdge, claim: dict[str, Any], now_ts: float
    ) -> None:
        entity_id = claim["entity_id"]
        key = f"sensor:{entity_id}"
        friendly = claim.get("friendly_name") or claim.get("model", {}).get("name") or entity_id
        phase = normalize_phase(claim.get("phase") or edge.phase)
        estimated_w = float(claim.get("estimated_w") or abs(edge.delta_w))
        confidence = float(claim.get("confidence") or 0.0)
        reasons = list(claim.get("reasons") or [])
        existing = self._active_loads.get(key)

        if claim.get("active", True):
            prior_claimed = self._update_event_for_edge_claim(
                edge.id,
                attribution=f"sensor:{entity_id}",
                source="sensor",
                name=friendly,
                linked_entity_id=entity_id,
                confidence=confidence,
                reasons=reasons,
            )
            if existing is None:
                load = ActiveLoad(
                    load_id=key,
                    name=friendly,
                    source="sensor",
                    phase=phase,
                    estimated_w=estimated_w,
                    confidence=confidence,
                    started_ts=edge.ts,
                    reasons=reasons,
                    cluster_id=None,
                    entity_id=entity_id,
                    edge_id=edge.id,
                    category="sensor",
                )
                self._active_loads[key] = load
                self._update_virtual_powers(now_ts)
                vm_key = f"sensor:{entity_id}"
                if vm_key in self._virtual_meters:
                    self._adjust_vm_energy(
                        vm_key,
                        estimated_w * max(0.0, now_ts - edge.ts) / 3_600_000.0,
                    )
                if not prior_claimed:
                    self._emit_event(
                        edge.ts,
                        "load_on",
                        phase=phase,
                        delta_w=estimated_w,
                        name=friendly,
                        confidence=confidence,
                        reasons=reasons,
                        linked_entity_id=entity_id,
                        attribution=f"sensor:{entity_id}",
                        source="sensor",
                        pf=edge.pf,
                        inrush_ratio=edge.inrush_ratio,
                        detected_ts=now_ts,
                        payload={
                            "edge_id": edge.id,
                            "edge_ts": edge.ts,
                            "explanation": claim.get("explanation", ""),
                            "entity_id": entity_id,
                        },
                    )
            else:
                existing.estimated_w = estimated_w
                existing.confidence = confidence
                existing.reasons = reasons
                if not existing.edge_id:
                    existing.edge_id = edge.id
                    existing.started_ts = min(existing.started_ts, edge.ts)
                self._update_virtual_powers(now_ts)
        else:
            existing = self._active_loads.pop(key, None)
            prior_claimed = False
            if existing is not None:
                prior_claimed = any(
                    ev.payload.get("edge_id") == edge.id and ev.source == "sensor"
                    for ev in reversed(self._events)
                )
                if not prior_claimed:
                    self._emit_event(
                        edge.ts,
                        "load_off",
                        phase=existing.phase,
                        delta_w=-existing.estimated_w,
                        name=existing.name,
                        confidence=confidence or existing.confidence,
                        reasons=reasons,
                        linked_entity_id=entity_id,
                        attribution=f"sensor:{entity_id}",
                        source="sensor",
                        pf=edge.pf,
                        detected_ts=now_ts,
                        payload={
                            "edge_id": edge.id,
                            "explanation": claim.get("explanation", ""),
                            "entity_id": entity_id,
                        },
                    )
            self._update_virtual_powers(now_ts)

    def _try_merge_multiphase_on(self, edge: PowerEdge, now_ts: float) -> PowerEdge | None:
        """Merge simultaneous balanced ON edges across distinct phases (e.g. 3-phase EV/HP)."""
        if (
            self.config.topology != "3_phase"
            or self.config.multiphase_window_s <= 0
            or edge.delta_w <= 0
        ):
            return None
        phase = normalize_phase(edge.phase)
        if phase not in ("a", "b", "c"):
            return None
        w_new = abs(edge.delta_w)
        matched_loads: list[tuple[str, ActiveLoad, PowerEdge]] = []
        active_edges = {e.id: e for e in self.pairer.active_on_edges()}
        for load_id, load in list(self._active_loads.items()):
            if not load_id.startswith("edge:") or not load.edge_id:
                continue
            existing_phases = set(load.phases or phase_components(load.phase))
            if not existing_phases or phase in existing_phases:
                continue
            if abs(load.started_ts - edge.ts) > self.config.multiphase_window_s:
                continue
            per_phase_w = load.estimated_w / max(1, len(existing_phases))
            ratio = min(w_new, per_phase_w) / max(w_new, per_phase_w, 1.0)
            if ratio < 0.65:
                continue
            orig_edge = active_edges.get(load.edge_id)
            if orig_edge is not None:
                matched_loads.append((load_id, load, orig_edge))

        if not matched_loads:
            return None

        combined_phases: set[str] = {phase}
        total_w = edge.delta_w
        total_var = edge.delta_var or 0.0
        min_ts = edge.ts
        max_inrush = edge.inrush_ratio or 1.0
        max_rise = edge.rise_time_s or 0.0
        pf_vals = [edge.pf] if edge.pf is not None else []

        for load_id, load, orig_edge in matched_loads:
            self._active_loads.pop(load_id, None)
            self.pairer.cancel_edge(orig_edge.id)
            if load.cluster_id:
                vm_key = f"cluster:{load.cluster_id}"
                if vm_key in self._virtual_meters:
                    self._adjust_vm_energy(
                        vm_key,
                        -load.estimated_w * max(0.0, now_ts - load.started_ts) / 3_600_000.0,
                    )
            combined_phases.update(load.phases or phase_components(load.phase))
            total_w += orig_edge.delta_w
            total_var += orig_edge.delta_var or 0.0
            min_ts = min(min_ts, orig_edge.ts)
            max_inrush = max(max_inrush, orig_edge.inrush_ratio or 1.0)
            max_rise = max(max_rise, orig_edge.rise_time_s or 0.0)
            if orig_edge.pf is not None:
                pf_vals.append(orig_edge.pf)

        ordered_phases = sorted(combined_phases)
        canonical_phase = "".join(ordered_phases)
        combined_pf = sum(pf_vals) / len(pf_vals) if pf_vals else None
        return PowerEdge(
            id=f"mp_{edge.id}",
            ts=min_ts,
            phase=canonical_phase,
            delta_w=round(total_w, 3),
            delta_var=round(total_var, 3),
            pf=combined_pf,
            inrush_ratio=max_inrush,
            rise_time_s=max_rise,
            pre_w=edge.pre_w,
            post_w=edge.post_w,
            attribution="unexplained",
            detected_ts=edge.detected_ts or now_ts,
            phases=ordered_phases,
        )

    def _try_merge_multiphase_off(self, edge: PowerEdge, now_ts: float) -> tuple[bool, PowerEdge | None]:
        """Accumulate constituent phase OFF edges for an active multi-phase load.

        Returns ``(consumed, combined_off_edge)``.
        """
        if self.config.topology != "3_phase" or edge.delta_w >= 0:
            return False, None
        phase = normalize_phase(edge.phase)
        if phase not in ("a", "b", "c"):
            return False, None

        # Find an active multi-phase load containing this phase with matching per-phase watts.
        target_load: ActiveLoad | None = None
        for load in self._active_loads.values():
            if not load.load_id.startswith("edge:") or not load.edge_id:
                continue
            phases = load.phases or phase_components(load.phase)
            if len(phases) < 2 or phase not in phases:
                continue
            per_phase_w = load.estimated_w / len(phases)
            if abs(abs(edge.delta_w) - per_phase_w) <= max(50.0, 0.35 * per_phase_w):
                target_load = load
                break

        if target_load is None:
            return False, None

        bucket = self._pending_multiphase_off.setdefault(target_load.load_id, [])
        # Drop stale fragments from earlier unrelated attempts.
        bucket[:] = [
            e
            for e in bucket
            if abs(e.ts - edge.ts) <= max(self.config.multiphase_window_s * 2.5, 10.0)
            and normalize_phase(e.phase) != phase
        ]
        bucket.append(edge)
        expected_phases = set(target_load.phases or phase_components(target_load.phase))
        seen_phases = {normalize_phase(e.phase) for e in bucket}
        if expected_phases <= seen_phases:
            self._pending_multiphase_off.pop(target_load.load_id, None)
            ordered = sorted(expected_phases)
            pf_vals = [e.pf for e in bucket if e.pf is not None]
            combined = PowerEdge(
                id=f"mp_{edge.id}",
                ts=min(e.ts for e in bucket),
                phase="".join(ordered),
                delta_w=round(sum(e.delta_w for e in bucket), 3),
                delta_var=round(sum(e.delta_var or 0.0 for e in bucket), 3),
                pf=(sum(pf_vals) / len(pf_vals)) if pf_vals else None,
                inrush_ratio=1.0,
                rise_time_s=max(e.rise_time_s or 0.0 for e in bucket),
                pre_w=edge.pre_w,
                post_w=edge.post_w,
                attribution="unexplained",
                detected_ts=edge.detected_ts or now_ts,
                phases=ordered,
            )
            return True, combined
        return True, None

    def _process_unexplained_on(self, edge: PowerEdge, now_ts: float) -> None:
        merged_edge = self._try_merge_multiphase_on(edge, now_ts)
        if merged_edge is not None:
            edge = merged_edge
        clusters = self.clusterer.clusters()
        cues = self.fusion.active_cues(now_ts)
        guesses = self.classifier.classify_edge(
            edge,
            clusters=clusters,
            sensor_models=list(self.fusion.models().values()),
            cues=cues,
            occupancy_mode=self.fusion.occupancy_mode,
            now_ts=now_ts,
        )
        matched_cluster = self.clusterer.match_edge(edge)
        top = guesses[0] if guesses else None

        if matched_cluster is not None and matched_cluster.confirmed:
            # User-confirmed clusters take precedence for linkage/tracking; if
            # the classifier put another candidate first, re-rank the confirmed
            # guess to the top with its calibrated probability floor.
            confirmed_guess = next(
                (g for g in guesses if g.cluster_id == matched_cluster.cluster_id),
                None,
            )
            if confirmed_guess is not None and top is not None and confirmed_guess is not top:
                confirmed_guess.confidence = max(
                    confirmed_guess.confidence, round(top.confidence * 0.85, 4)
                )
                top = confirmed_guess
            elif confirmed_guess is None:
                top = ApplianceGuess(
                    name=matched_cluster.name,
                    confidence=0.7,
                    source="confirmed_cluster",
                    phase=edge.phase,
                    reasons=[
                        f"Confirmed cluster: {matched_cluster.name}",
                        f"~{matched_cluster.mean_w:.0f} W match",
                        f"Phase {normalize_phase(edge.phase).upper()}",
                    ],
                    cluster_id=matched_cluster.cluster_id,
                    estimated_w=matched_cluster.mean_w,
                    category=matched_cluster.category,
                )
                guesses = [top] + guesses[:2]
            if top is not None and top.source == "confirmed_cluster":
                matched = next(
                    (c for c in clusters if c.cluster_id == matched_cluster.cluster_id),
                    matched_cluster,
                )
                top.cluster_id = matched.cluster_id
                top.name = matched.name

        if top is None:
            source = "unknown"
            name = f"Unknown load {normalize_phase(edge.phase).upper()} ~{round(edge.delta_w)} W"
            confidence = 0.0
            reasons = [
                f"+{round(edge.delta_w)} W",
                f"Phase {normalize_phase(edge.phase).upper()}",
                "No confident signature match",
            ]
            cluster_id = matched_cluster.cluster_id if matched_cluster else None
            category = "unknown"
            entity_id = None
        else:
            source_map = {
                "confirmed_cluster": "confirmed",
                "unconfirmed_cluster": "cluster",
                "sensor_model": "sensor",
                "catalog": "signature",
                "unknown": "unknown",
            }
            source = source_map.get(top.source, "signature")
            name = top.name
            confidence = top.confidence
            reasons = top.reasons
            cluster_id = matched_cluster.cluster_id if matched_cluster else top.cluster_id
            category = top.category
            entity_id = top.entity_id

        load = ActiveLoad(
            load_id=f"edge:{edge.id}",
            name=name,
            source=source,
            phase=normalize_phase(edge.phase),
            estimated_w=abs(edge.delta_w),
            confidence=confidence,
            started_ts=edge.ts,
            reasons=reasons,
            cluster_id=cluster_id,
            entity_id=entity_id,
            edge_id=edge.id,
            category=category,
            phases=list(edge.phases or phase_components(edge.phase)),
        )
        self._active_loads[load.load_id] = load
        self.pairer.observe(edge)
        self._update_virtual_powers(now_ts)
        if cluster_id:
            vm_key = f"cluster:{cluster_id}"
            if vm_key in self._virtual_meters:
                self._adjust_vm_energy(
                    vm_key,
                    load.estimated_w * max(0.0, now_ts - edge.ts) / 3_600_000.0,
                )
        self._emit_event(
            edge.ts,
            "load_on",
            phase=edge.phase,
            delta_w=edge.delta_w,
            name=name,
            confidence=confidence,
            reasons=reasons,
            top_guesses=[g.to_dict() for g in guesses],
            cluster_id=cluster_id,
            linked_entity_id=entity_id,
            attribution="unexplained",
            pf=edge.pf,
            inrush_ratio=edge.inrush_ratio,
            source=source,
            detected_ts=now_ts,
            payload={
                "edge_id": edge.id,
                "edge_ts": edge.ts,
                "category": category,
                "explanation": reasons[0] if reasons else "",
            },
        )

    def _process_unexplained_off(self, edge: PowerEdge, now_ts: float) -> None:
        consumed, combined_off = self._try_merge_multiphase_off(edge, now_ts)
        if consumed:
            if combined_off is None:
                return
            edge = combined_off
        cycle = self.pairer.observe(edge)
        if cycle is None:
            self._emit_event(
                edge.ts,
                "load_off",
                phase=edge.phase,
                delta_w=edge.delta_w,
                name="Unmatched OFF edge",
                confidence=0.0,
                reasons=[f"{round(edge.delta_w)} W", "No matching active ON edge"],
                source="unknown",
                detected_ts=now_ts,
                payload={"edge_id": edge.id, "edge_ts": edge.ts, "unmatched": True},
            )
            return

        self._stats["cycles_completed"] += 1
        active = self._active_loads.pop(f"edge:{cycle.on_edge_id}", None)
        observed_cluster = self.clusterer.observe_cycle(cycle)
        was_new_cluster = observed_cluster.count == 1
        cycle.cluster_id = observed_cluster.cluster_id

        clusters = self.clusterer.clusters()
        cues = self.fusion.active_cues(now_ts)
        guesses = self.classifier.classify_cycle(
            cycle,
            None,
            clusters=clusters,
            sensor_models=list(self.fusion.models().values()),
            cues=cues,
            occupancy_mode=self.fusion.occupancy_mode,
            now_ts=now_ts,
        )
        top = guesses[0] if guesses else None

        # Confirmed cluster name should remain the canonical event label.
        if observed_cluster.confirmed:
            event_name = observed_cluster.name
        elif active is not None:
            event_name = active.name
        elif top is not None:
            event_name = top.name
        else:
            event_name = observed_cluster.name
        confidence = top.confidence if top else 0.0
        reasons = list(top.reasons) if top else [
            f"{round(cycle.steady_w)} W",
            f"Duration {cycle.duration_s:.0f} s",
            f"Cluster {observed_cluster.cluster_id}",
        ]
        if active is not None:
            reasons = list(active.reasons) + [
                r for r in reasons if r not in active.reasons
            ]

        # If the active load belonged to a promoted virtual meter, remove the
        # settle-delay overcount (we integrated power through now_ts above).
        if active is not None and active.cluster_id:
            vm_key = f"cluster:{active.cluster_id}"
            if vm_key in self._virtual_meters:
                self._adjust_vm_energy(
                    vm_key,
                    -active.estimated_w * max(0.0, now_ts - edge.ts) / 3_600_000.0,
                )
        self._update_virtual_powers(now_ts)

        self._emit_event(
            edge.ts,
            "load_off",
            phase=edge.phase,
            delta_w=edge.delta_w,
            name=event_name,
            confidence=confidence,
            reasons=reasons,
            top_guesses=[g.to_dict() for g in guesses],
            cluster_id=observed_cluster.cluster_id,
            linked_entity_id=top.entity_id if top else None,
            attribution="unexplained",
            pf=edge.pf,
            inrush_ratio=edge.inrush_ratio,
            source=active.source if active is not None else (top.source if top else "unknown"),
            detected_ts=now_ts,
            payload={
                "edge_id": edge.id,
                "edge_ts": edge.ts,
                "cycle_id": cycle.id,
                "on_edge_id": cycle.on_edge_id,
                "duration_s": cycle.duration_s,
                "steady_w": cycle.steady_w,
                "cluster_id": observed_cluster.cluster_id,
            },
        )

        if was_new_cluster:
            self._emit_event(
                cycle.end_ts,
                "load_discovered",
                phase=cycle.phase,
                delta_w=cycle.steady_w,
                name=observed_cluster.name,
                confidence=confidence,
                reasons=[
                    f"New recurring load candidate: ~{cycle.steady_w:.0f} W",
                    f"Phase {normalize_phase(cycle.phase).upper()}",
                    f"Duration {cycle.duration_s:.0f} s",
                ] + (top.reasons[:2] if top else []),
                top_guesses=[g.to_dict() for g in guesses],
                cluster_id=observed_cluster.cluster_id,
                linked_entity_id=top.entity_id if top else None,
                source="discovery",
                detected_ts=now_ts,
                payload={
                    "cycle_id": cycle.id,
                    "cluster_id": observed_cluster.cluster_id,
                    "mean_w": observed_cluster.mean_w,
                    "category": observed_cluster.suggested_category,
                },
            )

    # ------------------------------------------------------------------ tick/flush
    def _reconcile_active_loads_with_residual(self, now_ts: float) -> None:
        """Expire stale edge-based active loads that violate physical power conservation."""
        if not self._active_loads:
            self._conservation_deficit_since.clear()
            return
        has_phases = any(p in self._latest_readings for p in ("a", "b", "c"))
        check_phases = (
            [p for p in ("a", "b", "c") if p in self._latest_readings]
            if has_phases
            else (["total"] if "total" in self._latest_readings else [])
        )
        grace_s = max(self.config.residual_hold_s * 2.0, 60.0)
        for phase in check_phases:
            if self.detector.has_pending(phase):
                self._conservation_deficit_since.pop(phase, None)
                continue
            phase_edge_loads: list[tuple[ActiveLoad, float]] = []
            for load in self._active_loads.values():
                if not load.load_id.startswith("edge:"):
                    continue
                if phase == "total":
                    phase_edge_loads.append((load, max(0.0, load.estimated_w)))
                else:
                    parts = load.phases or phase_components(load.phase)
                    if phase in parts:
                        phase_edge_loads.append(
                            (load, max(0.0, load.estimated_w) / max(1, len(parts)))
                        )
            if not phase_edge_loads:
                self._conservation_deficit_since.pop(phase, None)
                continue
            expected_w = sum(w for _, w in phase_edge_loads)
            actual_residual = max(0.0, self.reconciler.residual_power(phase, now_ts=now_ts))
            margin = max(50.0, 0.25 * expected_w)
            if actual_residual + margin < expected_w:
                since = self._conservation_deficit_since.get(phase)
                if since is None:
                    self._conservation_deficit_since[phase] = now_ts
                    continue
                if now_ts - since < grace_s:
                    continue
                # Expire oldest stale edge-based loads until remaining loads fit.
                phase_edge_loads.sort(key=lambda item: item[0].started_ts)
                remaining_w = expected_w
                for load, share_w in phase_edge_loads:
                    if actual_residual + max(50.0, 0.25 * remaining_w) >= remaining_w:
                        break
                    if now_ts - load.started_ts < grace_s:
                        continue
                    removed = self._active_loads.pop(load.load_id, None)
                    if removed is None:
                        continue
                    if removed.edge_id:
                        self.pairer.cancel_edge(removed.edge_id)
                    self._pending_multiphase_off.pop(load.load_id, None)
                    remaining_w -= share_w
                    self._emit_event(
                        now_ts,
                        "load_off",
                        phase=removed.phase,
                        delta_w=-removed.estimated_w,
                        name=removed.name,
                        confidence=removed.confidence,
                        reasons=["Expired: phase power returned to baseline"],
                        cluster_id=removed.cluster_id,
                        linked_entity_id=removed.entity_id,
                        source=removed.source,
                        detected_ts=now_ts,
                        payload={
                            "edge_id": removed.edge_id,
                            "expired_conservation": True,
                        },
                    )
                self._conservation_deficit_since.pop(phase, None)
            else:
                self._conservation_deficit_since.pop(phase, None)

    def tick(self, now_ts: float) -> list[PowerEdge]:
        """Periodic engine tick: settle edges, reconcile lag, expire cues, integrate."""
        now_ts = float(now_ts)
        self._integrate_to(now_ts)
        emitted: list[PowerEdge] = []
        detector_edges = self.detector.tick(now_ts)
        if detector_edges:
            emitted.extend(detector_edges)
            self._handle_edges(detector_edges, now_ts=now_ts)
        reattributed = self.reconciler.reconcile_recent_edges(now_ts)
        if reattributed:
            self._handle_reattributed_edges(reattributed, now_ts=now_ts)
        self.fusion.prune(now_ts)
        # Feed phase residuals to continuous numeric modulation regression (rate-limited to 30s).
        has_phases = any(p in self._latest_readings for p in ("a", "b", "c"))
        res_phases = (
            [p for p in ("a", "b", "c") if p in self._latest_readings]
            if has_phases
            else (["total"] if "total" in self._latest_readings else [])
        )
        if res_phases:
            phase_residuals = {
                p: max(0.0, self.reconciler.residual_power(p, now_ts=now_ts))
                for p in res_phases
            }
            updated_eids = self.fusion.observe_residual(now_ts, phase_residuals)
            for eid in updated_eids:
                est = self.fusion.current_estimate(eid)
                if est is None:
                    continue
                load_key = f"sensor:{eid}"
                existing = self._active_loads.get(load_key)
                if existing is None:
                    self._active_loads[load_key] = ActiveLoad(
                        load_id=load_key,
                        name=str(est.get("name") or eid),
                        source="sensor",
                        phase=normalize_phase(est.get("phase") or "total"),
                        estimated_w=float(est["estimated_w"]),
                        confidence=float(est["confidence"]),
                        started_ts=now_ts,
                        reasons=list(est.get("reasons") or []),
                        entity_id=eid,
                        category="sensor",
                    )
                else:
                    existing.estimated_w = float(est["estimated_w"])
                    existing.confidence = float(est["confidence"])
                    existing.phase = normalize_phase(est.get("phase") or existing.phase)
        pruned_edge_ids = self.pairer.prune(now_ts)
        for edge_id in pruned_edge_ids:
            load_key = f"edge:{edge_id}"
            self._active_loads.pop(load_key, None)
            self._pending_multiphase_off.pop(load_key, None)
        self._reconcile_active_loads_with_residual(now_ts)
        self._update_virtual_powers(now_ts)
        return emitted

    def flush(self, now_ts: float | None = None) -> list[PowerEdge]:
        """Force-finalize pending settling edges (end of offline replay)."""
        edge_ts = float(now_ts) if now_ts is not None else (self._last_clock or 0.0)
        if now_ts is not None:
            self._integrate_to(edge_ts)
        edges = self.detector.flush(edge_ts if now_ts is not None else None)
        if edges:
            self._handle_edges(edges, now_ts=edge_ts)
        self._update_virtual_powers(edge_ts)
        return edges

    # ------------------------------------------------------------------ workflows
    def label_cluster(
        self,
        cluster_id: str,
        name: str,
        *,
        category: str | None = None,
        track_energy: bool | None = None,
        linked_entity_id: str | None = None,
        now_ts: float | None = None,
    ) -> LearnedCluster | None:
        existing = self.clusterer.get_cluster(cluster_id)
        if existing is None:
            return None
        was_tracked = existing.track_energy
        prior = get_prior(name.lower(), self.config.region) or get_prior(
            str(name).lower().replace(" ", "_"), self.config.region
        )
        if category is None and prior is not None:
            category = prior.category
        if track_energy is None:
            track_energy = was_tracked
        cluster = self.clusterer.label_cluster(
            cluster_id,
            name,
            category=category,
            track_energy=track_energy,
            linked_entity_id=linked_entity_id,
            confirmed=True,
        )
        if cluster is not None:
            self._sync_cluster_vm(cluster, now_ts)
            self._update_virtual_powers(now_ts)
        return cluster

    def promote_cluster(
        self,
        cluster_id: str,
        track_energy: bool = True,
        *,
        now_ts: float | None = None,
    ) -> LearnedCluster | None:
        cluster = self.clusterer.promote_cluster(cluster_id, track_energy)
        if cluster is None:
            return None
        self._sync_cluster_vm(cluster, now_ts)
        self._update_virtual_powers(now_ts)
        return cluster

    def unpromote_cluster(self, cluster_id: str) -> LearnedCluster | None:
        cluster = self.clusterer.unpromote_cluster(cluster_id)
        if cluster is not None:
            self._sync_cluster_vm(cluster)
        return cluster

    def merge_clusters(
        self,
        source_id: str,
        target_id: str,
        *,
        now_ts: float | None = None,
    ) -> LearnedCluster | None:
        source_vm = self._virtual_meters.get(f"cluster:{source_id}")
        target = self.clusterer.merge_clusters(source_id, target_id)
        if target is None:
            return None
        if source_vm is not None:
            source_energy = float(source_vm.get("energy_kwh", 0.0))
            target_key = f"cluster:{target.cluster_id}"
            if target.track_energy:
                target_vm = self._ensure_virtual_meter(
                    target_key,
                    target.name,
                    "cluster",
                    cluster_id=target.cluster_id,
                    now_ts=now_ts,
                )
                target_vm["energy_kwh"] = round(
                    float(target_vm.get("energy_kwh", 0.0)) + source_energy, 9
                )
            self._remove_virtual_meter(f"cluster:{source_id}")
        self._sync_cluster_vm(target, now_ts)
        self._update_virtual_powers(now_ts)
        return target

    def dismiss_cluster(self, cluster_id: str) -> bool:
        cluster = self.clusterer.get_cluster(cluster_id)
        if cluster is None:
            return False
        self._remove_virtual_meter(f"cluster:{cluster_id}")
        return self.clusterer.dismiss_cluster(cluster_id)

    def confirm_event(
        self,
        event_id: str,
        *,
        label: str | None = None,
        correct: bool | None = None,
        cluster_id: str | None = None,
        name: str | None = None,
        track_energy: bool | None = None,
        now_ts: float | None = None,
    ) -> PowerSpyEvent | None:
        event = self._find_event(event_id)
        if event is None:
            return None
        target_cluster = cluster_id or event.cluster_id
        top_guess = event.top_guesses[0] if event.top_guesses else None
        top_prior_id = top_guess.get("prior_id") if isinstance(top_guess, dict) else None
        event.feedback = {
            "label": label,
            "correct": correct,
            "cluster_id": target_cluster,
            "timestamp": self._now(now_ts),
        }
        if target_cluster:
            cluster = self.clusterer.get_cluster(target_cluster)
            if cluster is not None:
                if correct is False and not (name or label):
                    cluster.negative_feedback += 1
                    if top_prior_id:
                        self.classifier.record_prior_feedback(str(top_prior_id), -0.5)
                elif name or label:
                    self.label_cluster(
                        target_cluster,
                        name or label or cluster.name,
                        category=None,
                        track_energy=track_energy if track_energy is not None else cluster.track_energy,
                        now_ts=now_ts,
                    )
                elif correct:
                    cluster.negative_feedback = max(0, cluster.negative_feedback - 1)
                    self.clusterer.label_cluster(
                        target_cluster,
                        cluster.name,
                        category=cluster.category,
                        track_energy=track_energy if track_energy is not None else cluster.track_energy,
                        confirmed=True,
                    )
                    self._sync_cluster_vm(cluster, now_ts)
                    if top_prior_id:
                        self.classifier.record_prior_feedback(str(top_prior_id), 0.25)
                if track_energy is True:
                    self.promote_cluster(target_cluster, True, now_ts=now_ts)
        else:
            if name or label:
                desired_name = str(name or label)
                prior = get_prior(desired_name.lower(), self.config.region) or get_prior(
                    desired_name.lower().replace(" ", "_"), self.config.region
                )
                created = self.clusterer.create_confirmed_cluster(
                    name=desired_name,
                    phase=event.phase,
                    watts=max(abs(event.delta_w), 1.0),
                    pf=event.pf,
                    duration_s=float(event.payload.get("duration_s") or 300.0),
                    category=prior.category if prior else "unknown",
                    track_energy=bool(track_energy),
                    linked_entity_id=event.linked_entity_id,
                    ts=event.ts,
                )
                event.cluster_id = created.cluster_id
                event.feedback["cluster_id"] = created.cluster_id
                self._sync_cluster_vm(created, now_ts)
                self._update_virtual_powers(now_ts)
            elif correct is False and top_prior_id:
                self.classifier.record_prior_feedback(str(top_prior_id), -0.5)
            elif correct is True and top_prior_id:
                self.classifier.record_prior_feedback(str(top_prior_id), 0.25)
        return event

    def promote_sensor_model(
        self,
        entity_id: str,
        promoted: bool = True,
        *,
        name: str | None = None,
        now_ts: float | None = None,
    ) -> SensorPowerModel | None:
        model = self.fusion.promote_model(entity_id, promoted, name)
        if model is None:
            return None
        self._sync_sensor_vm(model, now_ts)
        self._update_virtual_powers(now_ts)
        return model

    def dismiss_sensor_model(
        self,
        entity_id: str,
        dismissed: bool = True,
        *,
        now_ts: float | None = None,
    ) -> SensorPowerModel | None:
        model = self.fusion.dismiss_model(entity_id, dismissed)
        if model is None:
            return None
        if dismissed:
            self._active_loads.pop(f"sensor:{entity_id}", None)
            self._remove_virtual_meter(f"sensor:{entity_id}")
        self._update_virtual_powers(now_ts)
        return model

    def pin_submeter_phase(self, submeter_id: str, phase: str | None) -> dict[str, Any]:
        state = self.reconciler.pin_phase(submeter_id, phase)
        return state.to_dict()

    # Alias matching service naming.
    promote_sensor_link = promote_sensor_model

    # ------------------------------------------------------------------ queries
    def recent_events(self, limit: int | None = None) -> list[dict[str, Any]]:
        events = self._events[-limit:] if limit else self._events
        return [event.to_dict() for event in events]

    def cluster_list(self) -> list[dict[str, Any]]:
        return self.clusterer.cluster_stats()

    def sensor_model_list(self) -> list[dict[str, Any]]:
        return self.fusion.sensor_models()

    def snapshot_power_breakdown(
        self, now_ts: float | None = None
    ) -> dict[str, dict[str, float]]:
        """Return per-phase/total breakdown used by snapshot and energy stats."""
        ts = self._now(now_ts)
        all_loads = list(self._active_loads.values())
        result: dict[str, dict[str, float]] = {}

        def phase_loads(phase: str) -> list[ActiveLoad]:
            if phase == "total":
                return all_loads
            matched: list[ActiveLoad] = []
            for load in all_loads:
                p = normalize_phase(load.phase)
                if p == phase:
                    matched.append(load)
                else:
                    parts = load.phases or phase_components(p)
                    if len(parts) > 1 and phase in parts:
                        share = ActiveLoad(
                            load_id=load.load_id,
                            name=load.name,
                            source=load.source,
                            phase=phase,
                            estimated_w=load.estimated_w / len(parts),
                            confidence=load.confidence,
                            started_ts=load.started_ts,
                            reasons=load.reasons,
                            cluster_id=load.cluster_id,
                            entity_id=load.entity_id,
                            edge_id=load.edge_id,
                            virtual_key=load.virtual_key,
                            category=load.category,
                            phases=[phase],
                        )
                        matched.append(share)
            return matched

        has_phases = any(p in self._latest_readings for p in ("a", "b", "c"))
        phase_names = ["total"]
        if has_phases:
            phase_names += [
                p
                for p in ("a", "b", "c")
                if p in self._latest_readings or p in self.reconciler._aggregate
            ]

        for phase in phase_names:
            if phase == "total":
                if "total" in self._latest_readings:
                    aggregate_w = self._latest_readings["total"].active_w
                elif has_phases:
                    aggregate_w = sum(
                        self._latest_readings[p].active_w
                        for p in ("a", "b", "c")
                        if p in self._latest_readings
                    )
                else:
                    aggregate_w = self.reconciler.latest_aggregate("total")
            else:
                if phase in self._latest_readings:
                    aggregate_w = self._latest_readings[phase].active_w
                else:
                    aggregate_w = self.reconciler.latest_aggregate(phase)
            submetered_w = max(0.0, self.reconciler.submetered_power(
                None if phase == "total" else phase
            ))
            residual = self.reconciler.residual_power(
                "total" if phase == "total" else phase, now_ts=ts
            )
            loads = phase_loads(phase)
            inferred, guessed, unexplained = self._split_residual(residual, loads)
            result[phase] = {
                "aggregate_w": round(aggregate_w, 3),
                "submetered_w": round(submetered_w, 3),
                "residual_w": round(residual, 3),
                "inferred_w": round(inferred, 3),
                "guessed_w": round(guessed, 3),
                "unexplained_w": round(unexplained, 3),
            }
        return result

    def get_snapshot(self, now_ts: float | None = None) -> DisaggregationSnapshot:
        ts = self._now(now_ts)
        breakdown = self.snapshot_power_breakdown(ts)
        total = breakdown.get("total", {})
        per_phase: dict[str, dict[str, Any]] = {}
        for phase, values in breakdown.items():
            total_agg = values.get("aggregate_w", 0.0)
            explained = (
                clamp(
                    (
                        values.get("submetered_w", 0.0)
                        + values.get("inferred_w", 0.0)
                        + values.get("guessed_w", 0.0)
                    )
                    / total_agg
                    * 100.0,
                    0.0,
                    100.0,
                )
                if total_agg > 0
                else 0.0
            )
            item = dict(values)
            item["percent_explained"] = round(explained, 2)
            per_phase[phase] = item

        total_agg = total.get("aggregate_w", 0.0)
        top_explained = per_phase.get("total", {}).get("percent_explained", 0.0)

        loads_sorted = sorted(
            self._active_loads.values(),
            key=lambda load: (-load.estimated_w, load.started_ts),
        )
        virtual = {
            key: {
                "key": key,
                "name": vm.get("name", key),
                "slug": vm.get("slug", slugify(vm.get("name", key))),
                "source": vm.get("source", ""),
                "cluster_id": vm.get("cluster_id"),
                "entity_id": vm.get("entity_id"),
                "power_w": round(float(vm.get("power_w", 0.0)), 3),
                "energy_kwh": round(float(vm.get("energy_kwh", 0.0)), 6),
                "active": bool(vm.get("active", False)),
                "created_ts": vm.get("created_ts"),
                "updated_ts": vm.get("updated_ts"),
            }
            for key, vm in self._virtual_meters.items()
        }
        stats: dict[str, Any] = dict(self._stats)
        stats["events"] = len(self._events)
        stats["clusters"] = len(self.clusterer.clusters())
        stats["confirmed_clusters"] = sum(
            1 for c in self.clusterer.clusters() if c.confirmed
        )
        stats["sensor_models"] = len(self.fusion.models())
        stats["virtual_meters"] = len(self._virtual_meters)
        stats["submeter_exceeds_total"] = bool(
            total_agg >= 0.0 and total.get("submetered_w", 0.0) > total_agg + 50.0
        )
        stats["energy_kwh"] = {
            key: round(value, 6) for key, value in self._energy_kwh.items()
        }

        return DisaggregationSnapshot(
            ts=ts,
            total_w=round(total_agg, 3),
            submetered_w=total.get("submetered_w", 0.0),
            inferred_w=total.get("inferred_w", 0.0),
            guessed_w=total.get("guessed_w", 0.0),
            unexplained_w=total.get("unexplained_w", 0.0),
            residual_w=total.get("residual_w", 0.0),
            per_phase=per_phase,
            active_loads=[load.to_dict() for load in loads_sorted],
            active_cues=[cue.to_dict() for cue in self.fusion.active_cues(ts)],
            last_event=self._events[-1].to_dict() if self._events else None,
            occupancy_mode=self.fusion.occupancy_mode,
            percent_explained=top_explained,
            virtual_meters=virtual,
            stats=stats,
        )

    # --------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "config": self.config.to_dict(),
            "detector": self.detector.to_dict(),
            "reconciler": self.reconciler.to_dict(),
            "fusion": self.fusion.to_dict(),
            "pairer": self.pairer.to_dict(),
            "clusterer": self.clusterer.to_dict(),
            "classifier": self.classifier.to_dict(),
            "latest_readings": {k: v.to_dict() for k, v in self._latest_readings.items()},
            "active_loads": {k: v.to_dict() for k, v in self._active_loads.items()},
            "virtual_meters": {
                k: dict(v) for k, v in self._virtual_meters.items()
            },
            "events": [event.to_dict() for event in self._events],
            "event_counter": self._event_counter,
            "last_clock": self._last_clock,
            "energy_kwh": dict(self._energy_kwh),
            "stats": dict(self._stats),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PowerSpyEngine:
        if not data:
            return cls()
        engine = cls(PowerSpyConfig.from_dict(data.get("config")))
        if "detector" in data:
            engine.detector = EdgeDetector.from_dict(data["detector"])
        if "reconciler" in data:
            engine.reconciler = SubmeterReconciler.from_dict(data["reconciler"])
        if "fusion" in data:
            engine.fusion = SensorFusion.from_dict(data["fusion"])
        if "pairer" in data:
            engine.pairer = EdgePairer.from_dict(data["pairer"])
        if "clusterer" in data:
            engine.clusterer = LoadClusterer.from_dict(data["clusterer"])
        if "classifier" in data:
            engine.classifier = BayesianClassifier.from_dict(data["classifier"])
        engine._latest_readings = {}
        for phase, reading_data in (data.get("latest_readings") or {}).items():
            reading = PhaseReading.from_dict(reading_data)
            if reading:
                engine._latest_readings[phase] = reading
        engine._active_loads = {}
        for load_id, load_data in (data.get("active_loads") or {}).items():
            load = ActiveLoad.from_dict(load_data)
            if load:
                engine._active_loads[load_id] = load
        engine._virtual_meters = {
            str(k): dict(v)
            for k, v in (data.get("virtual_meters") or {}).items()
        }
        engine._events = []
        for event_data in data.get("events", []):
            event = PowerSpyEvent.from_dict(event_data)
            if event:
                engine._events.append(event)
        engine._event_counter = int(data.get("event_counter", 0))
        engine._last_clock = data.get("last_clock")
        energy = data.get("energy_kwh") or {}
        for key in engine._energy_kwh:
            engine._energy_kwh[key] = float(energy.get(key, 0.0))
        stats = data.get("stats") or {}
        engine._stats = {
            key: int(stats.get(key, engine._stats[key])) for key in engine._stats
        }
        return engine


__all__ = ["PowerSpyConfig", "PowerSpyEngine", "slugify"]
