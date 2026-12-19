"""PowerSpy runtime coordinator: subscriptions, timer ticks and persistence."""

from __future__ import annotations

import inspect
import logging
import time
from datetime import timedelta
from typing import Any, Callable

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import (
    async_track_state_change_event,
    async_track_time_interval,
)
from homeassistant.helpers.storage import Store

from .const import (
    CONF_AUTO_WATCH,
    CONF_BATTERY_CHARGE_ENTITY,
    CONF_BATTERY_DISCHARGE_ENTITY,
    CONF_CONTEXTUAL_ENTITIES,
    CONF_EXCLUDE_ENTITIES,
    CONF_GRID_EXPORT_ENTITY,
    CONF_GRID_IMPORT_ENTITY,
    CONF_MIN_EDGE_W,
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
    CONF_PINNED_PHASES,
    CONF_RECONCILE_WINDOW_S,
    CONF_REGION,
    CONF_SENSITIVITY,
    CONF_SIDEBAR_PANEL,
    CONF_SOLAR_ENTITY,
    CONF_SUBMETERS,
    CONF_TOTAL_CURRENT,
    CONF_TOTAL_ENTITY,
    CONF_TOTAL_VOLTAGE,
    CONF_TOPOLOGY,
    CONTEXT_CATEGORIES,
    DEFAULT_MAX_CLUSTERS,
    DEFAULT_MIN_EDGE_W,
    DEFAULT_RECONCILE_BEFORE_S,
    DEFAULT_RECONCILE_WINDOW_S,
    DEFAULT_REGION,
    DEFAULT_RESIDUAL_HOLD_S,
    DEFAULT_SENSITIVITY,
    DEFAULT_SETTLING_WINDOW_S,
    DOMAIN,
    NAME,
    SIGNAL_SENSOR_MODELS_UPDATED,
    SIGNAL_STATE_UPDATED,
    SIGNAL_VIRTUAL_METERS_UPDATED,
    STORAGE_KEY,
    STORAGE_VERSION,
    TOPOLOGY_3_PHASE,
    TOPOLOGY_NET_LOAD,
    TOPOLOGY_SINGLE_PHASE,
    VERSION,
)
from .discovery import discover_entities
from .engine.electrical import (
    compute_reactive_pf,
    convert_current,
    convert_power,
    convert_voltage,
    normalize_phase,
)
from .engine.pipeline import PowerSpyConfig, PowerSpyEngine

_LOGGER = logging.getLogger(__name__)

SAVE_DEBOUNCE_S = 300.0
TICK_INTERVAL_S = 5.0

DIRECT_PHASE_KEYS = {
    CONF_TOTAL_ENTITY: "total",
    CONF_PHASE_A_ENTITY: "a",
    CONF_PHASE_B_ENTITY: "b",
    CONF_PHASE_C_ENTITY: "c",
}
INVERTER_PHASE_KEYS = {
    CONF_PHASE_A_INVERTER: "a",
    CONF_PHASE_B_INVERTER: "b",
    CONF_PHASE_C_INVERTER: "c",
}
CURRENT_KEYS = {
    CONF_TOTAL_CURRENT: "total",
    CONF_PHASE_A_CURRENT: "a",
    CONF_PHASE_B_CURRENT: "b",
    CONF_PHASE_C_CURRENT: "c",
}
VOLTAGE_KEYS = {
    CONF_TOTAL_VOLTAGE: "total",
    CONF_PHASE_A_VOLTAGE: "a",
    CONF_PHASE_B_VOLTAGE: "b",
    CONF_PHASE_C_VOLTAGE: "c",
}
NET_FLOW_KEYS = {
    CONF_GRID_IMPORT_ENTITY: "grid_import",
    CONF_GRID_EXPORT_ENTITY: "grid_export",
    CONF_SOLAR_ENTITY: "solar",
    CONF_BATTERY_CHARGE_ENTITY: "battery_charge",
    CONF_BATTERY_DISCHARGE_ENTITY: "battery_discharge",
}


def merged_entry_config(entry: ConfigEntry) -> dict[str, Any]:
    return {**(entry.data or {}), **(entry.options or {})}


def _state_attr(state: Any, key: str, default: Any = None) -> Any:
    attrs = getattr(state, "attributes", None)
    if isinstance(attrs, dict):
        return attrs.get(key, default)
    return default


def _power_w_from_state(state: Any) -> float | None:
    if state is None:
        return None
    raw = getattr(state, "state", None)
    if raw is None:
        return None
    text = str(raw).strip()
    if text.lower() in ("unavailable", "unknown", "", "none"):
        return None
    unit = _state_attr(state, "unit_of_measurement", "W") or "W"
    return convert_power(text, str(unit))


def _current_a_from_state(state: Any) -> float | None:
    if state is None:
        return None
    raw = getattr(state, "state", None)
    if raw is None:
        return None
    unit = _state_attr(state, "unit_of_measurement", "A") or "A"
    return convert_current(str(raw), str(unit))


def _voltage_v_from_state(state: Any) -> float | None:
    if state is None:
        return None
    raw = getattr(state, "state", None)
    if raw is None:
        return None
    unit = _state_attr(state, "unit_of_measurement", "V") or "V"
    return convert_voltage(str(raw), str(unit))


class PowerSpyCoordinator:
    """Owns the engine lifecycle and bridges Home Assistant state events."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.config = merged_entry_config(entry)
        self.engine = PowerSpyEngine(self._engine_config())
        entry_key = f"{STORAGE_KEY}.{entry.entry_id}" if getattr(entry, "entry_id", None) else STORAGE_KEY
        self.store = Store(hass, STORAGE_VERSION, entry_key)
        self._legacy_store = Store(hass, STORAGE_VERSION, STORAGE_KEY)
        self._listeners: list[Callable[[], Any]] = []
        self._ws_listeners: list[Callable[[dict[str, Any]], Any]] = []
        self._unsubs: list[Callable[[], Any]] = []
        self._save_task: Any = None
        self._last_save = time.time()
        self._last_ws_push = 0.0
        self._dirty = False
        self._flow_cache: dict[str, float | None] = {}
        self._phase_cache: dict[str, float | None] = {}
        self._watched_entities: list[str] = []
        self._entity_roles: dict[str, list[dict[str, Any]]] = {}
        self._entity_areas: dict[str, str] = {}
        self._submeters: set[str] = set()
        self._contextual: set[str] = set()
        self._cached_snapshot: Any = None
        self._snapshot_version: int = 0
        self._cached_snapshot_version: int = -1
        self._started = False

    def device_info(self) -> dict[str, Any]:
        return {
            "identifiers": {(DOMAIN, self.entry.entry_id)},
            "name": NAME,
            "manufacturer": NAME,
            "model": "Whole-Home Power Disaggregator",
            "sw_version": VERSION,
        }

    # ------------------------------------------------------------------ config
    def _ha_timezone(self) -> str | None:
        ha_cfg = getattr(self.hass, "config", None)
        tz = getattr(ha_cfg, "time_zone", None)
        return str(tz) if tz else None

    def _engine_config(self) -> PowerSpyConfig:
        cfg = self.config
        return PowerSpyConfig(
            topology=str(cfg.get(CONF_TOPOLOGY, TOPOLOGY_SINGLE_PHASE)),
            min_edge_w=float(cfg.get(CONF_MIN_EDGE_W, DEFAULT_MIN_EDGE_W)),
            sensitivity=str(cfg.get(CONF_SENSITIVITY, DEFAULT_SENSITIVITY)),
            settling_window_s=DEFAULT_SETTLING_WINDOW_S,
            reconcile_window_s=float(
                cfg.get(CONF_RECONCILE_WINDOW_S, DEFAULT_RECONCILE_WINDOW_S)
            ),
            reconcile_before_s=DEFAULT_RECONCILE_BEFORE_S,
            max_clusters=DEFAULT_MAX_CLUSTERS,
            residual_hold_s=DEFAULT_RESIDUAL_HOLD_S,
            region=str(cfg.get(CONF_REGION, DEFAULT_REGION)),
            tz_name=self._ha_timezone(),
        )

    def _resolve_entity_areas(self, entity_ids: set[str]) -> dict[str, str]:
        """Resolve HA area names via entity_registry -> device_registry -> area_registry."""
        areas: dict[str, str] = {}
        if not entity_ids:
            return areas
        try:
            ent_reg = getattr(self.hass, "entity_registry", None)
            if ent_reg is None:
                from homeassistant.helpers import entity_registry as er  # type: ignore

                ent_reg = er.async_get(self.hass)
            dev_reg = getattr(self.hass, "device_registry", None)
            if dev_reg is None:
                try:
                    from homeassistant.helpers import device_registry as dr  # type: ignore

                    dev_reg = dr.async_get(self.hass)
                except Exception:
                    dev_reg = None
            area_reg = getattr(self.hass, "area_registry", None)
            if area_reg is None:
                try:
                    from homeassistant.helpers import area_registry as ar  # type: ignore

                    area_reg = ar.async_get(self.hass)
                except Exception:
                    area_reg = None

            if ent_reg is None or area_reg is None:
                return areas

            def get_entry(reg: Any, key: str) -> Any:
                if reg is None or not key:
                    return None
                if hasattr(reg, "async_get"):
                    try:
                        return reg.async_get(key)
                    except Exception:
                        pass
                if isinstance(reg, dict):
                    return reg.get(key)
                mapping = getattr(reg, "entities", None) or getattr(reg, "devices", None) or getattr(reg, "areas", None)
                if isinstance(mapping, dict):
                    return mapping.get(key)
                return None

            def field(obj: Any, name: str) -> Any:
                if obj is None:
                    return None
                return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

            for eid in entity_ids:
                e_entry = get_entry(ent_reg, eid)
                if e_entry is None:
                    continue
                area_id = field(e_entry, "area_id")
                if not area_id:
                    dev_id = field(e_entry, "device_id")
                    if dev_id and dev_reg is not None:
                        d_entry = get_entry(dev_reg, dev_id)
                        area_id = field(d_entry, "area_id")
                if not area_id:
                    continue
                area_obj = get_entry(area_reg, area_id)
                area_name = field(area_obj, "name") if area_obj is not None else str(area_id)
                if area_name:
                    areas[eid] = str(area_name).strip().lower()
        except Exception:
            _LOGGER.debug("PowerSpy area resolution skipped", exc_info=True)
        return areas

    def _resolve_configuration(self) -> None:
        cfg = self.config
        roles: dict[str, list[dict[str, Any]]] = {}

        def add_role(entity_id: str | None, role: dict[str, Any]) -> None:
            if not entity_id:
                return
            entity_id = str(entity_id)
            roles.setdefault(entity_id, []).append(role)

        topology = str(cfg.get(CONF_TOPOLOGY, TOPOLOGY_SINGLE_PHASE))
        if topology == TOPOLOGY_NET_LOAD:
            grid_import = cfg.get(CONF_GRID_IMPORT_ENTITY) or cfg.get(CONF_TOTAL_ENTITY)
            add_role(grid_import, {"kind": "flow", "flow": "grid_import"})
            add_role(cfg.get(CONF_GRID_EXPORT_ENTITY), {"kind": "flow", "flow": "grid_export"})
            add_role(cfg.get(CONF_SOLAR_ENTITY), {"kind": "flow", "flow": "solar"})
            add_role(
                cfg.get(CONF_BATTERY_CHARGE_ENTITY),
                {"kind": "flow", "flow": "battery_charge"},
            )
            add_role(
                cfg.get(CONF_BATTERY_DISCHARGE_ENTITY),
                {"kind": "flow", "flow": "battery_discharge"},
            )
            # Current/voltage can still annotate the derived total load.
            add_role(cfg.get(CONF_TOTAL_CURRENT), {"kind": "current", "phase": "total"})
            add_role(cfg.get(CONF_TOTAL_VOLTAGE), {"kind": "voltage", "phase": "total"})
        else:
            has_individual_phases = topology == TOPOLOGY_3_PHASE and any(
                cfg.get(k) for k in (CONF_PHASE_A_ENTITY, CONF_PHASE_B_ENTITY, CONF_PHASE_C_ENTITY)
            )
            single_phase_only = topology == TOPOLOGY_SINGLE_PHASE and bool(cfg.get(CONF_TOTAL_ENTITY))
            for key, phase in DIRECT_PHASE_KEYS.items():
                # Avoid double-counting: in 3-phase mode skip total; in single-phase mode skip a/b/c.
                if has_individual_phases and phase == "total":
                    continue
                if single_phase_only and phase != "total":
                    continue
                add_role(cfg.get(key), {"kind": "meter", "phase": phase})
            if not single_phase_only:
                for key, phase in INVERTER_PHASE_KEYS.items():
                    add_role(cfg.get(key), {"kind": "inverter_phase", "phase": phase})
            for key, phase in CURRENT_KEYS.items():
                if has_individual_phases and phase == "total":
                    continue
                if single_phase_only and phase != "total":
                    continue
                add_role(cfg.get(key), {"kind": "current", "phase": phase})
            for key, phase in VOLTAGE_KEYS.items():
                if has_individual_phases and phase == "total":
                    continue
                if single_phase_only and phase != "total":
                    continue
                add_role(cfg.get(key), {"kind": "voltage", "phase": phase})

        submeters = [str(x) for x in (cfg.get(CONF_SUBMETERS) or [])]
        self._submeters = set(submeters)
        for entity_id in submeters:
            add_role(entity_id, {"kind": "submeter"})

        # Resolve auto-watch categories through discovery so configs stay compact.
        contextual_ids: set[str] = set()
        auto_watch = cfg.get(CONF_AUTO_WATCH)
        if auto_watch is None:
            auto_watch = list(CONTEXT_CATEGORIES)
        auto_watch = [str(c) for c in auto_watch if c]
        if auto_watch:
            try:
                discovered = discover_entities(self.hass)
                groups = discovered.get("contextual") or {}
                for category in auto_watch:
                    contextual_ids.update(groups.get(category) or [])
            except Exception:  # pragma: no cover - discovery is best-effort
                _LOGGER.debug("PowerSpy discovery failed during setup", exc_info=True)
        contextual_ids.update(str(x) for x in (cfg.get(CONF_CONTEXTUAL_ENTITIES) or []))
        contextual_ids.difference_update(
            str(x) for x in (cfg.get(CONF_EXCLUDE_ENTITIES) or [])
        )
        contextual_ids.difference_update(submeters)
        self._contextual = contextual_ids
        self._entity_areas = self._resolve_entity_areas(contextual_ids)
        for entity_id in contextual_ids:
            add_role(entity_id, {"kind": "contextual"})

        self._entity_roles = roles
        self._watched_entities = sorted(roles.keys())

    # ------------------------------------------------------------------ lifecycle
    async def async_start(self) -> None:
        self._resolve_configuration()
        stored = None
        try:
            stored = await self.store.async_load()
            if stored is None and self._legacy_store is not None:
                stored = await self._legacy_store.async_load()
        except Exception:
            stored = None
        if stored:
            try:
                self.engine = PowerSpyEngine.from_dict(stored)
                # If tuning/topology options changed since the last run, keep
                # the runtime config in sync while preserving learned state.
                self._apply_updated_config()
            except Exception:
                _LOGGER.warning("PowerSpy storage could not be restored; starting fresh", exc_info=True)
                self.engine = PowerSpyEngine(self._engine_config())

        for sub_id, phase in (self.config.get(CONF_PINNED_PHASES) or {}).items():
            if sub_id and phase:
                self.engine.pin_submeter_phase(str(sub_id), str(phase))

        now = time.time()
        self._prime_current_states(now)
        self._invalidate_snapshot()

        if self._watched_entities:
            unsub = async_track_state_change_event(
                self.hass, self._watched_entities, self._async_state_changed
            )
            self._unsubs.append(unsub)
        timer_unsub = async_track_time_interval(
            self.hass, self._async_tick, timedelta(seconds=TICK_INTERVAL_S)
        )
        self._unsubs.append(timer_unsub)
        try:
            stop_unsub = self.hass.bus.async_listen_once(
                EVENT_HOMEASSISTANT_STOP, self._async_on_stop
            )
            self._unsubs.append(stop_unsub)
        except Exception:
            pass
        self._started = True

    def _apply_updated_config(self) -> None:
        """Apply user-facing config changes without discarding state."""
        new_cfg = self._engine_config()
        old = self.engine.config
        if (
            old.topology != new_cfg.topology
            or old.min_edge_w != new_cfg.min_edge_w
            or old.sensitivity != new_cfg.sensitivity
            or old.reconcile_window_s != new_cfg.reconcile_window_s
            or old.region != new_cfg.region
            or old.tz_name != new_cfg.tz_name
        ):
            self.engine.config = new_cfg
            self.engine.normalizer.topology = new_cfg.topology
            self.engine.detector.config.min_step_w = new_cfg.effective_min_edge_w
            self.engine.reconciler.config.reconcile_after_s = new_cfg.reconcile_window_s
            self.engine.classifier.set_region(new_cfg.region)
            self.engine.classifier.config.tz_name = new_cfg.tz_name
            self.engine.fusion.bus.config.tz_name = new_cfg.tz_name

    async def async_stop(self) -> None:
        for unsub in self._unsubs:
            try:
                result = unsub() if callable(unsub) else None
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass
        self._unsubs.clear()
        self._started = False
        try:
            await self.async_save()
        except Exception:
            _LOGGER.debug("PowerSpy final save failed", exc_info=True)

    async def _async_on_stop(self, _event: Event) -> None:
        await self.async_save()

    def _prime_current_states(self, ts: float) -> None:
        states = getattr(getattr(self.hass, "states", None), "get", None)
        if not callable(states):
            return
        # First pass: cache active/current/voltage/flow values.
        for entity_id in self._watched_entities:
            state = states(entity_id)
            if state is None:
                continue
            roles = self._entity_roles.get(entity_id, [])
            kind = roles[0]["kind"] if roles else None
            if kind == "meter":
                phase = roles[0]["phase"]
                value = _power_w_from_state(state)
                if value is not None:
                    self._phase_cache[f"active:{phase}"] = value
            elif kind == "inverter_phase":
                phase = roles[0]["phase"]
                value = _power_w_from_state(state)
                if value is not None:
                    self._phase_cache[f"inverter:{phase}"] = value
            elif kind == "current":
                phase = roles[0]["phase"]
                value = _current_a_from_state(state)
                if value is not None:
                    self._phase_cache[f"current:{phase}"] = value
            elif kind == "voltage":
                phase = roles[0]["phase"]
                value = _voltage_v_from_state(state)
                if value is not None:
                    self._phase_cache[f"voltage:{phase}"] = value
            elif kind == "flow":
                value = _power_w_from_state(state)
                if value is not None:
                    self._flow_cache[roles[0]["flow"]] = value

        # Second pass: ingest active readings, sub-meters and contextual states.
        topology = str(self.config.get(CONF_TOPOLOGY, TOPOLOGY_SINGLE_PHASE))
        if topology == TOPOLOGY_NET_LOAD:
            self._ingest_net_flow(ts)
        else:
            phases_done: set[str] = set()
            for entity_id in self._watched_entities:
                roles = self._entity_roles.get(entity_id, [])
                if not roles:
                    continue
                role = roles[0]
                if role["kind"] == "meter":
                    phase = role["phase"]
                    if phase not in phases_done:
                        phases_done.add(phase)
                        self._ingest_direct_phase(ts, phase)
                    state = states(entity_id)
                    # Contextual entities are only in the contextual role; avoid
                    # double-feeding a meter as a context sensor.
                    if role["kind"] == "meter":
                        continue
        for entity_id in self._watched_entities:
            state = states(entity_id)
            if state is None:
                continue
            roles = self._entity_roles.get(entity_id, [])
            if any(role["kind"] == "submeter" for role in roles):
                value = _power_w_from_state(state)
                if value is not None:
                    self.engine.ingest_submeter_reading(ts, entity_id, value)
            if any(role["kind"] == "contextual" for role in roles):
                self._ingest_contextual_state(ts, entity_id, state)
        self.engine._update_virtual_powers(ts)

    # ------------------------------------------------------------------ ingestion
    def _ingest_direct_phase(self, ts: float, phase: str) -> None:
        active = self._phase_cache.get(f"active:{phase}")
        if active is None:
            return
        inverter_w = self._phase_cache.get(f"inverter:{phase}")
        current = self._phase_cache.get(f"current:{phase}")
        voltage = self._phase_cache.get(f"voltage:{phase}")
        if inverter_w is not None:
            # Hybrid 3-phase inverter: load = grid_meter + inverter_output.
            # Compute reactive power from the grid meter's (P_grid, I_grid, V)
            # since grid-tie inverters operate near unity PF (Q_inv ~ 0).
            q_grid, _ = compute_reactive_pf(active, current, voltage)
            self.engine.ingest_meter_reading(
                ts,
                phase=phase,
                active_w=active + inverter_w,
                reactive_var=q_grid,
            )
            return
        self.engine.ingest_meter_reading(
            ts,
            phase=phase,
            active_w=active,
            current_a=current,
            voltage_v=voltage,
        )

    def _net_flow_value(self, name: str) -> float:
        value = self._flow_cache.get(name)
        return float(value) if value is not None else 0.0

    def _ingest_net_flow(self, ts: float) -> None:
        active = sum(1 for value in self._flow_cache.values() if value is not None)
        if active == 0:
            return
        self.engine.ingest_net_load_reading(
            ts,
            grid_import_w=self._net_flow_value("grid_import"),
            grid_export_w=self._net_flow_value("grid_export"),
            solar_w=self._net_flow_value("solar"),
            battery_discharge_w=self._net_flow_value("battery_discharge"),
            battery_charge_w=self._net_flow_value("battery_charge"),
            current_a=self._phase_cache.get("current:total"),
            voltage_v=self._phase_cache.get("voltage:total"),
        )

    def _ingest_contextual_state(
        self, ts: float, entity_id: str, state: Any
    ) -> None:
        attrs = getattr(state, "attributes", None)
        attrs_dict = dict(attrs) if isinstance(attrs, dict) else {}
        domain = getattr(state, "domain", None) or entity_id.split(".", 1)[0]
        self.engine.ingest_context_state(
            ts,
            entity_id,
            getattr(state, "state", None),
            attrs_dict,
            domain=str(domain),
            area=self._entity_areas.get(entity_id, ""),
        )

    def _event_timestamp(self, event: Any) -> float:
        fired = getattr(event, "time_fired", None)
        if fired is not None and hasattr(fired, "timestamp"):
            try:
                return float(fired.timestamp())
            except Exception:
                pass
        return time.time()

    @callback
    def _async_state_changed(self, event: Event) -> None:
        data = getattr(event, "data", None) or {}
        entity_id = data.get("entity_id")
        new_state = data.get("new_state")
        if not entity_id:
            entity_ids = data.get("entity_ids")
            if entity_ids:
                entity_id = entity_ids[0]
                new_state = self.hass.states.get(entity_id)
        if not entity_id or new_state is None:
            return
        roles = self._entity_roles.get(entity_id)
        if not roles:
            return
        ts = self._event_timestamp(event)
        if self.engine.last_clock is not None and ts < self.engine.last_clock:
            ts = self.engine.last_clock

        has_contextual = any(role["kind"] == "contextual" for role in roles)
        has_submeter = any(role["kind"] == "submeter" for role in roles)
        for role in roles:
            kind = role["kind"]
            if kind == "flow":
                value = _power_w_from_state(new_state)
                if value is not None:
                    self._flow_cache[role["flow"]] = value
                self._ingest_net_flow(ts)
            elif kind == "meter":
                phase = role["phase"]
                value = _power_w_from_state(new_state)
                if value is not None:
                    self._phase_cache[f"active:{phase}"] = value
                    self._ingest_direct_phase(ts, phase)
            elif kind == "inverter_phase":
                phase = role["phase"]
                value = _power_w_from_state(new_state)
                if value is not None:
                    self._phase_cache[f"inverter:{phase}"] = value
                    self._ingest_direct_phase(ts, phase)
            elif kind == "current":
                phase = role["phase"]
                value = _current_a_from_state(new_state)
                if value is not None:
                    self._phase_cache[f"current:{phase}"] = value
                    if str(self.config.get(CONF_TOPOLOGY)) == TOPOLOGY_NET_LOAD:
                        self._ingest_net_flow(ts)
                    else:
                        self._ingest_direct_phase(ts, phase)
            elif kind == "voltage":
                phase = role["phase"]
                value = _voltage_v_from_state(new_state)
                if value is not None:
                    self._phase_cache[f"voltage:{phase}"] = value
                    if str(self.config.get(CONF_TOPOLOGY)) == TOPOLOGY_NET_LOAD:
                        self._ingest_net_flow(ts)
                    else:
                        self._ingest_direct_phase(ts, phase)
            elif kind == "submeter" and not has_contextual:
                value = _power_w_from_state(new_state)
                if value is not None:
                    self.engine.ingest_submeter_reading(ts, entity_id, value)
            elif kind == "contextual":
                self._ingest_contextual_state(ts, entity_id, new_state)
        self._dirty = True
        self._invalidate_snapshot()
        self._notify_listeners()

    # ------------------------------------------------------------------ tick/save
    async def _async_tick(self, now: Any = None) -> None:
        await self.async_tick()

    async def async_tick(self, now_ts: float | None = None) -> None:
        ts = float(now_ts) if now_ts is not None else time.time()
        previous_vms = set(self.engine.virtual_meters)
        self.engine.tick(ts)
        self._invalidate_snapshot()
        if set(self.engine.virtual_meters) != previous_vms:
            self._dispatch_vm_change()
        self._notify_listeners()
        if time.time() - self._last_save >= SAVE_DEBOUNCE_S:
            self._schedule_save()

    def _schedule_save(self) -> None:
        if self._save_task is not None and not self._save_task.done():
            return
        if time.time() - self._last_save < 5.0:
            return
        create_task = getattr(self.hass, "async_create_task", None)
        if not callable(create_task):
            return
        try:
            self._save_task = create_task(self.async_save())
        except Exception:
            self._save_task = None

    async def async_save(self) -> None:
        try:
            await self.store.async_save(self.engine.to_dict())
            self._last_save = time.time()
            self._dirty = False
        except Exception:
            _LOGGER.warning("PowerSpy save failed", exc_info=True)

    # ------------------------------------------------------------------ listeners
    def _invalidate_snapshot(self) -> None:
        self._snapshot_version += 1
        self._cached_snapshot = None

    def latest_snapshot(self) -> Any:
        """Return a cached snapshot for the current coordinator update cycle."""
        if (
            self._cached_snapshot is None
            or self._cached_snapshot_version != self._snapshot_version
        ):
            self._cached_snapshot = self.engine.get_snapshot(self.engine.last_clock)
            self._cached_snapshot_version = self._snapshot_version
        return self._cached_snapshot

    def async_add_listener(self, callback_func: Callable[[], Any]) -> Callable[[], None]:
        self._listeners.append(callback_func)

        def remove() -> None:
            try:
                self._listeners.remove(callback_func)
            except ValueError:
                pass

        return remove

    def async_add_ws_listener(
        self, callback_func: Callable[[dict[str, Any]], Any]
    ) -> Callable[[], None]:
        self._ws_listeners.append(callback_func)

        def remove() -> None:
            try:
                self._ws_listeners.remove(callback_func)
            except ValueError:
                pass

        return remove

    def _notify_listeners(self, *, force_ws: bool = False) -> None:
        for listener in list(self._listeners):
            try:
                result = listener()
                if inspect.isawaitable(result):
                    create_task = getattr(self.hass, "async_create_task", None)
                    if callable(create_task):
                        create_task(result)
            except Exception:
                _LOGGER.debug("PowerSpy listener error", exc_info=True)
        if self._ws_listeners:
            now = time.time()
            if force_ws or now - self._last_ws_push >= 1.0:
                self._last_ws_push = now
                payload = self.latest_snapshot().to_dict()
                for ws_cb in list(self._ws_listeners):
                    try:
                        ws_cb(payload)
                    except Exception:
                        _LOGGER.debug("PowerSpy WS listener error", exc_info=True)

    def _dispatch_vm_change(self) -> None:
        try:
            async_dispatcher_send(
                self.hass,
                SIGNAL_VIRTUAL_METERS_UPDATED,
                sorted(self.engine.virtual_meters),
            )
            async_dispatcher_send(self.hass, SIGNAL_SENSOR_MODELS_UPDATED)
            async_dispatcher_send(self.hass, SIGNAL_STATE_UPDATED)
        except Exception:
            pass

    # ------------------------------------------------------------------ mutations
    def _run_mutation(self, func: Callable[[], Any]) -> Any:
        before = set(self.engine.virtual_meters)
        result = func()
        after = set(self.engine.virtual_meters)
        self._dirty = True
        self._invalidate_snapshot()
        if before != after:
            self._dispatch_vm_change()
        self._notify_listeners(force_ws=True)
        self._schedule_save()
        return result

    def label_cluster(
        self,
        cluster_id: str,
        name: str,
        *,
        category: str | None = None,
        track_energy: bool | None = None,
        linked_entity_id: str | None = None,
    ) -> dict[str, Any] | None:
        cluster = self._run_mutation(
            lambda: self.engine.label_cluster(
                cluster_id,
                name,
                category=category,
                track_energy=track_energy,
                linked_entity_id=linked_entity_id,
                now_ts=self.engine.last_clock,
            )
        )
        return cluster.to_dict() if cluster else None

    def merge_clusters(self, source_id: str, target_id: str) -> dict[str, Any] | None:
        cluster = self._run_mutation(
            lambda: self.engine.merge_clusters(
                source_id, target_id, now_ts=self.engine.last_clock
            )
        )
        return cluster.to_dict() if cluster else None

    def dismiss_cluster(self, cluster_id: str) -> bool:
        return bool(self._run_mutation(lambda: self.engine.dismiss_cluster(cluster_id)))

    def promote_cluster(
        self, cluster_id: str, track_energy: bool = True
    ) -> dict[str, Any] | None:
        cluster = self._run_mutation(
            lambda: self.engine.promote_cluster(
                cluster_id, track_energy, now_ts=self.engine.last_clock
            )
        )
        return cluster.to_dict() if cluster else None

    def confirm_event(
        self,
        event_id: str,
        *,
        label: str | None = None,
        correct: bool | None = None,
        cluster_id: str | None = None,
        name: str | None = None,
        track_energy: bool | None = None,
    ) -> dict[str, Any] | None:
        event = self._run_mutation(
            lambda: self.engine.confirm_event(
                event_id,
                label=label,
                correct=correct,
                cluster_id=cluster_id,
                name=name,
                track_energy=track_energy,
                now_ts=self.engine.last_clock,
            )
        )
        return event.to_dict() if event else None

    def promote_sensor_model(
        self,
        entity_id: str,
        promoted: bool = True,
        *,
        name: str | None = None,
    ) -> dict[str, Any] | None:
        model = self._run_mutation(
            lambda: self.engine.promote_sensor_model(
                entity_id, promoted, name=name, now_ts=self.engine.last_clock
            )
        )
        return model.to_dict() if model else None

    def dismiss_sensor_model(
        self,
        entity_id: str,
        dismissed: bool = True,
    ) -> dict[str, Any] | None:
        model = self._run_mutation(
            lambda: self.engine.dismiss_sensor_model(
                entity_id, dismissed, now_ts=self.engine.last_clock
            )
        )
        return model.to_dict() if model else None

    def pin_submeter_phase(
        self, submeter_id: str, phase: str | None
    ) -> dict[str, Any]:
        return self._run_mutation(
            lambda: self.engine.pin_submeter_phase(submeter_id, phase)
        )

    # ------------------------------------------------------------------ payloads
    def snapshot_payload(self, now_ts: float | None = None) -> dict[str, Any]:
        if now_ts is None or now_ts == self.engine.last_clock:
            return self.latest_snapshot().to_dict()
        return self.engine.get_snapshot(now_ts).to_dict()

    def events_payload(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.engine.recent_events(limit)

    def clusters_payload(self) -> list[dict[str, Any]]:
        return self.engine.cluster_list()

    def sensor_models_payload(self) -> dict[str, Any]:
        return {
            "sensor_models": self.engine.sensor_model_list(),
            "submeter_phase_map": self.engine.reconciler.phase_map(),
            "active_cues": [
                cue.to_dict() for cue in self.engine.fusion.active_cues(self.engine.last_clock)
            ],
            "occupancy_mode": self.engine.fusion.occupancy_mode,
        }


__all__ = [
    "PowerSpyCoordinator",
    "merged_entry_config",
]
