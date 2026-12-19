"""Sensor platform for PowerSpy: core diagnostics and dynamic virtual meters."""

from __future__ import annotations

import math
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.const import UnitOfEnergy, UnitOfPower
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.restore_state import RestoreEntity

from .const import (
    CORE_SENSORS,
    DOMAIN,
    SIGNAL_VIRTUAL_METERS_UPDATED,
)
from .coordinator import PowerSpyCoordinator


class PowerSpyBaseSensor(SensorEntity):
    _attr_should_poll = False
    _attr_has_entity_name = False

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        self.coordinator = coordinator
        self.entry = entry
        self._unsub: Any = None

    async def async_added_to_hass(self) -> None:
        self._unsub = self.coordinator.async_add_listener(
            self._handle_coordinator_update
        )

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub:
            self._unsub()
            self._unsub = None

    @callback
    def _handle_coordinator_update(self) -> None:
        self.async_write_ha_state()

    def _snapshot(self) -> Any:
        return self.coordinator.latest_snapshot()

    @property
    def device_info(self) -> dict[str, Any]:
        return self.coordinator.device_info()


class PowerSpyTotalLoadSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Total Load"
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:flash"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_total_load"
        self._kind = "total_load"

    @property
    def native_value(self) -> float:
        return round(float(self._snapshot().total_w), 3)


class PowerSpySubmeteredPowerSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Submetered Power"
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:meter-electric"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_submetered_power"
        self._kind = "submetered_power"

    @property
    def native_value(self) -> float:
        return round(float(self._snapshot().submetered_w), 3)


class PowerSpyInferredPowerSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Inferred Power"
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:radar"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_inferred_power"
        self._kind = "inferred_power"

    @property
    def native_value(self) -> float:
        return round(float(self._snapshot().inferred_w), 3)


class PowerSpyUnexplainedPowerSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Unexplained Power"
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:help-rhombus"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_unexplained_power"
        self._kind = "unexplained_power"

    @property
    def native_value(self) -> float:
        return round(float(self._snapshot().unexplained_w), 3)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        snap = self._snapshot()
        return {
            "per_phase_unexplained_w": {
                phase: values.get("unexplained_w", 0.0)
                for phase, values in snap.per_phase.items()
            },
            "per_phase": snap.per_phase,
            "residual_w": snap.residual_w,
            "percent_explained": snap.percent_explained,
            "occupancy_mode": snap.occupancy_mode,
        }


class PowerSpyActiveGuessesSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Active Guesses"
    _attr_icon = "mdi:shape-outline"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_active_guesses"
        self._kind = "active_guesses"

    @property
    def native_value(self) -> int:
        return len(self._snapshot().active_loads)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        snap = self._snapshot()
        return {
            "active_loads": snap.active_loads,
            "occupancy_mode": snap.occupancy_mode,
            "active_cues": snap.active_cues,
            "percent_explained": snap.percent_explained,
        }


class PowerSpyLastEventSensor(PowerSpyBaseSensor):
    _attr_name = "PowerSpy Last Event"
    _attr_icon = "mdi:history"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_last_event"
        self._kind = "last_event"

    @property
    def native_value(self) -> str:
        event = self._snapshot().last_event
        if not event:
            return "No events yet"
        name = event.get("name") or "Unknown load"
        event_type = event.get("event_type", "event")
        watts = event.get("delta_w", 0.0)
        confidence = float(event.get("confidence", 0.0) or 0.0)
        phase = str(event.get("phase", "total")).upper()
        return (
            f"{event_type}: {name} ({round(float(watts))} W, Phase {phase}, "
            f"{confidence * 100:.0f}%)"
        )

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        return {"last_event": self._snapshot().last_event}


class PowerSpyVirtualPowerSensor(PowerSpyBaseSensor):
    _attr_native_unit_of_measurement = UnitOfPower.WATT
    _attr_device_class = SensorDeviceClass.POWER
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:flash"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any, vm_key: str) -> None:
        super().__init__(coordinator, entry)
        self.vm_key = vm_key
        vm = coordinator.engine.virtual_meters.get(vm_key, {})
        self._vm_name = vm.get("name") or vm_key
        self._attr_name = f"PowerSpy {self._vm_name} Power"
        self._attr_unique_id = f"{entry.entry_id}_{vm_key}_power"

    def _vm(self) -> dict[str, Any] | None:
        return self.coordinator.engine.virtual_meters.get(self.vm_key)

    @property
    def name(self) -> str:
        vm = self._vm()
        label = (vm.get("name") if vm else None) or self._vm_name
        return f"PowerSpy {label} Power"

    @property
    def available(self) -> bool:
        return self._vm() is not None

    @property
    def native_value(self) -> float | None:
        vm = self._vm()
        if vm is None:
            return None
        return round(float(vm.get("power_w", 0.0)), 3)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        vm = self._vm() or {}
        return {
            "virtual_key": self.vm_key,
            "source": vm.get("source"),
            "cluster_id": vm.get("cluster_id"),
            "entity_id": vm.get("entity_id"),
            "active": bool(vm.get("active", False)),
            "slug": vm.get("slug"),
        }


class PowerSpyVirtualEnergySensor(PowerSpyBaseSensor, RestoreEntity):
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _attr_icon = "mdi:counter"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any, vm_key: str) -> None:
        super().__init__(coordinator, entry)
        self.vm_key = vm_key
        vm = coordinator.engine.virtual_meters.get(vm_key, {})
        self._vm_name = vm.get("name") or vm_key
        self._attr_name = f"PowerSpy {self._vm_name} Energy"
        self._attr_unique_id = f"{entry.entry_id}_{vm_key}_energy"

    async def async_added_to_hass(self) -> None:
        await super().async_added_to_hass()
        try:
            last_state = await self.async_get_last_state()
        except Exception:
            last_state = None
        if last_state is not None and last_state.state not in (None, "", "unknown", "unavailable"):
            try:
                value = float(last_state.state)
                if math.isfinite(value):
                    self.coordinator.engine.restore_virtual_energy(self.vm_key, value)
            except (TypeError, ValueError):
                pass

    def _vm(self) -> dict[str, Any] | None:
        return self.coordinator.engine.virtual_meters.get(self.vm_key)

    @property
    def name(self) -> str:
        vm = self._vm()
        label = (vm.get("name") if vm else None) or self._vm_name
        return f"PowerSpy {label} Energy"

    @property
    def available(self) -> bool:
        return self._vm() is not None

    @property
    def native_value(self) -> float | None:
        vm = self._vm()
        if vm is None:
            return None
        return round(float(vm.get("energy_kwh", 0.0)), 6)

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        vm = self._vm() or {}
        return {
            "virtual_key": self.vm_key,
            "source": vm.get("source"),
            "cluster_id": vm.get("cluster_id"),
            "entity_id": vm.get("entity_id"),
            "last_reset": None,
        }


_CORE_SENSOR_CLASSES = {
    "total_load": PowerSpyTotalLoadSensor,
    "submetered_power": PowerSpySubmeteredPowerSensor,
    "inferred_power": PowerSpyInferredPowerSensor,
    "unexplained_power": PowerSpyUnexplainedPowerSensor,
    "active_guesses": PowerSpyActiveGuessesSensor,
    "last_event": PowerSpyLastEventSensor,
}


async def async_setup_entry(hass: HomeAssistant, entry: Any, async_add_entities: Any) -> None:
    coordinator: PowerSpyCoordinator = hass.data[DOMAIN][entry.entry_id]
    entities: list[Any] = [
        cls(coordinator, entry) for cls in _CORE_SENSOR_CLASSES.values()
    ]
    async_add_entities(entities)

    known_keys: set[str] = set()

    @callback
    def _add_new_virtual_meters(*_args: Any) -> None:
        new_entities: list[Any] = []
        for key in coordinator.engine.virtual_meters:
            if key in known_keys:
                continue
            known_keys.add(key)
            new_entities.append(PowerSpyVirtualPowerSensor(coordinator, entry, key))
            new_entities.append(PowerSpyVirtualEnergySensor(coordinator, entry, key))
        if new_entities:
            async_add_entities(new_entities)

    _add_new_virtual_meters()
    unsub = async_dispatcher_connect(
        hass, SIGNAL_VIRTUAL_METERS_UPDATED, _add_new_virtual_meters
    )
    on_unload = getattr(entry, "async_on_unload", None)
    if callable(on_unload):
        on_unload(unsub)


__all__ = [
    "PowerSpyActiveGuessesSensor",
    "PowerSpyInferredPowerSensor",
    "PowerSpyLastEventSensor",
    "PowerSpySubmeteredPowerSensor",
    "PowerSpyTotalLoadSensor",
    "PowerSpyUnexplainedPowerSensor",
    "PowerSpyVirtualEnergySensor",
    "PowerSpyVirtualPowerSensor",
    "async_setup_entry",
]
