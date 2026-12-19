"""Dynamic binary_sensor active entities for promoted PowerSpy virtual loads."""

from __future__ import annotations

from typing import Any

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.dispatcher import async_dispatcher_connect

from .const import DOMAIN, SIGNAL_VIRTUAL_METERS_UPDATED
from .coordinator import PowerSpyCoordinator


class PowerSpyVirtualActiveBinarySensor(BinarySensorEntity):
    _attr_should_poll = False
    _attr_has_entity_name = False
    _attr_device_class = BinarySensorDeviceClass.POWER
    _attr_icon = "mdi:power-plug"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any, vm_key: str) -> None:
        self.coordinator = coordinator
        self.entry = entry
        self.vm_key = vm_key
        vm = coordinator.engine.virtual_meters.get(vm_key, {})
        self._vm_name = vm.get("name") or vm_key
        self._attr_name = f"PowerSpy {self._vm_name} Active"
        self._attr_unique_id = f"{entry.entry_id}_{vm_key}_active"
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

    def _vm(self) -> dict[str, Any] | None:
        return self.coordinator.engine.virtual_meters.get(self.vm_key)

    @property
    def device_info(self) -> dict[str, Any]:
        return self.coordinator.device_info()

    @property
    def name(self) -> str:
        vm = self._vm()
        label = (vm.get("name") if vm else None) or self._vm_name
        return f"PowerSpy {label} Active"

    @property
    def available(self) -> bool:
        return self._vm() is not None

    @property
    def is_on(self) -> bool:
        vm = self._vm()
        if vm is None:
            return False
        return bool(vm.get("active", False)) or float(vm.get("power_w", 0.0)) > 0.0

    def _matching_active_load(self) -> dict[str, Any] | None:
        vm = self._vm() or {}
        snapshot = self.coordinator.latest_snapshot()
        for load in snapshot.active_loads:
            if vm.get("source") == "cluster" and load.get("cluster_id") == vm.get("cluster_id"):
                return load
            if vm.get("source") == "sensor" and load.get("entity_id") == vm.get("entity_id"):
                return load
        return None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        vm = self._vm() or {}
        load = self._matching_active_load() or {}
        return {
            "estimated_watts": round(float(vm.get("power_w", 0.0)), 3),
            "phase": load.get("phase"),
            "confidence": load.get("confidence"),
            "reasons": load.get("reasons", []),
            "last_turned_on": load.get("started_ts"),
            "name": vm.get("name"),
            "energy_kwh": round(float(vm.get("energy_kwh", 0.0)), 6),
            "virtual_key": self.vm_key,
            "cluster_id": vm.get("cluster_id"),
            "entity_id": vm.get("entity_id"),
        }


async def async_setup_entry(hass: HomeAssistant, entry: Any, async_add_entities: Any) -> None:
    coordinator: PowerSpyCoordinator = hass.data[DOMAIN][entry.entry_id]
    known_keys: set[str] = set()

    @callback
    def _add_new_virtual_binary_sensors(*_args: Any) -> None:
        new_entities: list[Any] = []
        for key in coordinator.engine.virtual_meters:
            if key in known_keys:
                continue
            known_keys.add(key)
            new_entities.append(
                PowerSpyVirtualActiveBinarySensor(coordinator, entry, key)
            )
        if new_entities:
            async_add_entities(new_entities)

    _add_new_virtual_binary_sensors()
    unsub = async_dispatcher_connect(
        hass, SIGNAL_VIRTUAL_METERS_UPDATED, _add_new_virtual_binary_sensors
    )
    on_unload = getattr(entry, "async_on_unload", None)
    if callable(on_unload):
        on_unload(unsub)


__all__ = ["PowerSpyVirtualActiveBinarySensor", "async_setup_entry"]
