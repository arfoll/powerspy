"""Native Home Assistant event entity emitting PowerSpy load events."""

from __future__ import annotations

from typing import Any

from homeassistant.components.event import EventEntity
from homeassistant.core import HomeAssistant, callback

from .const import DOMAIN, EVENT_TYPES
from .coordinator import PowerSpyCoordinator


class PowerSpyLoadEventEntity(EventEntity):
    _attr_should_poll = False
    _attr_has_entity_name = False
    _attr_event_types = list(EVENT_TYPES)
    _attr_icon = "mdi:bell-ring-outline"

    def __init__(self, coordinator: PowerSpyCoordinator, entry: Any) -> None:
        self.coordinator = coordinator
        self.entry = entry
        self._attr_name = "PowerSpy Load Event"
        self._attr_unique_id = f"{entry.entry_id}_load_event"
        self._unsub: Any = None
        self._last_event_id: str | None = None
        self._last_event_index = 0

    @property
    def device_info(self) -> dict[str, Any]:
        return self.coordinator.device_info()

    async def async_added_to_hass(self) -> None:
        events = self.coordinator.engine.events
        if events:
            self._last_event_id = events[-1].id
        self._last_event_index = len(events)
        self._unsub = self.coordinator.async_add_listener(
            self._handle_coordinator_update
        )

    async def async_will_remove_from_hass(self) -> None:
        if self._unsub:
            self._unsub()
            self._unsub = None

    @callback
    def _handle_coordinator_update(self) -> None:
        events = self.coordinator.engine.events
        if not events:
            return
        # Find new events since the last one we triggered.
        if self._last_event_id is None:
            start_idx = 0
        else:
            start_idx = 0
            for idx in range(len(events) - 1, -1, -1):
                if events[idx].id == self._last_event_id:
                    start_idx = idx + 1
                    break
            else:
                # Last seen event was trimmed; emit only events newer than
                # the previous last known list length.
                start_idx = (
                    self._last_event_index
                    if self._last_event_index <= len(events)
                    else len(events)
                )
        new_events = events[start_idx:]
        for event in new_events:
            if event.event_type not in self._attr_event_types:
                continue
            payload = {
                "id": event.id,
                "event_type": event.event_type,
                "timestamp": event.ts,
                "name": event.name,
                "watts": abs(event.delta_w),
                "delta_w": event.delta_w,
                "phase": event.phase,
                "confidence": event.confidence,
                "reasons": event.reasons,
                "cluster_id": event.cluster_id,
                "linked_entity_id": event.linked_entity_id,
                "source": event.source,
                "attribution": event.attribution,
                "top_guesses": event.top_guesses,
                "payload": event.payload,
            }
            try:
                self._trigger_event(event.event_type, payload)
            except Exception:
                pass
            self._last_event_id = event.id
        self._last_event_index = len(events)
        try:
            self.async_write_ha_state()
        except Exception:
            pass


async def async_setup_entry(hass: HomeAssistant, entry: Any, async_add_entities: Any) -> None:
    coordinator: PowerSpyCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([PowerSpyLoadEventEntity(coordinator, entry)])


__all__ = ["PowerSpyLoadEventEntity", "async_setup_entry"]
