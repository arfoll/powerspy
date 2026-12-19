"""WebSocket API commands consumed by the PowerSpy panel and Lovelace card."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant.components import websocket_api
from homeassistant.core import HomeAssistant

from .const import DOMAIN
from .coordinator import PowerSpyCoordinator


def _first_coordinator(hass: HomeAssistant) -> PowerSpyCoordinator | None:
    data = getattr(hass, "data", None) or {}
    entry_data = data.get(DOMAIN)
    if isinstance(entry_data, dict):
        for value in entry_data.values():
            if isinstance(value, PowerSpyCoordinator) or hasattr(value, "engine"):
                return value
        return None
    if entry_data is not None and hasattr(entry_data, "engine"):
        return entry_data
    return None


def _error_not_configured(connection: Any, msg: dict[str, Any]) -> None:
    connection.send_error(msg["id"], "not_found", "PowerSpy is not configured")


def _coordinator_or_error(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> PowerSpyCoordinator | None:
    coordinator = _first_coordinator(hass)
    if coordinator is None:
        _error_not_configured(connection, msg)
        return None
    return coordinator


@websocket_api.websocket_command(
    {vol.Required("type"): "powerspy/snapshot"}
)
@websocket_api.async_response
async def websocket_snapshot(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    connection.send_result(
        msg["id"], coordinator.snapshot_payload(coordinator.engine.last_clock)
    )


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/events",
        vol.Optional("limit", default=100): vol.All(int, vol.Range(min=1, max=500)),
    }
)
@websocket_api.async_response
async def websocket_events(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    limit = int(msg.get("limit", 100))
    connection.send_result(
        msg["id"],
        {"events": coordinator.events_payload(limit)},
    )


@websocket_api.websocket_command(
    {vol.Required("type"): "powerspy/clusters"}
)
@websocket_api.async_response
async def websocket_clusters(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    connection.send_result(
        msg["id"], {"clusters": coordinator.clusters_payload()}
    )


@websocket_api.websocket_command(
    {vol.Required("type"): "powerspy/sensor_models"}
)
@websocket_api.async_response
async def websocket_sensor_models(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    connection.send_result(msg["id"], coordinator.sensor_models_payload())


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/label_cluster",
        vol.Required("cluster_id"): str,
        vol.Required("name"): str,
        vol.Optional("category"): vol.Any(str, None),
        vol.Optional("track_energy"): vol.Any(bool, None),
        vol.Optional("linked_entity_id"): vol.Any(str, None),
    }
)
@websocket_api.async_response
async def websocket_label_cluster(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    cluster = coordinator.label_cluster(
        msg["cluster_id"],
        msg["name"],
        category=msg.get("category"),
        track_energy=msg.get("track_energy"),
        linked_entity_id=msg.get("linked_entity_id"),
    )
    if cluster is None:
        connection.send_error(msg["id"], "not_found", "Cluster not found")
        return
    connection.send_result(msg["id"], {"cluster": cluster})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/merge_clusters",
        vol.Required("source_id"): str,
        vol.Required("target_id"): str,
    }
)
@websocket_api.async_response
async def websocket_merge_clusters(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    cluster = coordinator.merge_clusters(msg["source_id"], msg["target_id"])
    if cluster is None:
        connection.send_error(msg["id"], "not_found", "Cluster not found")
        return
    connection.send_result(msg["id"], {"cluster": cluster})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/dismiss_cluster",
        vol.Required("cluster_id"): str,
    }
)
@websocket_api.async_response
async def websocket_dismiss_cluster(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    success = coordinator.dismiss_cluster(msg["cluster_id"])
    if not success:
        connection.send_error(msg["id"], "not_found", "Cluster not found")
        return
    connection.send_result(msg["id"], {"success": True})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/promote_cluster",
        vol.Required("cluster_id"): str,
        vol.Optional("track_energy", default=True): bool,
    }
)
@websocket_api.async_response
async def websocket_promote_cluster(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    cluster = coordinator.promote_cluster(
        msg["cluster_id"], bool(msg.get("track_energy", True))
    )
    if cluster is None:
        connection.send_error(msg["id"], "not_found", "Cluster not found")
        return
    connection.send_result(msg["id"], {"cluster": cluster})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/feedback_event",
        vol.Required("event_id"): str,
        vol.Optional("label"): vol.Any(str, None),
        vol.Optional("correct"): vol.Any(bool, None),
        vol.Optional("cluster_id"): vol.Any(str, None),
        vol.Optional("name"): vol.Any(str, None),
        vol.Optional("track_energy"): vol.Any(bool, None),
    }
)
@websocket_api.async_response
async def websocket_feedback_event(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    event = coordinator.confirm_event(
        msg["event_id"],
        label=msg.get("label"),
        correct=msg.get("correct"),
        cluster_id=msg.get("cluster_id"),
        name=msg.get("name"),
        track_energy=msg.get("track_energy"),
    )
    if event is None:
        connection.send_error(msg["id"], "not_found", "Event not found")
        return
    connection.send_result(msg["id"], {"event": event})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/promote_sensor_model",
        vol.Required("entity_id"): str,
        vol.Optional("promoted", default=True): bool,
        vol.Optional("name"): vol.Any(str, None),
    }
)
@websocket_api.async_response
async def websocket_promote_sensor_model(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    model = coordinator.promote_sensor_model(
        msg["entity_id"],
        bool(msg.get("promoted", True)),
        name=msg.get("name"),
    )
    if model is None:
        connection.send_error(msg["id"], "not_found", "Sensor model not found")
        return
    connection.send_result(msg["id"], {"model": model})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/dismiss_sensor_model",
        vol.Required("entity_id"): str,
        vol.Optional("dismissed", default=True): bool,
    }
)
@websocket_api.async_response
async def websocket_dismiss_sensor_model(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    model = coordinator.dismiss_sensor_model(
        msg["entity_id"], bool(msg.get("dismissed", True))
    )
    if model is None:
        connection.send_error(msg["id"], "not_found", "Sensor model not found")
        return
    connection.send_result(msg["id"], {"model": model})


@websocket_api.websocket_command(
    {
        vol.Required("type"): "powerspy/pin_submeter_phase",
        vol.Required("entity_id"): str,
        vol.Optional("phase"): vol.Any(str, None),
    }
)
@websocket_api.async_response
async def websocket_pin_submeter_phase(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    state = coordinator.pin_submeter_phase(msg["entity_id"], msg.get("phase"))
    connection.send_result(msg["id"], {"submeter": state})


@websocket_api.websocket_command(
    {vol.Required("type"): "powerspy/subscribe"}
)
@websocket_api.async_response
async def websocket_subscribe(
    hass: HomeAssistant, connection: Any, msg: dict[str, Any]
) -> None:
    coordinator = _coordinator_or_error(hass, connection, msg)
    if coordinator is None:
        return
    msg_id = msg["id"]

    def _send_update(snapshot_dict: dict[str, Any]) -> None:
        if hasattr(connection, "send_message"):
            event_msg = (
                websocket_api.event_message(msg_id, snapshot_dict)
                if hasattr(websocket_api, "event_message")
                else {"id": msg_id, "type": "event", "event": snapshot_dict}
            )
            connection.send_message(event_msg)

    unsub = coordinator.async_add_ws_listener(_send_update)
    if hasattr(connection, "subscriptions") and isinstance(connection.subscriptions, dict):
        connection.subscriptions[msg_id] = unsub
    connection.send_result(msg_id, None)
    _send_update(coordinator.snapshot_payload(coordinator.engine.last_clock))


COMMANDS = [
    websocket_snapshot,
    websocket_events,
    websocket_clusters,
    websocket_sensor_models,
    websocket_label_cluster,
    websocket_merge_clusters,
    websocket_dismiss_cluster,
    websocket_promote_cluster,
    websocket_feedback_event,
    websocket_promote_sensor_model,
    websocket_dismiss_sensor_model,
    websocket_pin_submeter_phase,
    websocket_subscribe,
]


def async_register_websocket_api(hass: HomeAssistant) -> None:
    data = getattr(hass, "data", None)
    flag = f"{DOMAIN}_websocket_registered"
    if isinstance(data, dict) and data.get(flag):
        return
    for command in COMMANDS:
        websocket_api.async_register_command(hass, command)
    if isinstance(data, dict):
        data[flag] = True


__all__ = ["COMMANDS", "async_register_websocket_api"]
