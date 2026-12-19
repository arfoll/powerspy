"""PowerSpy Home Assistant custom integration."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

try:  # Home Assistant is optional for the pure-Python offline engine/tools.
    import voluptuous as vol
    from homeassistant.components import frontend, panel_custom
    from homeassistant.core import HomeAssistant, ServiceCall
    from homeassistant.exceptions import HomeAssistantError
    from homeassistant.helpers import config_validation as cv

    from .const import (
        CONF_SIDEBAR_PANEL,
        DOMAIN,
        PANEL_ICON,
        PANEL_TITLE,
        PANEL_URL_PATH,
        PLATFORMS,
        SERVICE_CONFIRM_EVENT,
        SERVICE_DISMISS_LOAD,
        SERVICE_LABEL_LOAD,
        SERVICE_MERGE_LOADS,
        SERVICE_PROMOTE_SENSOR_LINK,
        URL_BASE,
    )
    from .coordinator import PowerSpyCoordinator
    from .websocket_api import async_register_websocket_api

    _HA_AVAILABLE = True
except ImportError:  # pragma: no cover - offline replay/test environments
    _HA_AVAILABLE = False

_LOGGER = logging.getLogger(__name__)


def _first_coordinator(hass: HomeAssistant) -> PowerSpyCoordinator:
    entry_data = (getattr(hass, "data", None) or {}).get(DOMAIN)
    if isinstance(entry_data, dict):
        for value in entry_data.values():
            if isinstance(value, PowerSpyCoordinator) or hasattr(value, "engine"):
                return value
    if entry_data is not None and hasattr(entry_data, "engine"):
        return entry_data
    raise HomeAssistantError("PowerSpy is not configured")


async def _async_register_frontend(hass: HomeAssistant, coordinator: PowerSpyCoordinator) -> None:
    frontend_dir = str(Path(__file__).parent / "frontend")
    try:
        http = getattr(hass, "http", None)
        if http is not None:
            if hasattr(http, "async_register_static_paths"):
                try:
                    from homeassistant.components.http import StaticPathConfig

                    result = http.async_register_static_paths(
                        [StaticPathConfig(URL_BASE, frontend_dir, False)]
                    )
                except Exception:
                    result = http.async_register_static_paths(
                        [{"url_path": URL_BASE, "path": frontend_dir, "cache_headers": False}]
                    )
                if inspect.isawaitable(result):
                    await result
            elif hasattr(http, "register_static_path"):
                result = http.register_static_path(URL_BASE, frontend_dir, False)
                if inspect.isawaitable(result):
                    await result
    except Exception:
        _LOGGER.debug("PowerSpy static frontend registration failed", exc_info=True)

    panel_enabled = bool(coordinator.config.get(CONF_SIDEBAR_PANEL, True))
    data = hass.data
    card_flag = f"{DOMAIN}_card_registered"
    if not data.get(card_flag):
        add_extra_js = getattr(frontend, "add_extra_js_url", None)
        if callable(add_extra_js):
            try:
                result = add_extra_js(hass, f"{URL_BASE}/powerspy-card.js")
                if inspect.isawaitable(result):
                    await result
                data[card_flag] = True
            except Exception:
                _LOGGER.debug("PowerSpy card JS registration failed", exc_info=True)
    panel_flag = f"{DOMAIN}_panel_registered"
    try:
        if panel_enabled:
            result = panel_custom.async_register_panel(
                hass,
                frontend_url_path=PANEL_URL_PATH,
                webcomponent_name="powerspy-panel",
                sidebar_title=PANEL_TITLE,
                sidebar_icon=PANEL_ICON,
                module_url=f"{URL_BASE}/powerspy-panel.js",
                embed_iframe=False,
                trust_external=False,
                config={},
                require_admin=False,
            )
            if inspect.isawaitable(result):
                await result
            data[panel_flag] = True
        elif data.get(panel_flag):
            result = frontend.async_remove_panel(hass, PANEL_URL_PATH)
            if inspect.isawaitable(result):
                await result
            data[panel_flag] = False
    except Exception:
        _LOGGER.debug("PowerSpy panel registration failed", exc_info=True)


async def async_setup_entry(hass: HomeAssistant, entry: Any) -> bool:
    coordinator = PowerSpyCoordinator(hass, entry)
    await coordinator.async_start()
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = coordinator

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    await _async_register_frontend(hass, coordinator)
    _async_register_services(hass)
    async_register_websocket_api(hass)

    update_listener = entry.add_update_listener(_async_update_listener)
    on_unload = getattr(entry, "async_on_unload", None)
    if callable(on_unload):
        on_unload(update_listener)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: Any) -> bool:
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    coordinator = (hass.data.get(DOMAIN) or {}).pop(entry.entry_id, None)
    if coordinator is not None:
        try:
            await coordinator.async_stop()
        except Exception:
            _LOGGER.debug("PowerSpy coordinator stop failed", exc_info=True)
    if not (hass.data.get(DOMAIN) or {}):
        panel_flag = f"{DOMAIN}_panel_registered"
        if hass.data.get(panel_flag):
            try:
                result = frontend.async_remove_panel(hass, PANEL_URL_PATH)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                pass
            hass.data[panel_flag] = False
        hass.data.pop(DOMAIN, None)
    return bool(unload_ok)


async def _async_update_listener(hass: HomeAssistant, entry: Any) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


def _async_register_services(hass: HomeAssistant) -> None:
    flag = f"{DOMAIN}_services_registered"
    if hass.data.get(flag):
        return

    async def handle_label_load(call: ServiceCall) -> None:
        coordinator = _first_coordinator(hass)
        data = call.data
        cluster = coordinator.label_cluster(
            data["cluster_id"],
            data["name"],
            category=data.get("category"),
            track_energy=data.get("track_energy"),
            linked_entity_id=data.get("linked_entity_id"),
        )
        if cluster is None:
            raise HomeAssistantError(f"Unknown PowerSpy cluster: {data['cluster_id']}")

    async def handle_merge_loads(call: ServiceCall) -> None:
        coordinator = _first_coordinator(hass)
        data = call.data
        cluster = coordinator.merge_clusters(data["source_id"], data["target_id"])
        if cluster is None:
            raise HomeAssistantError("Unknown PowerSpy cluster(s) for merge")

    async def handle_dismiss_load(call: ServiceCall) -> None:
        coordinator = _first_coordinator(hass)
        data = call.data
        if not coordinator.dismiss_cluster(data["cluster_id"]):
            raise HomeAssistantError(f"Unknown PowerSpy cluster: {data['cluster_id']}")

    async def handle_confirm_event(call: ServiceCall) -> None:
        coordinator = _first_coordinator(hass)
        data = call.data
        event = coordinator.confirm_event(
            data["event_id"],
            label=data.get("label"),
            correct=data.get("correct"),
            cluster_id=data.get("cluster_id"),
            name=data.get("name"),
            track_energy=data.get("track_energy"),
        )
        if event is None:
            raise HomeAssistantError(f"Unknown PowerSpy event: {data['event_id']}")

    async def handle_promote_sensor_link(call: ServiceCall) -> None:
        coordinator = _first_coordinator(hass)
        data = call.data
        if data.get("dismissed") is True:
            model = coordinator.dismiss_sensor_model(data["entity_id"], True)
        else:
            model = coordinator.promote_sensor_model(
                data["entity_id"],
                bool(data.get("promoted", True)),
                name=data.get("name"),
            )
        if model is None:
            raise HomeAssistantError(
                f"Unknown PowerSpy sensor model: {data['entity_id']}"
            )

    hass.services.async_register(
        DOMAIN,
        SERVICE_LABEL_LOAD,
        handle_label_load,
        schema=vol.Schema(
            {
                vol.Required("cluster_id"): cv.string,
                vol.Required("name"): cv.string,
                vol.Optional("category"): cv.string,
                vol.Optional("track_energy"): cv.boolean,
                vol.Optional("linked_entity_id"): cv.string,
            }
        ),
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_MERGE_LOADS,
        handle_merge_loads,
        schema=vol.Schema(
            {
                vol.Required("source_id"): cv.string,
                vol.Required("target_id"): cv.string,
            }
        ),
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_DISMISS_LOAD,
        handle_dismiss_load,
        schema=vol.Schema({vol.Required("cluster_id"): cv.string}),
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_CONFIRM_EVENT,
        handle_confirm_event,
        schema=vol.Schema(
            {
                vol.Required("event_id"): cv.string,
                vol.Optional("label"): cv.string,
                vol.Optional("correct"): cv.boolean,
                vol.Optional("cluster_id"): cv.string,
                vol.Optional("name"): cv.string,
                vol.Optional("track_energy"): cv.boolean,
            }
        ),
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_PROMOTE_SENSOR_LINK,
        handle_promote_sensor_link,
        schema=vol.Schema(
            {
                vol.Required("entity_id"): cv.string,
                vol.Optional("promoted", default=True): cv.boolean,
                vol.Optional("dismissed"): cv.boolean,
                vol.Optional("name"): cv.string,
            }
        ),
    )
    hass.data[flag] = True


__all__ = ["async_setup_entry", "async_unload_entry"]
