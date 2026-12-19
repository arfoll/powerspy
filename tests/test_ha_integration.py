"""Home Assistant integration tests using lightweight pure-Python mocks.

These tests run without Home Assistant installed by stubbing the small HA API
surface the integration touches. They verify auto-discovery sanity filters,
config flow defaults/creation, entity registration, dynamic virtual meters,
service registration and WebSocket handlers.
"""

from __future__ import annotations

import asyncio
import sys
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pytest


# --------------------------------------------------------------------- HA stubs
def _module(name: str, package: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    if package:
        mod.__path__ = []
    sys.modules[name] = mod
    return mod


def install_ha_stubs() -> None:
    if "homeassistant" in sys.modules:
        return

    ha = _module("homeassistant", package=True)
    _module("homeassistant.components", package=True)
    _module("homeassistant.helpers", package=True)

    const = _module("homeassistant.const")
    const.EVENT_HOMEASSISTANT_STOP = "homeassistant_stop"

    class UnitOfPower:
        WATT = "W"

    class UnitOfEnergy:
        KILO_WATT_HOUR = "kWh"

    const.UnitOfPower = UnitOfPower
    const.UnitOfEnergy = UnitOfEnergy

    core = _module("homeassistant.core")

    class HomeAssistant:
        pass

    def callback(func):
        return func

    class Event:
        def __init__(self, event_type="", data=None, time_fired=None):
            self.event_type = event_type
            self.data = data or {}
            self.time_fired = time_fired

    class ServiceCall:
        def __init__(self, data=None):
            self.data = data or {}

    core.HomeAssistant = HomeAssistant
    core.Event = Event
    core.ServiceCall = ServiceCall
    core.callback = callback

    exceptions = _module("homeassistant.exceptions")

    class HomeAssistantError(Exception):
        pass

    exceptions.HomeAssistantError = HomeAssistantError

    config_entries = _module("homeassistant.config_entries")

    class ConfigEntry:
        def __init__(self, entry_id="entry1", data=None, options=None):
            self.entry_id = entry_id
            self.data = data or {}
            self.options = options or {}
            self._update_listeners = []
            self._on_unload = []

        def add_update_listener(self, listener):
            self._update_listeners.append(listener)
            return lambda: None

        def async_on_unload(self, callback_func):
            self._on_unload.append(callback_func)

    class ConfigFlow:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__()

        def __init__(self):
            self.hass = None
            self.last_form = None
            self._last_form = None

        def async_show_form(
            self,
            *,
            step_id,
            data_schema=None,
            errors=None,
            description_placeholders=None,
            **kwargs,
        ):
            result = {
                "type": "form",
                "step_id": step_id,
                "data_schema": data_schema,
                "errors": errors or {},
                "description_placeholders": description_placeholders or {},
            }
            self.last_form = result
            self._last_form = result
            return result

        def async_create_entry(self, *, title, data, **kwargs):
            return {"type": "create_entry", "title": title, "data": data}

    class OptionsFlow:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__()

        def async_show_form(self, *, step_id, data_schema=None, errors=None, **kwargs):
            self.last_form = {
                "type": "form",
                "step_id": step_id,
                "data_schema": data_schema,
                "errors": errors or {},
            }
            return self.last_form

        def async_create_entry(self, *, title, data, **kwargs):
            return {"type": "create_entry", "title": title, "data": data}

    config_entries.ConfigEntry = ConfigEntry
    config_entries.ConfigFlow = ConfigFlow
    config_entries.OptionsFlow = OptionsFlow
    config_entries.ConfigFlowResult = dict

    selector = _module("homeassistant.helpers.selector")

    class _Selector:
        def __init__(self, config=None, **kwargs):
            self.config = config
            self.__dict__.update(kwargs)

        def __call__(self, value):
            return value

    class EntitySelectorConfig(_Selector):
        pass

    class SelectSelectorConfig(_Selector):
        pass

    class NumberSelectorConfig(_Selector):
        pass

    class SelectSelectorMode:
        LIST = "list"
        DROPDOWN = "dropdown"

    selector.EntitySelectorConfig = EntitySelectorConfig
    selector.EntitySelector = _Selector
    selector.SelectSelectorConfig = SelectSelectorConfig
    selector.SelectSelector = _Selector
    selector.NumberSelectorConfig = NumberSelectorConfig
    selector.NumberSelector = _Selector
    selector.BooleanSelector = _Selector
    selector.SelectSelectorMode = SelectSelectorMode
    selector.TextSelector = _Selector
    selector.TextSelectorConfig = _Selector

    cv = _module("homeassistant.helpers.config_validation")
    cv.string = str
    cv.boolean = bool

    event = _module("homeassistant.helpers.event")

    def async_track_state_change_event(hass, entity_ids, action):
        entry = (entity_ids, action)
        hass._state_listeners.append(entry)
        return lambda: hass._state_listeners.remove(entry) if entry in hass._state_listeners else None

    def async_track_time_interval(hass, action, interval):
        entry = (action, interval)
        hass._time_listeners.append(entry)
        return lambda: hass._time_listeners.remove(entry) if entry in hass._time_listeners else None

    event.async_track_state_change_event = async_track_state_change_event
    event.async_track_time_interval = async_track_time_interval

    storage = _module("homeassistant.helpers.storage")

    class Store:
        def __init__(self, hass, version, key):
            self.hass = hass
            self.version = version
            self.key = key

        async def async_load(self):
            return getattr(self.hass, "_stored_data", None)

        async def async_save(self, data):
            self.hass._saved_data = data
            self.hass._save_count = getattr(self.hass, "_save_count", 0) + 1

    storage.Store = Store

    dispatcher = _module("homeassistant.helpers.dispatcher")

    def async_dispatcher_send(hass, signal, *args):
        for cb in list(hass._dispatcher_conns.get(signal, [])):
            cb(*args)

    def async_dispatcher_connect(hass, signal, target):
        hass._dispatcher_conns.setdefault(signal, []).append(target)

        def unsub():
            try:
                hass._dispatcher_conns[signal].remove(target)
            except (KeyError, ValueError):
                pass

        return unsub

    dispatcher.async_dispatcher_send = async_dispatcher_send
    dispatcher.async_dispatcher_connect = async_dispatcher_connect

    restore_state = _module("homeassistant.helpers.restore_state")

    class RestoreEntity:
        async def async_get_last_state(self):
            hass = getattr(self, "hass", None)
            if hass is None:
                return None
            return getattr(hass, "_restore_states", {}).get(self.unique_id)

    restore_state.RestoreEntity = RestoreEntity

    sensor = _module("homeassistant.components.sensor")

    class Entity:
        _attr_should_poll = True
        _attr_has_entity_name = False
        _attr_name = None
        _attr_unique_id = None
        _attr_icon = None

        def __init__(self):
            self.hass = None
            self.entity_id = None

        @property
        def name(self):
            return self._attr_name

        @property
        def unique_id(self):
            return self._attr_unique_id

        @property
        def available(self):
            return True

        def async_write_ha_state(self):
            if self.hass is not None:
                self.hass._written_states.append(self)

    class SensorEntity(Entity):
        pass

    class SensorDeviceClass:
        POWER = "power"
        ENERGY = "energy"

    class SensorStateClass:
        MEASUREMENT = "measurement"
        TOTAL_INCREASING = "total_increasing"

    sensor.SensorEntity = SensorEntity
    sensor.SensorDeviceClass = SensorDeviceClass
    sensor.SensorStateClass = SensorStateClass

    _module("homeassistant.components.binary_sensor")
    binary_sensor = sys.modules["homeassistant.components.binary_sensor"]

    class BinarySensorEntity(Entity):
        pass

    class BinarySensorDeviceClass:
        POWER = "power"

    binary_sensor.BinarySensorEntity = BinarySensorEntity
    binary_sensor.BinarySensorDeviceClass = BinarySensorDeviceClass

    _module("homeassistant.components.event")
    event_component = sys.modules["homeassistant.components.event"]

    class EventEntity(Entity):
        _attr_event_types = []

        def __init__(self):
            super().__init__()
            self._triggered_events = []

        def _trigger_event(self, event_type, event_data):
            if not hasattr(self, "_triggered_events"):
                self._triggered_events = []
            self._triggered_events.append((event_type, event_data))

    event_component.EventEntity = EventEntity

    frontend = _module("homeassistant.components.frontend")
    frontend.async_register_built_in_panel = lambda hass, **kwargs: hass._panels.__setitem__(
        kwargs.get("frontend_url_path", ""), kwargs
    )
    frontend.async_remove_panel = lambda hass, path: hass._panels.pop(path, None)
    frontend.add_extra_js_url = lambda hass, url: hass._extra_js.append(url)

    panel_custom = _module("homeassistant.components.panel_custom")

    def async_register_panel(hass, **kwargs):
        config = dict(kwargs.get("config") or {})
        config["_panel_custom"] = {
            "name": kwargs.get("webcomponent_name"),
            "module_url": kwargs.get("module_url"),
            "embed_iframe": kwargs.get("embed_iframe", False),
            "trust_external": kwargs.get("trust_external", False),
            "handle_safe_area": kwargs.get("handle_safe_area", False),
        }
        frontend.async_register_built_in_panel(
            hass,
            component_name="custom",
            sidebar_title=kwargs.get("sidebar_title"),
            sidebar_icon=kwargs.get("sidebar_icon"),
            frontend_url_path=kwargs.get("frontend_url_path"),
            config=config,
            require_admin=kwargs.get("require_admin", False),
        )

    panel_custom.async_register_panel = async_register_panel

    http = _module("homeassistant.components.http")

    class StaticPathConfig:
        def __init__(self, url_path, path, cache_headers=False):
            self.url_path = url_path
            self.path = path
            self.cache_headers = cache_headers

    http.StaticPathConfig = StaticPathConfig

    ws = _module("homeassistant.components.websocket_api")

    def websocket_command(schema):
        def decorator(func):
            func._ws_schema = schema
            return func

        return decorator

    def async_response(func):
        return func

    def async_register_command(hass, command):
        hass._ws_commands.append(command)

    ws.websocket_command = websocket_command
    ws.async_response = async_response
    ws.async_register_command = async_register_command


@dataclass
class FakeState:
    entity_id: str
    state: Any
    attributes: dict[str, Any]
    domain: str = ""

    def __post_init__(self):
        if not self.domain and "." in self.entity_id:
            self.domain = self.entity_id.split(".", 1)[0]


class FakeStates:
    def __init__(self, states=None):
        self._states = {s.entity_id: s for s in (states or [])}

    def async_all(self):
        return list(self._states.values())

    def get(self, entity_id):
        return self._states.get(entity_id)

    def set(self, state):
        self._states[state.entity_id] = state


class FakeServices:
    def __init__(self):
        self.registered = {}

    def async_register(self, domain, service, handler, schema=None):
        self.registered[(domain, service)] = (handler, schema)


class FakeBus:
    def __init__(self):
        self.listeners = []

    def async_listen_once(self, event_type, listener):
        self.listeners.append((event_type, listener))
        return lambda: None


class FakeConfigEntries:
    def __init__(self):
        self.forwarded = []
        self.unloaded = []
        self.reloaded = []

    async def async_forward_entry_setups(self, entry, platforms):
        self.forwarded.append((entry, list(platforms)))

    async def async_unload_platforms(self, entry, platforms):
        self.unloaded.append((entry, list(platforms)))
        return True

    async def async_reload(self, entry_id):
        self.reloaded.append(entry_id)


class FakeHttp:
    def __init__(self):
        self.static_paths = []

    async def async_register_static_paths(self, configs):
        self.static_paths.extend(configs)


class FakeHass:
    def __init__(self, states=None, data=None):
        self.states = FakeStates(states)
        self.data = {} if data is None else data
        self.bus = FakeBus()
        self.services = FakeServices()
        self.config_entries = FakeConfigEntries()
        self.http = FakeHttp()
        self.entity_registry = None
        self._state_listeners = []
        self._time_listeners = []
        self._dispatcher_conns = {}
        self._panels = {}
        self._extra_js = []
        self._written_states = []
        self._ws_commands = []
        self._stored_data = None
        self._saved_data = None

    def async_create_task(self, coro):
        try:
            loop = asyncio.get_running_loop()
            return loop.create_task(coro)
        except RuntimeError:
            coro.close()
        except Exception:
            try:
                coro.close()
            except Exception:
                pass
            return None
        return None


class FakeEntry:
    def __init__(self, entry_id="entry1", data=None, options=None):
        self.entry_id = entry_id
        self.data = data or {}
        self.options = options or {}
        self._unload_callbacks = []
        self._update_listeners = []

    def add_update_listener(self, listener):
        self._update_listeners.append(listener)
        return lambda: None

    def async_on_unload(self, cb):
        self._unload_callbacks.append(cb)


class FakeConnection:
    def __init__(self):
        self.results = []
        self.errors = []
        self.messages = []
        self.subscriptions = {}

    def send_result(self, msg_id, result):
        self.results.append((msg_id, result))

    def send_error(self, msg_id, code, message):
        self.errors.append((msg_id, code, message))

    def send_message(self, message):
        self.messages.append(message)


# ----------------------------------------- ensure fresh package with HA stubs
_PRE_EXISTING_HA = {
    name: mod for name, mod in sys.modules.items() if name.startswith("homeassistant")
}
install_ha_stubs()
sys.modules.pop("custom_components.powerspy", None)
for _name in list(sys.modules):
    if _name.startswith("custom_components.powerspy") and ".engine" not in _name and _name != "custom_components.powerspy.engine":
        sys.modules.pop(_name, None)

import custom_components.powerspy as powerspy  # noqa: E402
from custom_components.powerspy import (  # noqa: E402
    binary_sensor,
    config_flow,
    const,
    coordinator as coordinator_mod,
    discovery,
    sensor,
    websocket_api,
)
from custom_components.powerspy.coordinator import PowerSpyCoordinator  # noqa: E402
from custom_components.powerspy.engine import (  # noqa: E402
    LoadCycle,
    PowerSpyEngine,
    SensorPowerModel,
)


@pytest.fixture(scope="module", autouse=True)
def _restore_ha_modules_after_module():
    """Keep the fake Home Assistant modules isolated to this test module."""
    yield
    for name in list(sys.modules):
        if name.startswith("homeassistant") and name not in _PRE_EXISTING_HA:
            sys.modules.pop(name, None)
    for name, mod in _PRE_EXISTING_HA.items():
        sys.modules[name] = mod
    for name in list(sys.modules):
        if name.startswith("custom_components.powerspy") and not (
            name == "custom_components.powerspy.engine"
            or name.startswith("custom_components.powerspy.engine.")
        ):
            sys.modules.pop(name, None)


def _base_discovery_states():
    return [
        FakeState(
            "sensor.total_power",
            "2000",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "House Total Power"},
        ),
        FakeState(
            "sensor.phase_a_power",
            "800",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Phase A Power"},
        ),
        FakeState(
            "sensor.phase_b_power",
            "700",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Phase B Power"},
        ),
        FakeState(
            "sensor.phase_c_power",
            "500",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Phase C Power"},
        ),
        FakeState(
            "sensor.phase_a_current",
            "3.5",
            {"unit_of_measurement": "A", "device_class": "current", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.phase_a_voltage",
            "230",
            {"unit_of_measurement": "V", "device_class": "voltage", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.solar_power",
            "1500",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Solar Power"},
        ),
        FakeState(
            "sensor.dishwasher_power",
            "450",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Dishwasher Power"},
        ),
        FakeState(
            "sensor.network_rack_power",
            "70",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement", "friendly_name": "Network Rack Power"},
        ),
        # Thermal kW sensor: 8 kW exceeds total house load (2 kW) -> contextual.
        FakeState(
            "sensor.cu401b_s_compressor_power",
            "8.0",
            {"unit_of_measurement": "kW", "device_class": "power", "state_class": "measurement", "friendly_name": "CU401B Compressor Power"},
        ),
        # Excluded: limit/rating/non-measurement/forecast/raw/disabled/unavailable/energy.
        FakeState(
            "sensor.power_limit",
            "9999",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.load_power_rating",
            "3000",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.power_forecast",
            "3000",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.ev_power_total_increasing",
            "15",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "total_increasing"},
        ),
        FakeState(
            "sensor.total_energy",
            "15.5",
            {"unit_of_measurement": "kWh", "device_class": "energy", "state_class": "total_increasing"},
        ),
        FakeState(
            "sensor.raw_power",
            "200",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.disabled_power",
            "200",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.offline_power",
            "unavailable",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        # Contextual/specialized sensors
        FakeState("binary_sensor.heat_pump_compressor", "on", {"friendly_name": "Heat Pump Compressor"}),
        FakeState("binary_sensor.unavailable_heat_pump", "unknown", {"friendly_name": "Heat Pump Unknown"}),
        FakeState("light.kitchen", "on", {"friendly_name": "Kitchen Light"}),
        FakeState("media_player.lounge_tv", "playing", {"friendly_name": "Lounge TV"}),
        FakeState("sensor.kitchen_water_flow", "4.2", {"unit_of_measurement": "L/min", "friendly_name": "Kitchen Water Flow"}),
        FakeState(
            "sensor.bathroom_humidity",
            "55",
            {"unit_of_measurement": "%", "device_class": "humidity", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.kitchen_pm25",
            "12",
            {"unit_of_measurement": "µg/m³", "device_class": "pm25", "state_class": "measurement"},
        ),
        FakeState("binary_sensor.oven_door", "off", {"device_class": "door"}),
        FakeState("zone.home", "2", {}),
        FakeState("person.alice", "home", {}),
        FakeState("device_tracker.phone", "home", {}),
        FakeState("switch.coffee_maker", "off", {}),
    ]


def test_discovery_sanity_filters_and_contextual_grouping():
    hass = FakeHass(
        states=_base_discovery_states(),
        data={
            "entity_registry": {"sensor.disabled_power": {"disabled_by": "user"}},
        },
    )
    # discovery only uses entity_registry via registry helper; our FakeHass maps
    # the registry through getattr; attach it explicitly.
    hass.entity_registry = {
        "sensor.disabled_power": {"entity_id": "sensor.disabled_power", "disabled_by": "user"}
    }
    result = discovery.discover_entities(hass)

    assert result["topology"] == const.TOPOLOGY_3_PHASE
    main = result["main"]
    assert main["total_entity"] == "sensor.total_power"
    assert main["phase_a_entity"] == "sensor.phase_a_power"
    assert main["phase_b_entity"] == "sensor.phase_b_power"
    assert main["phase_c_entity"] == "sensor.phase_c_power"
    assert main["solar_entity"] == "sensor.solar_power"
    assert main["phase_a_current"] == "sensor.phase_a_current"
    assert main["phase_a_voltage"] == "sensor.phase_a_voltage"

    # Safe sub-meters only.
    assert "sensor.dishwasher_power" in result["submeters"]
    assert "sensor.network_rack_power" in result["submeters"]
    for excluded in (
        "sensor.total_power",
        "sensor.phase_a_power",
        "sensor.solar_power",
        "sensor.cu401b_s_compressor_power",
        "sensor.power_limit",
        "sensor.load_power_rating",
        "sensor.power_forecast",
        "sensor.ev_power_total_increasing",
        "sensor.total_energy",
        "sensor.raw_power",
        "sensor.disabled_power",
        "sensor.offline_power",
    ):
        assert excluded not in result["submeters"], excluded

    # Thermal kW sensor exceeding total load is flagged as contextual HVAC.
    flagged = result["flagged_contextual_power"]
    assert len(flagged) == 1
    assert flagged[0]["entity_id"] == "sensor.cu401b_s_compressor_power"
    assert flagged[0]["reason"] == "exceeds_total_load"
    assert flagged[0]["value_w"] == 8000.0
    assert flagged[0]["house_load_w"] == 2000.0
    assert "sensor.cu401b_s_compressor_power" in result["contextual"]["hvac"]
    assert "binary_sensor.heat_pump_compressor" in result["contextual"]["hvac"]
    assert "binary_sensor.unavailable_heat_pump" not in result["contextual_entities"]

    ctx = result["contextual"]
    assert "light.kitchen" in ctx["lights"]
    assert "media_player.lounge_tv" in ctx["media"]
    assert "sensor.kitchen_water_flow" in ctx["water"]
    assert "sensor.bathroom_humidity" in ctx["humidity_temp"]
    assert "sensor.kitchen_pm25" in ctx["air_quality"]
    assert "zone.home" in ctx["occupancy"]
    assert "person.alice" in ctx["occupancy"]
    assert "binary_sensor.oven_door" in ctx["vibration_contact"]
    assert "device_tracker.phone" in ctx["network"]
    assert "switch.coffee_maker" in ctx["other"]
    # None of the excluded/unavailable entities leak into contextual lists.
    all_ctx = set(result["contextual_entities"])
    for excluded in (
        "sensor.total_power",
        "sensor.dishwasher_power",
        "sensor.power_limit",
        "sensor.offline_power",
        "sensor.disabled_power",
        "sensor.total_energy",
    ):
        assert excluded not in all_ctx


def test_discovery_suggestions_for_net_load_and_single_phase_topologies():
    states = [
        FakeState(
            "sensor.grid_export_power",
            "900",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.solar_power",
            "2100",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.battery_charge_power",
            "300",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
        FakeState(
            "sensor.battery_discharge_power",
            "100",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        ),
    ]
    result = discovery.discover_entities(FakeHass(states=states))
    assert result["topology"] == const.TOPOLOGY_NET_LOAD
    assert result["main"]["solar_entity"] == "sensor.solar_power"
    assert result["main"]["grid_export_entity"] == "sensor.grid_export_power"
    assert result["main"]["battery_charge_entity"] == "sensor.battery_charge_power"
    assert result["main"]["battery_discharge_entity"] == "sensor.battery_discharge_power"
    assert result["submeters"] == []

    single = discovery.discover_entities(
        FakeHass(
            states=[
                FakeState(
                    "sensor.load_power",
                    "650",
                    {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
                )
            ]
        )
    )
    assert single["topology"] == const.TOPOLOGY_SINGLE_PHASE
    assert single["main"]["total_entity"] == "sensor.load_power"
    assert single["submeters"] == []


def test_config_flow_prefills_safe_submeters_and_creates_entry():
    hass = FakeHass(states=_base_discovery_states())
    hass.entity_registry = {
        "sensor.disabled_power": {"entity_id": "sensor.disabled_power", "disabled_by": "user"}
    }
    flow = config_flow.PowerSpyConfigFlow()
    flow.hass = hass

    async def run():
        form1 = await flow.async_step_user()
        assert form1["type"] == "form" and form1["step_id"] == "user"
        assert flow._discovery["topology"] == const.TOPOLOGY_3_PHASE
        assert "sensor.cu401b_s_compressor_power" not in flow._discovery["submeters"]
        assert "sensor.dishwasher_power" in flow._discovery["submeters"]

        # Submit main meter selections -> advances to the sub-meter step.
        after_main = await flow.async_step_user(
            {
                const.CONF_TOPOLOGY: const.TOPOLOGY_3_PHASE,
                const.CONF_TOTAL_ENTITY: "sensor.total_power",
                const.CONF_PHASE_A_ENTITY: "sensor.phase_a_power",
                const.CONF_PHASE_B_ENTITY: "sensor.phase_b_power",
                const.CONF_PHASE_C_ENTITY: "sensor.phase_c_power",
            }
        )
        assert after_main["step_id"] == "submeters"

        form2 = await flow.async_step_submeters()
        assert form2["step_id"] == "submeters"
        assert form2["data_schema"] is not None
        assert form2["step_id"] == "submeters"
        form3 = await flow.async_step_submeters(
            {const.CONF_SUBMETERS: ["sensor.dishwasher_power"]}
        )
        assert form3["step_id"] == "context"
        form4 = await flow.async_step_context(
            {
                const.CONF_AUTO_WATCH: ["hvac", "water", "occupancy"],
                const.CONF_CONTEXTUAL_ENTITIES: ["light.kitchen"],
                const.CONF_EXCLUDE_ENTITIES: ["switch.coffee_maker"],
            }
        )
        assert form4["step_id"] == "tuning"
        created = await flow.async_step_tuning(
            {
                const.CONF_MIN_EDGE_W: 30,
                const.CONF_SENSITIVITY: "high",
                const.CONF_RECONCILE_WINDOW_S: 20,
                const.CONF_SIDEBAR_PANEL: True,
            }
        )
        assert created["type"] == "create_entry"
        data = created["data"]
        assert data[const.CONF_TOPOLOGY] == const.TOPOLOGY_3_PHASE
        assert data[const.CONF_TOTAL_ENTITY] == "sensor.total_power"
        assert data[const.CONF_SUBMETERS] == ["sensor.dishwasher_power"]
        assert data[const.CONF_MIN_EDGE_W] == 30.0
        assert data[const.CONF_SENSITIVITY] == "high"
        assert data[const.CONF_RECONCILE_WINDOW_S] == 20.0
        assert data[const.CONF_SIDEBAR_PANEL] is True

    asyncio.run(run())


def _make_coordinator(hass=None, entry=None, states=None, data=None):
    entry = entry or FakeEntry(
        data={
            const.CONF_TOPOLOGY: const.TOPOLOGY_SINGLE_PHASE,
            const.CONF_TOTAL_ENTITY: "sensor.main_power",
            const.CONF_AUTO_WATCH: [],
        }
    )
    if states is None:
        states = [
            FakeState(
                "sensor.main_power",
                "500",
                {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
            )
        ]
    hass = hass or FakeHass(states=states, data=data or {})
    coordinator = PowerSpyCoordinator(hass, entry)
    return hass, entry, coordinator


async def _attach_entities(hass, entities):
    for entity in entities:
        entity.hass = hass
        if hasattr(entity, "async_added_to_hass"):
            await entity.async_added_to_hass()


def _setup_coordinator_sync():
    hass, entry, coordinator = _make_coordinator()
    asyncio.run(coordinator.async_start())
    hass.data.setdefault(const.DOMAIN, {})[entry.entry_id] = coordinator
    return hass, entry, coordinator


def test_entities_dynamic_virtual_meters_and_event_platform():
    hass, entry, coordinator = _setup_coordinator_sync()

    async def run():
        # Core sensor setup (sync callback in HA; capture entities).
        sensor_entities = []
        await sensor.async_setup_entry(hass, entry, sensor_entities.extend)
        assert len(sensor_entities) == 6
        names = {e.name for e in sensor_entities}
        assert {
            "PowerSpy Total Load",
            "PowerSpy Submetered Power",
            "PowerSpy Inferred Power",
            "PowerSpy Unexplained Power",
            "PowerSpy Active Guesses",
            "PowerSpy Last Event",
        } <= names
        await _attach_entities(hass, sensor_entities)
        total_sensor = next(e for e in sensor_entities if e.name == "PowerSpy Total Load")
        assert total_sensor.native_value == 500.0
        unexplained_sensor = next(
            e for e in sensor_entities if e.name == "PowerSpy Unexplained Power"
        )
        attrs = unexplained_sensor.extra_state_attributes
        assert "per_phase_unexplained_w" in attrs
        assert attrs["per_phase"]["total"]["aggregate_w"] == 500.0

        binary_entities = []
        await binary_sensor.async_setup_entry(hass, entry, binary_entities.extend)
        assert binary_entities == []

        event_entities = []
        await event_platform_setup(hass, entry, event_entities)
        assert len(event_entities) == 1
        event_entity = event_entities[0]
        event_entity.hass = hass
        await event_entity.async_added_to_hass()

        # Create and promote a cluster -> dynamic power, energy and binary entities.
        cluster = coordinator.engine.clusterer.observe_cycle(
            LoadCycle(
                id="cy1",
                phase="a",
                start_ts=100.0,
                end_ts=400.0,
                steady_w=2000.0,
                peak_w=2000.0,
                pf=0.99,
                duration_s=300.0,
            )
        )
        coordinator.label_cluster(
            cluster.cluster_id, "Kettle", category="kitchen", track_energy=True
        )
        assert f"cluster:{cluster.cluster_id}" in coordinator.engine.virtual_meters
        # Dispatcher dynamically added power + energy sensors without restart.
        assert len(sensor_entities) == 8
        dynamic = sensor_entities[6:]
        power_sensor = next(e for e in dynamic if "Power" in e.name and "Energy" not in e.name)
        energy_sensor = next(e for e in dynamic if "Energy" in e.name)
        assert power_sensor.name == "PowerSpy Kettle Power"
        assert energy_sensor.name == "PowerSpy Kettle Energy"
        assert power_sensor.unique_id.endswith("_cluster:c0001_power")
        await _attach_entities(hass, dynamic)
        assert power_sensor.native_value == 0.0
        assert energy_sensor.native_value == 0.0

        # Promoting a sensor model dynamically adds its binary + power/energy entities.
        model = SensorPowerModel(
            entity_id="binary_sensor.heat_pump",
            domain="binary_sensor",
            sensor_kind="binary",
            phase="a",
            state_watts_map={"on": 820.0},
            state_samples={"on": [820.0, 820.0, 820.0]},
            sample_count=3,
            confidence=0.9,
            correlation_score=0.9,
            name="Heat Pump",
        )
        coordinator.engine.fusion.learner._models[model.entity_id] = model
        coordinator.promote_sensor_model(model.entity_id, True)
        assert len(sensor_entities) == 10
        assert len(binary_entities) == 2
        cluster_bin = next(e for e in binary_entities if "Kettle" in e.name)
        active_bin = next(e for e in binary_entities if "Heat Pump" in e.name)
        assert active_bin.name == "PowerSpy Heat Pump Active"
        await _attach_entities(hass, binary_entities)

        # Mutate virtual meter values and verify entity states/attributes.
        vm_key = f"cluster:{cluster.cluster_id}"
        coordinator.engine.virtual_meters[vm_key]["power_w"] = 1500.0
        coordinator.engine.virtual_meters[vm_key]["energy_kwh"] = 1.234567
        coordinator.engine.virtual_meters[vm_key]["active"] = True
        assert power_sensor.native_value == 1500.0
        assert energy_sensor.native_value == 1.234567
        assert energy_sensor.extra_state_attributes["cluster_id"] == cluster.cluster_id
        assert cluster_bin.is_on is True
        assert cluster_bin.extra_state_attributes["estimated_watts"] == 1500.0
        assert active_bin.is_on is False
        coordinator.engine.virtual_meters[f"sensor:{model.entity_id}"]["power_w"] = 820.0
        coordinator.engine.virtual_meters[f"sensor:{model.entity_id}"]["active"] = True
        assert active_bin.is_on is True
        assert active_bin.extra_state_attributes["estimated_watts"] == 820.0

        # Event entity triggers native load_on event with rich payload.
        coordinator.engine._emit_event(
            500.0,
            "load_on",
            phase="a",
            delta_w=2000.0,
            name="Kettle",
            confidence=0.9,
            reasons=["test reason"],
            cluster_id=cluster.cluster_id,
        )
        coordinator._notify_listeners()
        assert event_entity._triggered_events
        event_type, payload = event_entity._triggered_events[-1]
        assert event_type == "load_on"
        assert payload["name"] == "Kettle"
        assert payload["watts"] == 2000.0
        assert payload["cluster_id"] == cluster.cluster_id

        # State-change callback updates live total sensor value.
        new_state = FakeState(
            "sensor.main_power",
            "900",
            {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
        )
        hass.states.set(new_state)
        event = types.SimpleNamespace(
            data={"entity_id": "sensor.main_power", "new_state": new_state},
            time_fired=datetime.now(timezone.utc),
        )
        coordinator._async_state_changed(event)
        assert total_sensor.native_value == 900.0
        # Saving works via store and doesn't raise.
        await coordinator.async_save()
        assert hass._saved_data is not None

    asyncio.run(run())


async def event_platform_setup(hass, entry, add_entities):
    from custom_components.powerspy import event as event_component

    await event_component.async_setup_entry(hass, entry, add_entities.extend)


def test_websocket_commands_and_errors():
    hass, entry, coordinator = _setup_coordinator_sync()

    async def run():
        websocket_api.async_register_websocket_api(hass)
        assert len(hass._ws_commands) == len(websocket_api.COMMANDS)
        websocket_api.async_register_websocket_api(hass)  # idempotent
        assert len(hass._ws_commands) == len(websocket_api.COMMANDS)

        conn = FakeConnection()
        await websocket_api.websocket_snapshot(hass, conn, {"id": 1})
        assert conn.results[-1][0] == 1
        assert "total_w" in conn.results[-1][1]
        assert conn.results[-1][1]["total_w"] == 500.0

        await websocket_api.websocket_events(hass, conn, {"id": 2})
        assert "events" in conn.results[-1][1]

        # Create clusters via cycle observation.
        c1 = coordinator.engine.clusterer.observe_cycle(
            LoadCycle("cy1", "a", 100.0, 400.0, 2000.0, 2000.0, pf=0.99, duration_s=300.0)
        )
        c2 = coordinator.engine.clusterer.observe_cycle(
            LoadCycle("cy2", "b", 1000.0, 2800.0, 1500.0, 1500.0, pf=0.65, duration_s=1800.0)
        )
        c3 = coordinator.engine.clusterer.observe_cycle(
            LoadCycle("cy3", "c", 2000.0, 3200.0, 90.0, 90.0, pf=0.7, duration_s=1200.0)
        )
        await websocket_api.websocket_clusters(hass, conn, {"id": 3})
        assert len(conn.results[-1][1]["clusters"]) == 3

        await websocket_api.websocket_label_cluster(
            hass,
            conn,
            {"id": 4, "cluster_id": c1.cluster_id, "name": "Kettle", "track_energy": True},
        )
        assert conn.results[-1][1]["cluster"]["name"] == "Kettle"
        assert f"cluster:{c1.cluster_id}" in coordinator.engine.virtual_meters

        await websocket_api.websocket_promote_cluster(
            hass, conn, {"id": 5, "cluster_id": c2.cluster_id, "track_energy": True}
        )
        assert conn.results[-1][1]["cluster"]["track_energy"] is True

        await websocket_api.websocket_merge_clusters(
            hass, conn, {"id": 6, "source_id": c2.cluster_id, "target_id": c1.cluster_id}
        )
        assert conn.results[-1][1]["cluster"]["cluster_id"] == c1.cluster_id

        await websocket_api.websocket_dismiss_cluster(
            hass, conn, {"id": 7, "cluster_id": c3.cluster_id}
        )
        assert conn.results[-1][1]["success"] is True

        await websocket_api.websocket_sensor_models(hass, conn, {"id": 8})
        payload = conn.results[-1][1]
        assert "sensor_models" in payload
        assert "submeter_phase_map" in payload
        assert "active_cues" in payload

        # Sensor model promotion command.
        model = SensorPowerModel(
            entity_id="binary_sensor.heat_pump",
            domain="binary_sensor",
            sensor_kind="binary",
            phase="a",
            state_watts_map={"on": 820.0},
            state_samples={"on": [820.0, 820.0, 820.0]},
            sample_count=3,
            confidence=0.9,
            name="Heat Pump",
        )
        coordinator.engine.fusion.learner._models[model.entity_id] = model
        await websocket_api.websocket_promote_sensor_model(
            hass, conn, {"id": 9, "entity_id": model.entity_id, "promoted": True}
        )
        assert conn.results[-1][1]["model"]["promoted"] is True
        assert f"sensor:{model.entity_id}" in coordinator.engine.virtual_meters

        # Event feedback command.
        event = coordinator.engine._emit_event(
            500.0,
            "load_on",
            phase="a",
            delta_w=2000.0,
            name="Unknown",
            confidence=0.3,
            cluster_id=c1.cluster_id,
        )
        await websocket_api.websocket_feedback_event(
            hass,
            conn,
            {"id": 10, "event_id": event.id, "label": "Kettle", "correct": True, "cluster_id": c1.cluster_id},
        )
        assert conn.results[-1][1]["event"]["feedback"]["label"] == "Kettle"
        assert coordinator.engine.clusterer.get_cluster(c1.cluster_id).name == "Kettle"

        # Not-found errors.
        error_count = len(conn.errors)
        await websocket_api.websocket_dismiss_cluster(
            hass, conn, {"id": 11, "cluster_id": "does-not-exist"}
        )
        await websocket_api.websocket_feedback_event(
            hass, conn, {"id": 12, "event_id": "does-not-exist"}
        )
        await websocket_api.websocket_promote_sensor_model(
            hass, conn, {"id": 13, "entity_id": "binary_sensor.missing"}
        )
        assert len(conn.errors) == error_count + 3
        assert all(code == "not_found" for _, code, _ in conn.errors[error_count:])

        # Not configured error when no coordinator.
        hass.data.pop(const.DOMAIN, None)
        await websocket_api.websocket_snapshot(hass, conn, {"id": 14})
        assert conn.errors[-1][1] == "not_found"

    asyncio.run(run())


def test_setup_entry_registers_services_frontend_and_unload():
    hass = FakeHass(
        states=[
            FakeState(
                "sensor.main_power",
                "500",
                {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"},
            )
        ]
    )
    entry = FakeEntry(
        data={
            const.CONF_TOPOLOGY: const.TOPOLOGY_SINGLE_PHASE,
            const.CONF_TOTAL_ENTITY: "sensor.main_power",
            const.CONF_AUTO_WATCH: [],
            const.CONF_SIDEBAR_PANEL: True,
        }
    )

    async def run():
        ok = await powerspy.async_setup_entry(hass, entry)
        assert ok is True
        assert hass.config_entries.forwarded
        forwarded_entry, platforms = hass.config_entries.forwarded[0]
        assert forwarded_entry is entry
        assert platforms == const.PLATFORMS
        assert entry.entry_id in hass.data[const.DOMAIN]
        assert const.SERVICE_LABEL_LOAD in {s for _, s in hass.services.registered}
        assert const.SERVICE_MERGE_LOADS in {s for _, s in hass.services.registered}
        assert const.SERVICE_DISMISS_LOAD in {s for _, s in hass.services.registered}
        assert const.SERVICE_CONFIRM_EVENT in {s for _, s in hass.services.registered}
        assert const.SERVICE_PROMOTE_SENSOR_LINK in {s for _, s in hass.services.registered}
        assert hass._ws_commands
        assert const.PANEL_URL_PATH in hass._panels
        panel = hass._panels[const.PANEL_URL_PATH]
        assert panel["component_name"] == "custom"
        custom_config = panel["config"]["_panel_custom"]
        assert custom_config["name"] == "powerspy-panel"
        assert custom_config["module_url"] == f"{const.URL_BASE}/powerspy-panel.js"
        assert hass.http.static_paths
        assert hass._state_listeners  # subscribed to configured entities

        coordinator = hass.data[const.DOMAIN][entry.entry_id]
        cluster = coordinator.engine.clusterer.observe_cycle(
            LoadCycle("cy1", "a", 100.0, 400.0, 2000.0, 2000.0, pf=0.99, duration_s=300.0)
        )
        handler, _schema = hass.services.registered[(const.DOMAIN, const.SERVICE_LABEL_LOAD)]
        await handler(
            powerspy.ServiceCall(
                {
                    "cluster_id": cluster.cluster_id,
                    "name": "Kettle",
                    "track_energy": True,
                }
            )
        )
        assert coordinator.engine.clusterer.get_cluster(cluster.cluster_id).name == "Kettle"
        assert f"cluster:{cluster.cluster_id}" in coordinator.engine.virtual_meters

        # Missing cluster raises HomeAssistantError.
        try:
            await handler(
                powerspy.ServiceCall({"cluster_id": "missing", "name": "Nope"})
            )
            assert False, "Expected HomeAssistantError"
        except powerspy.HomeAssistantError:
            pass

        unloaded = await powerspy.async_unload_entry(hass, entry)
        assert unloaded is True
        assert hass.config_entries.unloaded
        assert const.PANEL_URL_PATH not in hass._panels
        assert hass._saved_data is not None

    asyncio.run(run())


def test_ha_improvements_three_phase_areas_device_info_card_and_ws():
    states = [
        FakeState("sensor.total_power", "900", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_a_power", "400", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_b_power", "300", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_c_power", "200", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.aqara_th_04_humidity", "48", {"unit_of_measurement": "%", "device_class": "humidity", "state_class": "measurement"}),
    ]
    hass = FakeHass(states=states)
    hass.config = types.SimpleNamespace(time_zone="Europe/Berlin")
    hass.entity_registry = {
        "sensor.aqara_th_04_humidity": {"entity_id": "sensor.aqara_th_04_humidity", "device_id": "dev_bath_1", "area_id": None}
    }
    hass.device_registry = {
        "dev_bath_1": {"id": "dev_bath_1", "area_id": "area_bath"}
    }
    hass.area_registry = {
        "area_bath": {"id": "area_bath", "name": "Bathroom"}
    }
    entry = FakeEntry(
        entry_id="entry_3p",
        data={
            const.CONF_TOPOLOGY: const.TOPOLOGY_3_PHASE,
            const.CONF_TOTAL_ENTITY: "sensor.total_power",
            const.CONF_PHASE_A_ENTITY: "sensor.phase_a_power",
            const.CONF_PHASE_B_ENTITY: "sensor.phase_b_power",
            const.CONF_PHASE_C_ENTITY: "sensor.phase_c_power",
            const.CONF_AUTO_WATCH: [],
            const.CONF_CONTEXTUAL_ENTITIES: ["sensor.aqara_th_04_humidity"],
            const.CONF_REGION: const.REGION_NA_120V,
            const.CONF_SIDEBAR_PANEL: True,
        },
    )

    async def run():
        await powerspy.async_setup_entry(hass, entry)
        coordinator = hass.data[const.DOMAIN][entry.entry_id]

        # 3-phase mode must NOT watch total_entity as a duplicate meter.
        assert "sensor.total_power" not in coordinator._entity_roles
        assert "sensor.phase_a_power" in coordinator._entity_roles
        # Timezone and region propagated.
        assert coordinator.engine.config.region == const.REGION_NA_120V
        assert coordinator.engine.config.tz_name == "Europe/Berlin"
        # HA area resolved through device_registry -> area_registry!
        assert coordinator._entity_areas["sensor.aqara_th_04_humidity"] == "bathroom"
        # Card JS automatically registered with frontend.
        assert any("powerspy-card.js" in url for url in hass._extra_js)

        # Trigger humidity rise on generic entity -> emits cue with area="bathroom".
        new_hum = FakeState(
            "sensor.aqara_th_04_humidity",
            "54",
            {"unit_of_measurement": "%", "device_class": "humidity", "state_class": "measurement"},
        )
        hass.states.set(new_hum)
        coordinator._async_state_changed(
            types.SimpleNamespace(
                data={"entity_id": "sensor.aqara_th_04_humidity", "new_state": new_hum},
                time_fired=datetime.now(timezone.utc),
            )
        )
        cues = coordinator.engine.fusion.active_cues()
        assert any(c.cue_type == "humidity_rise" and c.area == "bathroom" for c in cues)

        # Device info & snapshot caching & dynamic VM rename.
        sensor_entities = []
        await sensor.async_setup_entry(hass, entry, sensor_entities.extend)
        assert sensor_entities[0].device_info["identifiers"] == {(const.DOMAIN, "entry_3p")}
        s1 = coordinator.latest_snapshot()
        s2 = coordinator.latest_snapshot()
        assert s1 is s2  # cached within the same update cycle

        cluster = coordinator.engine.clusterer.observe_cycle(
            LoadCycle("cy_r", "a", 10.0, 200.0, 1500.0, 1500.0, pf=0.98, duration_s=190.0)
        )
        coordinator.label_cluster(cluster.cluster_id, "Old Name", track_energy=True)
        vm_power = next(e for e in sensor_entities if getattr(e, "vm_key", None) == f"cluster:{cluster.cluster_id}" and "Power" in e.name)
        assert vm_power.name == "PowerSpy Old Name Power"
        coordinator.label_cluster(cluster.cluster_id, "New Name", track_energy=True)
        assert vm_power.name == "PowerSpy New Name Power"

        # WS subscribe, pin_submeter_phase, and dismiss_sensor_model.
        conn = FakeConnection()
        await websocket_api.websocket_subscribe(hass, conn, {"id": 50})
        assert 50 in conn.subscriptions
        assert len(conn.messages) >= 1

        await websocket_api.websocket_pin_submeter_phase(
            hass, conn, {"id": 51, "entity_id": "sensor.rack_power", "phase": "c"}
        )
        assert conn.results[-1][1]["submeter"]["pinned_phase"] == "c"

        model = SensorPowerModel(
            entity_id="switch.bogus",
            domain="switch",
            sensor_kind="binary",
            phase="b",
            state_watts_map={"on": 500.0},
            state_samples={"on": [500.0, 500.0, 500.0]},
            sample_count=3,
            confidence=0.8,
            name="Bogus",
        )
        coordinator.engine.fusion.learner._models[model.entity_id] = model
        await websocket_api.websocket_dismiss_sensor_model(
            hass, conn, {"id": 52, "entity_id": "switch.bogus", "dismissed": True}
        )
        assert conn.results[-1][1]["model"]["dismissed"] is True

        # Clean up subscription and unload.
        conn.subscriptions[50]()
        await powerspy.async_unload_entry(hass, entry)

    asyncio.run(run())


def test_net_load_passes_current_and_voltage():
    states = [
        FakeState("sensor.grid_import", "1200", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.solar", "800", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.main_current", "10.0", {"unit_of_measurement": "A", "device_class": "current", "state_class": "measurement"}),
        FakeState("sensor.main_voltage", "230.0", {"unit_of_measurement": "V", "device_class": "voltage", "state_class": "measurement"}),
    ]
    entry = FakeEntry(
        entry_id="entry_net",
        data={
            const.CONF_TOPOLOGY: const.TOPOLOGY_NET_LOAD,
            const.CONF_GRID_IMPORT_ENTITY: "sensor.grid_import",
            const.CONF_SOLAR_ENTITY: "sensor.solar",
            const.CONF_TOTAL_CURRENT: "sensor.main_current",
            const.CONF_TOTAL_VOLTAGE: "sensor.main_voltage",
            const.CONF_AUTO_WATCH: [],
        },
    )
    hass = FakeHass(states=states)
    coord = PowerSpyCoordinator(hass, entry)
    asyncio.run(coord.async_start())
    reading = coord.engine._latest_readings.get("total")
    assert reading is not None
    assert reading.active_w == pytest.approx(2000.0)
    assert reading.current_a == pytest.approx(10.0)
    assert reading.voltage_v == pytest.approx(230.0)
    assert reading.power_factor == pytest.approx(2000.0 / 2300.0, rel=1e-3)
    assert reading.reactive_var is not None and reading.reactive_var > 0
    asyncio.run(coord.async_stop())


def test_hybrid_three_phase_inverter_derived_load_and_pf():
    states = [
        FakeState("sensor.load_power", "2100", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.meter_phase_a_active_power_2", "900", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.meter_phase_b_active_power_2", "100", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.meter_phase_c_active_power_2", "-100", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_a_power", "600", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_b_power", "300", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        FakeState("sensor.phase_c_power", "300", {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}),
        # On phase A: P_grid=900 W, Q_grid=300 var -> S_grid=948.68 VA -> I_grid=4.1247 A at 230 V.
        FakeState("sensor.meter_phase_a_current", "4.1247", {"unit_of_measurement": "A", "device_class": "current", "state_class": "measurement"}),
        FakeState("sensor.meter_phase_a_voltage", "230.0", {"unit_of_measurement": "V", "device_class": "voltage", "state_class": "measurement"}),
    ]
    hass = FakeHass(states=states)
    disc = discovery.discover_entities(hass)
    assert disc["topology"] == const.TOPOLOGY_3_PHASE
    assert disc["main"]["phase_a_entity"] == "sensor.meter_phase_a_active_power_2"
    assert disc["main"]["phase_a_inverter_entity"] == "sensor.phase_a_power"

    entry = FakeEntry(
        entry_id="entry_hybrid",
        data={
            const.CONF_TOPOLOGY: const.TOPOLOGY_3_PHASE,
            const.CONF_PHASE_A_ENTITY: "sensor.meter_phase_a_active_power_2",
            const.CONF_PHASE_B_ENTITY: "sensor.meter_phase_b_active_power_2",
            const.CONF_PHASE_C_ENTITY: "sensor.meter_phase_c_active_power_2",
            const.CONF_PHASE_A_INVERTER: "sensor.phase_a_power",
            const.CONF_PHASE_B_INVERTER: "sensor.phase_b_power",
            const.CONF_PHASE_C_INVERTER: "sensor.phase_c_power",
            const.CONF_PHASE_A_CURRENT: "sensor.meter_phase_a_current",
            const.CONF_PHASE_A_VOLTAGE: "sensor.meter_phase_a_voltage",
            const.CONF_AUTO_WATCH: [],
        },
    )
    coord = PowerSpyCoordinator(hass, entry)
    asyncio.run(coord.async_start())
    ra = coord.engine._latest_readings["a"]
    rb = coord.engine._latest_readings["b"]
    rc = coord.engine._latest_readings["c"]
    assert ra.active_w == pytest.approx(1500.0)
    assert rb.active_w == pytest.approx(400.0)
    assert rc.active_w == pytest.approx(200.0)
    # Q_grid (~300 var) preserved on P_load=1500 W -> PF ~ 1500 / hypot(1500, 300) = 0.9806.
    assert ra.reactive_var == pytest.approx(300.0, abs=5.0)
    assert ra.power_factor == pytest.approx(0.9806, rel=1e-2)
    asyncio.run(coord.async_stop())
