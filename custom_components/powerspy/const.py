"""Constants for the PowerSpy integration."""

from __future__ import annotations

DOMAIN = "powerspy"
NAME = "PowerSpy"
VERSION = "0.1.0"
PLATFORMS = ["sensor", "binary_sensor", "event"]

# Config / options keys
CONF_TOPOLOGY = "topology"
CONF_TOTAL_ENTITY = "total_entity"
CONF_PHASE_A_ENTITY = "phase_a_entity"
CONF_PHASE_B_ENTITY = "phase_b_entity"
CONF_PHASE_C_ENTITY = "phase_c_entity"
CONF_PHASE_A_INVERTER = "phase_a_inverter_entity"
CONF_PHASE_B_INVERTER = "phase_b_inverter_entity"
CONF_PHASE_C_INVERTER = "phase_c_inverter_entity"
CONF_TOTAL_CURRENT = "total_current"
CONF_TOTAL_VOLTAGE = "total_voltage"
CONF_PHASE_A_CURRENT = "phase_a_current"
CONF_PHASE_B_CURRENT = "phase_b_current"
CONF_PHASE_C_CURRENT = "phase_c_current"
CONF_PHASE_A_VOLTAGE = "phase_a_voltage"
CONF_PHASE_B_VOLTAGE = "phase_b_voltage"
CONF_PHASE_C_VOLTAGE = "phase_c_voltage"
CONF_GRID_IMPORT_ENTITY = "grid_import_entity"
CONF_GRID_EXPORT_ENTITY = "grid_export_entity"
CONF_SOLAR_ENTITY = "solar_entity"
CONF_BATTERY_CHARGE_ENTITY = "battery_charge_entity"
CONF_BATTERY_DISCHARGE_ENTITY = "battery_discharge_entity"
CONF_SUBMETERS = "submeters"
CONF_CONTEXTUAL_ENTITIES = "contextual_entities"
CONF_AUTO_WATCH = "auto_watch"
CONF_EXCLUDE_ENTITIES = "exclude_entities"
CONF_MIN_EDGE_W = "min_edge_w"
CONF_SENSITIVITY = "sensitivity"
CONF_RECONCILE_WINDOW_S = "reconcile_window_s"
CONF_SIDEBAR_PANEL = "sidebar_panel"
CONF_REGION = "region"
CONF_PINNED_PHASES = "pinned_phases"

REGION_EU_230V = "eu_230v"
REGION_NA_120V = "na_120v"
REGION_OPTIONS = [REGION_EU_230V, REGION_NA_120V]
DEFAULT_REGION = REGION_EU_230V

TOPOLOGY_3_PHASE = "3_phase"
TOPOLOGY_SINGLE_PHASE = "single_phase"
TOPOLOGY_NET_LOAD = "net_load"
TOPOLOGY_OPTIONS = [TOPOLOGY_3_PHASE, TOPOLOGY_SINGLE_PHASE, TOPOLOGY_NET_LOAD]

SENSITIVITY_BALANCED = "balanced"
SENSITIVITY_HIGH = "high"
SENSITIVITY_LOW = "low"
SENSITIVITY_OPTIONS = [
    SENSITIVITY_BALANCED,
    SENSITIVITY_HIGH,
    SENSITIVITY_LOW,
]

DEFAULT_MIN_EDGE_W = 25.0
DEFAULT_SETTLING_WINDOW_S = 18.0
DEFAULT_RECONCILE_WINDOW_S = 25.0
DEFAULT_RECONCILE_BEFORE_S = 15.0
DEFAULT_MAX_CLUSTERS = 100
DEFAULT_RESIDUAL_HOLD_S = 25.0
DEFAULT_SENSITIVITY = SENSITIVITY_BALANCED

CONTEXT_CATEGORIES = [
    "hvac",
    "lights",
    "media",
    "water",
    "humidity_temp",
    "air_quality",
    "occupancy",
    "vibration_contact",
    "network",
    "other",
]

# Storage / signals
STORAGE_VERSION = 1
STORAGE_KEY = f"{DOMAIN}.engine"

SIGNAL_VIRTUAL_METERS_UPDATED = f"{DOMAIN}_virtual_meters_updated"
SIGNAL_SENSOR_MODELS_UPDATED = f"{DOMAIN}_sensor_models_updated"
SIGNAL_STATE_UPDATED = f"{DOMAIN}_state_updated"

# Frontend
URL_BASE = f"/{DOMAIN}_frontend"
PANEL_URL_PATH = DOMAIN
PANEL_TITLE = NAME
PANEL_ICON = "mdi:flash"

# Events / services
EVENT_LOAD_ON = "load_on"
EVENT_LOAD_OFF = "load_off"
EVENT_LOAD_DISCOVERED = "load_discovered"
EVENT_TYPES = [EVENT_LOAD_ON, EVENT_LOAD_OFF, EVENT_LOAD_DISCOVERED]

SERVICE_LABEL_LOAD = "label_load"
SERVICE_MERGE_LOADS = "merge_loads"
SERVICE_DISMISS_LOAD = "dismiss_load"
SERVICE_CONFIRM_EVENT = "confirm_event"
SERVICE_PROMOTE_SENSOR_LINK = "promote_sensor_link"

SERVICE_NAMES = [
    SERVICE_LABEL_LOAD,
    SERVICE_MERGE_LOADS,
    SERVICE_DISMISS_LOAD,
    SERVICE_CONFIRM_EVENT,
    SERVICE_PROMOTE_SENSOR_LINK,
]

# Entity names / IDs
CORE_SENSORS = {
    "total_load": ("PowerSpy Total Load", "W"),
    "submetered_power": ("PowerSpy Submetered Power", "W"),
    "inferred_power": ("PowerSpy Inferred Power", "W"),
    "unexplained_power": ("PowerSpy Unexplained Power", "W"),
    "active_guesses": ("PowerSpy Active Guesses", None),
    "last_event": ("PowerSpy Last Event", None),
}
