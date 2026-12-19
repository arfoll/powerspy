"""Config flow and options flow for PowerSpy."""

from __future__ import annotations

from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)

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
    DEFAULT_RECONCILE_WINDOW_S,
    DEFAULT_REGION,
    DEFAULT_SENSITIVITY,
    DOMAIN,
    NAME,
    REGION_OPTIONS,
    SENSITIVITY_OPTIONS,
    TOPOLOGY_OPTIONS,
)
from .discovery import discover_entities


def _optional_entity_field(
    key: str, suggested: str | None, *, multiple: bool = False
) -> tuple[Any, Any]:
    selector = EntitySelector(
        EntitySelectorConfig(domain="sensor", multiple=multiple)
        if not multiple
        else EntitySelectorConfig(multiple=True)
    )
    if suggested:
        return (
            vol.Optional(key, description={"suggested_value": suggested}),
            selector,
        )
    return (vol.Optional(key), selector)


class PowerSpyConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Multi-step UI config flow for PowerSpy."""

    VERSION = 1

    def __init__(self) -> None:
        self._discovery: dict[str, Any] | None = None
        self._data: dict[str, Any] = {}

    async def _get_discovery(self) -> dict[str, Any]:
        if self._discovery is None:
            try:
                self._discovery = discover_entities(self.hass)
            except Exception:
                self._discovery = {
                    "topology": "single_phase",
                    "main": {},
                    "submeters": [],
                    "contextual": {cat: [] for cat in CONTEXT_CATEGORIES},
                    "contextual_entities": [],
                    "flagged_contextual_power": [],
                }
        return self._discovery

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        if user_input is not None:
            self._data = dict(user_input)
            return await self.async_step_submeters()

        discovery = await self._get_discovery()
        main = discovery.get("main") or {}
        schema_dict: dict[Any, Any] = {
            vol.Required(
                CONF_TOPOLOGY, default=discovery.get("topology", "single_phase")
            ): SelectSelector(
                SelectSelectorConfig(
                    options=TOPOLOGY_OPTIONS, mode=SelectSelectorMode.LIST
                )
            ),
        }
        entity_fields = [
            (CONF_TOTAL_ENTITY, "total_entity"),
            (CONF_PHASE_A_ENTITY, "phase_a_entity"),
            (CONF_PHASE_B_ENTITY, "phase_b_entity"),
            (CONF_PHASE_C_ENTITY, "phase_c_entity"),
            (CONF_PHASE_A_INVERTER, "phase_a_inverter_entity"),
            (CONF_PHASE_B_INVERTER, "phase_b_inverter_entity"),
            (CONF_PHASE_C_INVERTER, "phase_c_inverter_entity"),
            (CONF_TOTAL_CURRENT, "total_current"),
            (CONF_PHASE_A_CURRENT, "phase_a_current"),
            (CONF_PHASE_B_CURRENT, "phase_b_current"),
            (CONF_PHASE_C_CURRENT, "phase_c_current"),
            (CONF_TOTAL_VOLTAGE, "total_voltage"),
            (CONF_PHASE_A_VOLTAGE, "phase_a_voltage"),
            (CONF_PHASE_B_VOLTAGE, "phase_b_voltage"),
            (CONF_PHASE_C_VOLTAGE, "phase_c_voltage"),
            (CONF_GRID_IMPORT_ENTITY, "grid_import_entity"),
            (CONF_GRID_EXPORT_ENTITY, "grid_export_entity"),
            (CONF_SOLAR_ENTITY, "solar_entity"),
            (CONF_BATTERY_CHARGE_ENTITY, "battery_charge_entity"),
            (CONF_BATTERY_DISCHARGE_ENTITY, "battery_discharge_entity"),
        ]
        for key, main_key in entity_fields:
            field, selector = _optional_entity_field(key, main.get(main_key))
            schema_dict[field] = selector

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(schema_dict),
            description_placeholders={
                "topology": str(discovery.get("topology", "single_phase"))
            },
            errors={},
        )

    async def async_step_submeters(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        discovery = await self._get_discovery()
        if user_input is not None:
            self._data[CONF_SUBMETERS] = list(user_input.get(CONF_SUBMETERS) or [])
            return await self.async_step_context()

        suggested = discovery.get("submeters") or []
        flagged = discovery.get("flagged_contextual_power") or []
        description_placeholders = {
            "filtered_count": str(len(flagged)),
            "discovered_count": str(len(suggested)),
        }
        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_SUBMETERS, default=suggested
                ): EntitySelector(
                    EntitySelectorConfig(domain="sensor", multiple=True)
                )
            }
        )
        return self.async_show_form(
            step_id="submeters",
            data_schema=schema,
            description_placeholders=description_placeholders,
            errors={},
        )

    async def async_step_context(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        discovery = await self._get_discovery()
        if user_input is not None:
            self._data[CONF_AUTO_WATCH] = list(
                user_input.get(CONF_AUTO_WATCH) or []
            )
            self._data[CONF_CONTEXTUAL_ENTITIES] = list(
                user_input.get(CONF_CONTEXTUAL_ENTITIES) or []
            )
            self._data[CONF_EXCLUDE_ENTITIES] = list(
                user_input.get(CONF_EXCLUDE_ENTITIES) or []
            )
            return await self.async_step_tuning()

        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_AUTO_WATCH, default=list(CONTEXT_CATEGORIES)
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=list(CONTEXT_CATEGORIES),
                        multiple=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(CONF_CONTEXTUAL_ENTITIES, default=[]): EntitySelector(
                    EntitySelectorConfig(multiple=True)
                ),
                vol.Optional(CONF_EXCLUDE_ENTITIES, default=[]): EntitySelector(
                    EntitySelectorConfig(multiple=True)
                ),
            }
        )
        return self.async_show_form(
            step_id="context",
            data_schema=schema,
            description_placeholders={
                "contextual_count": str(
                    len(discovery.get("contextual_entities") or [])
                )
            },
            errors={},
        )

    async def async_step_tuning(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        if user_input is not None:
            min_edge = user_input.get(CONF_MIN_EDGE_W, DEFAULT_MIN_EDGE_W)
            try:
                min_edge = float(min_edge)
            except (TypeError, ValueError):
                min_edge = -1.0
            if not 1.0 <= min_edge <= 5000.0:
                return self.async_show_form(
                    step_id="tuning",
                    data_schema=self._tuning_schema(),
                    errors={CONF_MIN_EDGE_W: "invalid_min_edge"},
                )
            data = {
                **self._data,
                CONF_MIN_EDGE_W: min_edge,
                CONF_SENSITIVITY: user_input.get(
                    CONF_SENSITIVITY, DEFAULT_SENSITIVITY
                ),
                CONF_RECONCILE_WINDOW_S: float(
                    user_input.get(
                        CONF_RECONCILE_WINDOW_S, DEFAULT_RECONCILE_WINDOW_S
                    )
                ),
                CONF_REGION: str(user_input.get(CONF_REGION, DEFAULT_REGION)),
                CONF_SIDEBAR_PANEL: bool(user_input.get(CONF_SIDEBAR_PANEL, True)),
            }
            return self.async_create_entry(title=NAME, data=data)

        return self.async_show_form(
            step_id="tuning", data_schema=self._tuning_schema(), errors={}
        )

    @staticmethod
    def _tuning_schema() -> Any:
        return vol.Schema(
            {
                vol.Optional(
                    CONF_MIN_EDGE_W, default=DEFAULT_MIN_EDGE_W
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=1, max=5000, step=1, unit_of_measurement="W", mode="box"
                    )
                ),
                vol.Optional(
                    CONF_SENSITIVITY, default=DEFAULT_SENSITIVITY
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=SENSITIVITY_OPTIONS, mode=SelectSelectorMode.LIST
                    )
                ),
                vol.Optional(
                    CONF_RECONCILE_WINDOW_S, default=DEFAULT_RECONCILE_WINDOW_S
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0,
                        max=120,
                        step=1,
                        unit_of_measurement="s",
                        mode="box",
                    )
                ),
                vol.Optional(
                    CONF_REGION, default=DEFAULT_REGION
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=REGION_OPTIONS, mode=SelectSelectorMode.DROPDOWN
                    )
                ),
                vol.Optional(CONF_SIDEBAR_PANEL, default=True): BooleanSelector(),
            }
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> PowerSpyOptionsFlow:
        return PowerSpyOptionsFlow(config_entry)


class PowerSpyOptionsFlow(config_entries.OptionsFlow):
    """Options flow for sub-meters, context and tuning."""

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        self.entry = config_entry

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        merged: dict[str, Any] = {
            **(self.entry.data or {}),
            **(self.entry.options or {}),
        }
        if user_input is not None:
            options = {
                CONF_SUBMETERS: list(user_input.get(CONF_SUBMETERS) or []),
                CONF_CONTEXTUAL_ENTITIES: list(
                    user_input.get(CONF_CONTEXTUAL_ENTITIES) or []
                ),
                CONF_EXCLUDE_ENTITIES: list(
                    user_input.get(CONF_EXCLUDE_ENTITIES) or []
                ),
                CONF_AUTO_WATCH: list(
                    user_input.get(CONF_AUTO_WATCH)
                    if user_input.get(CONF_AUTO_WATCH) is not None
                    else merged.get(CONF_AUTO_WATCH, list(CONTEXT_CATEGORIES))
                ),
                CONF_MIN_EDGE_W: float(
                    user_input.get(
                        CONF_MIN_EDGE_W,
                        merged.get(CONF_MIN_EDGE_W, DEFAULT_MIN_EDGE_W),
                    )
                ),
                CONF_SENSITIVITY: user_input.get(
                    CONF_SENSITIVITY,
                    merged.get(CONF_SENSITIVITY, DEFAULT_SENSITIVITY),
                ),
                CONF_RECONCILE_WINDOW_S: float(
                    user_input.get(
                        CONF_RECONCILE_WINDOW_S,
                        merged.get(
                            CONF_RECONCILE_WINDOW_S, DEFAULT_RECONCILE_WINDOW_S
                        ),
                    )
                ),
                CONF_REGION: str(
                    user_input.get(
                        CONF_REGION, merged.get(CONF_REGION, DEFAULT_REGION)
                    )
                ),
                CONF_SIDEBAR_PANEL: bool(
                    user_input.get(
                        CONF_SIDEBAR_PANEL,
                        merged.get(CONF_SIDEBAR_PANEL, True),
                    )
                ),
            }
            return self.async_create_entry(title="", data=options)

        schema = vol.Schema(
            {
                vol.Optional(
                    CONF_SUBMETERS, default=list(merged.get(CONF_SUBMETERS) or [])
                ): EntitySelector(
                    EntitySelectorConfig(domain="sensor", multiple=True)
                ),
                vol.Optional(
                    CONF_CONTEXTUAL_ENTITIES,
                    default=list(merged.get(CONF_CONTEXTUAL_ENTITIES) or []),
                ): EntitySelector(EntitySelectorConfig(multiple=True)),
                vol.Optional(
                    CONF_EXCLUDE_ENTITIES,
                    default=list(merged.get(CONF_EXCLUDE_ENTITIES) or []),
                ): EntitySelector(EntitySelectorConfig(multiple=True)),
                vol.Optional(
                    CONF_AUTO_WATCH,
                    default=list(
                        merged.get(CONF_AUTO_WATCH) or CONTEXT_CATEGORIES
                    ),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=list(CONTEXT_CATEGORIES),
                        multiple=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Optional(
                    CONF_MIN_EDGE_W,
                    default=float(
                        merged.get(CONF_MIN_EDGE_W, DEFAULT_MIN_EDGE_W)
                    ),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=1, max=5000, step=1, unit_of_measurement="W", mode="box"
                    )
                ),
                vol.Optional(
                    CONF_SENSITIVITY,
                    default=merged.get(CONF_SENSITIVITY, DEFAULT_SENSITIVITY),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=SENSITIVITY_OPTIONS, mode=SelectSelectorMode.LIST
                    )
                ),
                vol.Optional(
                    CONF_RECONCILE_WINDOW_S,
                    default=float(
                        merged.get(
                            CONF_RECONCILE_WINDOW_S, DEFAULT_RECONCILE_WINDOW_S
                        )
                    ),
                ): NumberSelector(
                    NumberSelectorConfig(
                        min=0,
                        max=120,
                        step=1,
                        unit_of_measurement="s",
                        mode="box",
                    )
                ),
                vol.Optional(
                    CONF_REGION,
                    default=str(merged.get(CONF_REGION, DEFAULT_REGION)),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=REGION_OPTIONS, mode=SelectSelectorMode.DROPDOWN
                    )
                ),
                vol.Optional(
                    CONF_SIDEBAR_PANEL,
                    default=bool(merged.get(CONF_SIDEBAR_PANEL, True)),
                ): BooleanSelector(),
            }
        )
        return self.async_show_form(step_id="init", data_schema=schema, errors={})


__all__ = ["PowerSpyConfigFlow", "PowerSpyOptionsFlow"]
