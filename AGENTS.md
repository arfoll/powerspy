# AGENTS.md — PowerSpy

Guidance for coding agents working in this repository.

## Project summary

PowerSpy is a HACS-compatible Home Assistant custom integration for whole-home power disaggregation, sub-meter reconciliation and multi-sensor fusion. The core inference engine is pure Python 3.12+ with **no third-party dependencies and no numpy/scipy/scikit-learn**. Home Assistant integration code wraps the engine, exposes entities/services/WebSocket APIs, and serves a zero-build frontend panel/card.

Repository root: `/home/brendan/git/powerspy`

See also [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full dataflow diagram, system invariants, and a **Symptom → Where to Look** troubleshooting guide.

## Key layout

```text
custom_components/powerspy/
  __init__.py            HA setup/unload, platforms, frontend panel + card JS, services
  config_flow.py         Multi-step config + options flow (incl. regional catalog profile)
  discovery.py           Smart entity auto-discovery + sanity filters
  coordinator.py         State subscriptions, HA area resolution, snapshot cache, timer ticks, persistence, mutations
  sensor.py              Core sensors + dynamic virtual power/energy sensors (with device_info)
  binary_sensor.py       Dynamic virtual active binary sensors
  event.py               Native load event entity
  websocket_api.py       Panel/card WebSocket query, mutation & push-subscribe commands
  const.py               Shared constants/config keys/signals/services/regions
  manifest.json / strings.json / translations/en.json / services.yaml
  frontend/
    powerspy-panel.js    Sidebar panel web component (plain ES module, WS push + inline forms)
    powerspy-card.js     Lovelace card web component (plain ES module, auto-registered via add_extra_js_url)
  engine/                HA-independent pure-Python inference engine
    models.py            Dataclasses + serialization
    electrical.py        Units, topologies, canonical multi-phase keys, AC/V·I/Q/PF math
    edge_detector.py     Adaptive MAD step detector + sigma EMA + time-bounded baseline + settling plateau
    submeter_reconciler.py  Phase discovery, phase pinning, phase-locked attribution, ramp coalescing, subset-sum, residual damping
    sensor_fusion.py     State/dimmer/numeric-slope learner (non-load binary exclusion + hit-rate) + timezone-aware cue bus
    catalog.py           Built-in appliance signature catalog (eu_230v & na_120v profiles, slow_ramp hints)
    clustering.py        Edge pairing, online Welford clustering (empirical log variance), periodicity
    classifier.py        Bayesian evidence fusion classifier (rise_time_s, feedback adjustments, tz-aware)
    pipeline.py          PowerSpyEngine facade, cross-phase 2/3-phase grouping, conservation expiry, virtual kWh integration
docs/
  ARCHITECTURE.md        Dataflow, invariants, and Symptom → Where to Look debugging guide
tools/
  replay.py              Offline HA history replay, HTML report & leave-one-out sub-meter benchmark
  fetch_sample_history.py  Read-only REST history fetcher
tests/                   Pytest unit/integration/E2E suite (incl. test_improvements.py)
data/                    Gitignored personal history exports/replay artifacts
```

## Important design rules

1. **Engine independence**: `engine/` must never import Home Assistant modules or third-party packages. It must remain importable offline without Home Assistant installed. The top-level `custom_components/powerspy/__init__.py` guards its HA imports so importing `custom_components.powerspy.engine` works in plain Python.
2. **Pure Python stdlib only** in the engine and tools (e.g., `zoneinfo`, `itertools`, `statistics`, `math`). Avoid adding runtime dependencies to `manifest.json` or `pyproject.toml`.
3. **Persistence compatibility**: Engine state is persisted via entry-scoped `Store` (`powerspy.engine.<entry_id>`, with legacy fallback to `powerspy.engine`) using `PowerSpyEngine.to_dict()` / `from_dict()`. Maintain JSON-serializable dataclasses and include new fields with safe defaults; old stored data must still load. Mutable defaults must use `field(default_factory=...)`.
4. **Virtual meters are opt-in**: Do not auto-create energy entities for every unknown cluster. Virtual power (`W`), energy (`kWh`, `total_increasing`), and active binary entities are created only for promoted clusters/sensor models. Energy values must stay monotonic/non-negative, and `_integrate_to()` must cap downtime gaps (`max_integrate_dt_s`).
5. **Unknown clusters stay internal** until labeled/promoted. Sub-metered edges are subtracted and not treated as unknown appliance guessing; sensor-model claims take precedence where learned.
6. **3-phase `total` exclusion**: When `topology == "3_phase"` and individual phase meters (`a`/`b`/`c`) are present, never run `EdgeDetector` on `total`—it causes double edges, duplicate active loads, and broken attribution. This is enforced in `coordinator.py`, `tools/replay.py`, and `pipeline.py`.
7. **HA config keys** live in `const.py` and are shared by `config_flow.py`, `coordinator.py`, `discovery.py`, and `tools/replay.py`. Keep config-flow keys, `strings.json`, and `translations/en.json` in sync.
8. **Entity naming & device grouping**: core entities are `sensor.powerspy_<name>` (`total_load`, `submetered_power`, `inferred_power`, `unexplained_power`, `active_guesses`, `last_event`). Promoted virtual meters expose dynamic names `PowerSpy <Name> Power/Energy/Active`, yielding `sensor.powerspy_<slug>_power`, `sensor.powerspy_<slug>_energy`, and `binary_sensor.powerspy_<slug>_active`. All entities share `coordinator.device_info()`.
9. **Frontend is no-build**: plain ES modules using Shadow DOM and HA CSS variables. Do not introduce npm/bundler requirements, and avoid blocking browser dialogs (`window.prompt`/`window.alert`). `node --check` must pass on both JS files. The panel defines both `<powerspy-panel>` and `<powerspy>` (domain alias) custom elements; the card is auto-registered via `frontend.add_extra_js_url`.
10. **Privacy/safety**: Never commit or modify personal exports under `data/` (gitignored). Tooling uses read-only HA REST GETs only. Do not modify a live Home Assistant instance during development unless explicitly requested.

## Commands

```bash
# Full test suite (works without Home Assistant installed)
pytest -q
pytest -v

# Syntax / compile checks
python3 -m compileall -q custom_components tools tests
node --check custom_components/powerspy/frontend/powerspy-panel.js
node --check custom_components/powerspy/frontend/powerspy-card.js

# Validate JSON files & translation parity
python3 -c 'import json, pathlib; [json.loads(pathlib.Path(p).read_text()) for p in ["hacs.json","custom_components/powerspy/manifest.json","custom_components/powerspy/strings.json","custom_components/powerspy/translations/en.json"]]'
diff -u custom_components/powerspy/strings.json custom_components/powerspy/translations/en.json

# Offline replay & leave-one-out sub-meter benchmark against exported history
python3 tools/fetch_sample_history.py --hours 48 --output data/ha_history.json
python3 tools/replay.py data/ha_history.json --benchmark-submeters --html data/report.html
```

Optional dev tools declared in `pyproject.toml`: `pytest`, `pytest-asyncio`, `ruff`. Ruff is not required for tests. `ruff` config targets Python 3.12, line length 100, and ignores frontend.

## Testing notes

- Tests import `custom_components.powerspy.engine` directly using the repo root on `sys.path` (configured via `pythonpath = ["."]` in `pyproject.toml`).
- `tests/test_ha_integration.py` stubs the small Home Assistant API surface in `sys.modules` so tests run without HA installed. It uses sync `asyncio.run(...)` wrappers rather than requiring `pytest-asyncio`. The module restores/removes its fake HA modules after the module via fixture; keep new HA integration tests isolated similarly.
- `tests/test_improvements.py` covers: 3-phase duplicate `total` guard, non-load binary sensor exclusion & hit-rate negative evidence, modulating numeric OLS slope & climate/dimmer transitions, phase-locked/pinned/ramping/subset-sum sub-meter reconciliation, edge detector `sigma_ema`, cross-phase 3-phase EV charger grouping, restart clock-gap cap, conservation expiry, classifier `rise_time_s` & feedback loop, and `tools/replay.py` leave-one-out sub-meter benchmarking.
- `tests/test_ha_integration.py` verifies discovery filters, config flow, dynamic virtual meters & live renames, `device_info`, snapshot caching, HA area resolution (`entity_registry -> device_registry -> area_registry`), net-load V·I pass-through, card JS registration, services, and WebSocket commands including `powerspy/subscribe`, `powerspy/dismiss_sensor_model`, and `powerspy/pin_submeter_phase`.

## Common implementation pitfalls

- **Sub-meter lag, phase locking & ramps**: `PowerEdge.ts` is the actual transition start timestamp; edge emission occurs after the settling window. Reconciliation accepts sub-meter changes in `[-reconcile_before_s, +reconcile_after_s]`, filters out conflicting phases once `phase_confidence >= 0.65` (or pinned), coalesces multi-step ramps from the same sub-meter, and runs subset-sum matching up to 3 sub-meters.
- **Residual damping**: `SubmeterReconciler.residual_power()` temporarily holds stable residual during staggered polling spikes. When a real unexplained/sensor edge is confirmed, pipeline calls `accept_residual_change()` to release the hold. Don't remove damping without rechecking the jitter test.
- **Virtual energy settle-delay & downtime gap protection**: Promoted cluster virtual meters get backfilled on ON edges and overcount-subtracted on OFF edges using `now_ts - edge.ts`, then integrate in `_integrate_to()`. Gaps exceeding `max_integrate_dt_s` (300 s) advance the clock without integrating phantom energy.
- **Active load cleanup**: Always remove `edge:{id}` from `_active_loads` when `pairer.prune()` drops an expired edge or when `_reconcile_active_loads_with_residual()` detects that phase residual power has stayed below active edge-based loads.
- **Sensor model false-positive prevention & modulation**: Keep `NON_LOAD_BINARY_CLASSES` / `NON_LOAD_BINARY_HINTS` out of `StatePowerLearner`, preserve `total_transitions`/`matched_transitions` hit-rate tracking, and evaluate numeric model consistency against the fitted linear slope so modulating heat pumps aren't penalized for varying output.
- **Light dimming**: Light ON/OFF samples are stored as full-brightness-equivalent watts for consistency/confidence, while `brightness_slope_w` handles actual dimmed estimates (and learns from mid-run brightness deltas too).
- **Occupancy & timezones**: Occupancy mode is `"home"`, `"night"`, `"guest"`, `"away"`, or `"unknown"`; `night` and `guest` (inferred from indoor light/media/water activity when all tracked persons are away) are treated as occupied. Always route wall-clock hour lookups through `_local_hour(ts, tz_name)` (using HA's `hass.config.time_zone`) rather than raw `datetime.fromtimestamp`.
- **Snapshot caching**: HA sensor entities should call `coordinator.latest_snapshot()` rather than `engine.get_snapshot()` directly; remember to call `coordinator._invalidate_snapshot()` whenever engine state mutates.
- **Frontend property setters**: Avoid self-assigning getters/setters (e.g. `set panel(v) { this.panel = v; }` recurses). Use backing fields `_panel`, `_hass`, etc.
- **HA optional imports**: If adding HA-importing modules, remember the top-level package is imported by offline engine tests/tools; either lazy-import HA inside functions or keep the guarded try/except pattern in `custom_components/powerspy/__init__.py`.

## Feature workflow references

- Add a new catalog appliance: append an `AppliancePrior` via `_p(...)` in `engine/catalog.py` (with `slow_ramp=True` if inverter/VFD, and an entry in `_NA_POWER_OVERRIDES` if 120V/240V NA power differs significantly).
- Add a new contextual cue type: emit `ContextCue` from `ContextCueBus` in `engine/sensor_fusion.py`, then include matching cue tokens/categories in `AppliancePrior.cues` and classifier cue matching; persist bus state safely.
- Add a new topology/meter source: extend `const.CONF_*` + discovery main dict + config flow fields + `strings.json`/`translations/en.json` + coordinator/replay role mapping + engine normalizer/ingestion.
- Add a new WebSocket/service action: update coordinator mutation method, `websocket_api.py` command list, and `__init__.py` service registration/schema; update `services.yaml`, frontend actions, and tests.
- Schema/storage changes: bump `STORAGE_VERSION` / add migration in `PowerSpyEngine.from_dict()` if incompatible, and add a round-trip test.

## Status / known boundaries

- Live Home Assistant deployment is intentionally not performed automatically during development. The integration is validated against mocked HA APIs and the offline engine/replay/benchmark suite.
- Real-house replay validation requires a local read-only export at `data/ha_history.json` (not present in the repo). Use `tools/fetch_sample_history.py` and run `tools/replay.py --benchmark-submeters`.
