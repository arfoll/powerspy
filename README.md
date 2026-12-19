# PowerSpy

PowerSpy is a HACS-compatible Home Assistant custom integration for whole-home power disaggregation, sub-meter reconciliation and multi-sensor fusion. It runs a pure-Python inference engine with **zero native or ML dependencies** so it works on HAOS (ARM/Alpine), HA Container and any Python 3.12+ environment.

## Features

- **Electrical fingerprinting (NILM)** — adaptive step detection with noise-floor estimation (including cross-edge sigma EMA), settling-plateau merging, inrush ratio, rise time, per-phase reactive power / power factor, and automatic cross-phase grouping for balanced 2- and 3-phase appliances (e.g. 11 kW EV chargers, 3-phase heat pumps).
- **Meter topologies & regions** — 3-phase, single-phase aggregate, and derived solar/battery net load (`grid_import - grid_export + solar + battery_discharge - battery_charge`, with optional V·I power factor), plus `eu_230v` and `na_120v` appliance catalog profiles.
- **Sub-meter reconciliation** — auto-discovers each sub-meter's electrical phase through cross-correlation (with optional manual phase pinning for always-on loads) and performs phase-locked, jitter-tolerant edge-aligned subtraction including ramp coalescing, subset-sum joint matching, and retroactive re-attribution.
- **Multi-sensor fusion** — learns the wattage footprint, phase, and modulation slope of load-bearing non-power entities (switches, dimmable lights, multi-action climate entities, modulating numeric thermal/compressor sensors) with hit-rate false-positive filtering, and resolves Home Assistant Areas to turn water flow, humidity, air quality, temperature, vibration, contact, acoustic, network and occupancy signals into contextual Bayesian evidence.
- **Unsupervised discovery & labeling** — pairs ON/OFF edges into cycles, clusters recurring loads using online empirical log-space variance, detects periodic appliances (fridge, oven, thermostatic heating), ranks top appliance guesses with explanations, and closes the human-feedback loop via confirm/rename/ignore/merge/dismiss/promote workflows.
- **Virtual Energy Meters** — opt-in promoted loads expose native `binary_sensor`, power (`W`) and energy (`kWh`, `total_increasing`) entities usable directly in HA's Energy Dashboard (restart-safe with downtime gap protection and no auto-clutter).
- **Built-in frontend** — zero-build sidebar panel and auto-registered `custom:powerspy-card` Lovelace card with WebSocket push updates and inline editing/merging.
- **Offline replay & benchmarking** — replay real exported HA history through the production engine with an HTML timeline report and leave-one-out sub-meter ground-truth benchmarking (`--benchmark-submeters` / `--holdout`).

## Installation

### HACS (custom repository)

1. Add `https://github.com/<your-user>/powerspy` as a custom repository (type: Integration) in HACS.
2. Install **PowerSpy** and restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → PowerSpy** and walk through the config flow.

### Manual

Copy `custom_components/powerspy` into your Home Assistant `config/custom_components/` directory, restart, and add the integration from the UI.

## Configuration

The config flow has four steps:

1. **Main meters** — pick a topology and auto-discovered aggregate / per-phase power (plus optional current, voltage, solar, export and battery entities).
2. **Sub-meters** — multi-select existing power sub-meters to subtract. Auto-discovery filters out unavailable entities, non-measurement sensors (ratings, limits, forecasts) and flags implausibly large thermal/contextual sensors as context instead of subtractive sub-meters.
3. **Contextual & specialized sensors** — toggle auto-watch categories (occupancy, climate/HVAC, lights, media, water, humidity/temperature, air quality, vibration/contact) and adjust explicit includes/excludes.
4. **Tuning** — minimum edge watts, sensitivity preset, reconciliation window, regional catalog profile (`eu_230v` / `na_120v`), and sidebar panel toggle.

## How inference works

1. **Normalize** electrical readings into active power `P`, apparent power `S = V·I`, reactive power `Q = sqrt(max(0, S² - P²))` and `PF = clamp(|P|/S, 0, 1)`.
2. **Detect edges** with an adaptive MAD noise floor and a settling plateau window so inrush spikes and slow ramps become one clean edge.
3. **Reconcile sub-meters** by matching their changes against phase deltas within a jitter window and learning their phases online.
4. **Fuse sensors** by correlating state transitions with contemporaneous unexplained edges, and by emitting time-limited contextual cues.
5. **Pair and cluster** ON/OFF edges into cycles and cluster them on `(phase, log watts, PF, log duration)` while tracking periodicity.
6. **Classify** with a Bayesian evidence model over confirmed clusters, sensor models, unconfirmed clusters and an ~25-appliance catalog, returning top guesses, calibrated confidence and human-readable reasons.

## Energy Dashboard virtual meters

Unknown clusters stay internal until you label & promote them (or toggle **Track as Virtual Meter** on a confident sensor-inferred load like a heat pump compressor). Promoting dynamically creates:

- `binary_sensor.powerspy_<slug>_active`
- `sensor.powerspy_<slug>_power` (W)
- `sensor.powerspy_<slug>_energy` (kWh, `total_increasing`)

The energy sensor can be selected directly under **Settings → Energy → Individual devices**. Integrator `total_increasing` resets are monotonic (restart-safe via persisted storage + `RestoreEntity`).

## Services

- `powerspy.label_load` — name/categorize a cluster and optionally promote it to a virtual meter.
- `powerspy.merge_loads` — merge duplicate clusters.
- `powerspy.dismiss_load` — ignore a noisy/false cluster.
- `powerspy.confirm_event` — ground-truth feedback on a recent detection event.
- `powerspy.promote_sensor_link` — promote or unlink an auto-learned sensor power model.

## Development & tests

```bash
# run the pure-Python unit/integration suite (no Home Assistant install required)
pytest -v

# syntax-check the no-build frontend modules
node --check custom_components/powerspy/frontend/powerspy-panel.js
node --check custom_components/powerspy/frontend/powerspy-card.js
```

## Offline replay against real Home Assistant history

The engine is completely independent of Home Assistant. You can export read-only history into gitignored `data/` and benchmark before touching live HA:

```bash
# optional helper: pulls REST history using HA_URL and HA_TOKEN (read-only GETs)
python3 tools/fetch_sample_history.py --hours 48 --output data/ha_history.json

# replay through the exact production engine and produce summary + HTML report
python3 tools/replay.py data/ha_history.json --html data/replay_report.html

# leave-one-out benchmark: hold out real sub-meter(s) as ground truth to score accuracy
python3 tools/replay.py data/ha_history.json --benchmark-submeters --html data/replay_report.html
python3 tools/replay.py data/ha_history.json --holdout sensor.dishwasher_power --region eu_230v --tz Europe/Berlin
```

For architecture details, internal invariants, and a symptom-based troubleshooting guide, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

`tools/replay.py` accepts HA REST `/api/history/period` output (list of entity state lists, a flat state list, or an entity→states mapping) plus an optional JSON config that maps entities explicitly:

```json
{
  "topology": "3_phase",
  "main": {"a": "sensor.phase_a_power", "b": "sensor.phase_b_power", "c": "sensor.phase_c_power"},
  "submeters": ["sensor.dishwasher_power", "sensor.network_rack_power"],
  "context": ["light.kitchen", "binary_sensor.heat_pump_compressor"]
}
```

Without a config, replay heuristically discovers the aggregate meter, phase sensors and candidate sub-meters from power/current/voltage entities.

## Safety

PowerSpy is local-push and read-only with respect to your existing entities. It never modifies live Home Assistant configuration during development; only explicit read-only GETs are used by the optional history fetch helper.
