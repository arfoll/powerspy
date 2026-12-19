# PowerSpy Architecture & Troubleshooting Guide

This document explains how data flows through PowerSpy, the invariants every module relies on, and where to look first when diagnosing disaggregation or Home Assistant integration issues.

## 1. End-to-End Dataflow

```text
Home Assistant State Events + 5 s Timer
        │
        ▼
PowerSpyCoordinator (coordinator.py)
  ├─ Resolves roles (3-phase meters / single-phase / net-load flows / submeters / contextual)
  ├─ Skips total_entity when 3-phase a/b/c meters exist (prevents double-counting)
  ├─ Resolves HA entity -> device -> area names for contextual cues
  ├─ Caches one DisaggregationSnapshot per update cycle (latest_snapshot)
  └─ Pushes throttled snapshots to WebSocket subscribers (powerspy/subscribe)
        │
        ▼
PowerSpyEngine (engine/pipeline.py)
  1. ElectricalNormalizer (engine/electrical.py)
     └─ Unit conversion, V·I -> S/Q/PF math, net-load derivation, canonical phases
  2. EdgeDetector (engine/edge_detector.py)
     └─ Rolling median + MAD noise floor (with cross-edge sigma EMA), settling plateau,
        inrush ratio, rise_time_s
  3. SubmeterReconciler (engine/submeter_reconciler.py)
     └─ Online phase discovery + optional pinned phase, phase-locked attribution,
        ramp coalescing, subset-sum joint matching, staggered-polling residual damping
  4. SensorFusion (engine/sensor_fusion.py)
     ├─ StatePowerLearner: direct load-bearing entities only (binary/switch/light/climate/
     │  modulating numeric), hit-rate negative evidence, brightness & numeric OLS slopes
     └─ ContextCueBus: time-limited room/side-channel cues + timezone-aware occupancy
  5. Cross-Phase Grouper & EdgePairer & LoadClusterer (pipeline.py, engine/clustering.py)
     ├─ Merges simultaneous balanced 2/3-phase edges into ab/ac/bc/abc loads
     ├─ Pairs ON/OFF edges into LoadCycles and prunes/expires stale active loads
     └─ Online Welford clustering using empirical log-space variance + periodicity
  6. BayesianClassifier (engine/classifier.py + engine/catalog.py)
     └─ Ranks confirmed clusters, sensor models, unconfirmed clusters & regional priors
        using W, PF, inrush, rise_time_s, duration, periodicity, cues, occupancy & feedback
  7. Virtual Meters & Integrator (engine/pipeline.py)
     └─ Opt-in promoted cluster/sensor meters with settle-delay backfill and dt-gap cap
        │
        ▼
HA Platforms & Frontend
  ├─ sensor.py (6 core sensors + dynamic virtual W / total_increasing kWh)
  ├─ binary_sensor.py (dynamic virtual Active sensors)
  ├─ event.py (native load_on / load_off / load_discovered EventEntity)
  ├─ websocket_api.py (query, mutation, and push-subscription WS commands)
  └─ frontend/ (powerspy-panel.js sidebar + powerspy-card.js auto-registered card)
```

## 2. Core Invariants

Preserving these invariants prevents the most common regressions:

1. **No double-ingestion in 3-phase mode**: When `topology == "3_phase"` and individual phase meters (`a`/`b`/`c`) are present, `total` must never be fed into `EdgeDetector`. Enforced in three places: `coordinator.py`, `tools/replay.py`, and guarded inside `PowerSpyEngine._ingest_reading()`.
2. **Engine purity & offline importability**: Nothing under `custom_components/powerspy/engine/` may import `homeassistant` or third-party packages. Top-level `custom_components/powerspy/__init__.py` guards HA imports so `import custom_components.powerspy.engine` works in plain Python 3.12+.
3. **Persistence backward compatibility**: Every engine dataclass implements `to_dict()` / `from_dict()` ignoring unknown keys and using safe defaults. New persisted fields must have defaults so older `.storage/powerspy.engine*` files load cleanly.
4. **Monotonic virtual energy & downtime safety**:
   - Virtual `kWh` sensors are `total_increasing` and never decrease on restart (`restore_virtual_energy()` takes `max()`).
   - `_integrate_to()` skips integration across gaps larger than `PowerSpyConfig.max_integrate_dt_s` (default 300 s) so HA downtime/restarts never fabricate phantom kWh.
5. **Non-load binary sensor isolation**: `StatePowerLearner` rejects non-load `binary_sensor` device classes (`motion`, `presence`, `occupancy`, `door`, `window`, `vibration`, `connectivity`, `battery`, etc.) and scales confidence by matched/total transition hit-rate.
6. **Sub-meter phase locking**: Once a sub-meter's phase is pinned or learned with confidence `>= phase_lock_confidence` (0.65), `SubmeterReconciler` will not match its changes against edges on a conflicting phase.
7. **Active load boundedness**: `PowerSpyEngine.tick()` removes `active_loads` whose `EdgePairer` ON edge expired, and `_reconcile_active_loads_with_residual()` expires unmatched `edge:*` loads if phase residual power stays below their sum for longer than `max(2 * residual_hold_s, 60 s)`.
8. **Single snapshot per coordinator cycle**: Entities read `coordinator.latest_snapshot()` instead of calling `engine.get_snapshot()` directly on every property access.

## 3. Symptom → Where to Look

| Symptom | Primary files & functions | Likely cause / check |
| --- | --- | --- |
| Every 3-phase appliance creates 2 edges / 2 active loads / duplicate clusters | [coordinator.py](file:///home/brendan/git/powerspy/custom_components/powerspy/coordinator.py), [pipeline.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/pipeline.py) (`_ingest_reading`), [tools/replay.py](file:///home/brendan/git/powerspy/tools/replay.py) | `total_entity` being fed alongside `phase_a/b/c_entity` |
| Motion/door/window sensor learns bogus wattage | [sensor_fusion.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/sensor_fusion.py) (`NON_LOAD_BINARY_CLASSES`, `_classify_state`, `_state_confidence`) | Missing `device_class`/hint exclusion or low hit-rate penalty |
| Modulating heat pump or dimmer shows flat wattage or misses mid-run steps | [sensor_fusion.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/sensor_fusion.py) (`ingest_state`, `_apply_learning`, `_fit_numeric_slope`, `_consistency`, `_estimate_watts`) | Modulation threshold too high or linear consistency residual too loose/strict |
| Sub-meter absorbs edge from wrong phase, or misses ramping/joint sub-meters | [submeter_reconciler.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/submeter_reconciler.py) (`_phase_compatible`, `_match_edge`, `pin_phase`) | Phase not yet confident/pinned, or ramp delta outside `reconcile_before_s`/`reconcile_after_s` |
| `submetered_w > total_w` warning in Live Overview | [discovery.py](file:///home/brendan/git/powerspy/custom_components/powerspy/discovery.py), [pipeline.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/pipeline.py) (`get_snapshot`) | Nested circuit + plug sub-meters both selected, or thermal kW sensor included as sub-meter |
| 3-phase EV charger / heat pump split into 3 single-phase loads | [pipeline.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/pipeline.py) (`_try_merge_multiphase_on`, `_try_merge_multiphase_off`) | Per-phase timestamps further apart than `multiphase_window_s` (4 s) or imbalance > 35% |
| Stuck active load never turns off after missed OFF edge | [pipeline.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/pipeline.py) (`tick`, `_reconcile_active_loads_with_residual`) | Check `detector.has_pending(phase)` or conservation grace period (`max(2 * residual_hold_s, 60 s)`) |
| Virtual meter kWh jumped massively after HA restart | [pipeline.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/pipeline.py) (`_integrate_to`, `restore_virtual_energy`) | Check `max_integrate_dt_s` cap and `RestoreEntity` state |
| Noisy meter emits false edges right after a real load switches | [edge_detector.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/edge_detector.py) (`_baseline`, `_update_sigma_ema`, `_seed_history`) | Check `sigma_ema`, `noise_sigma_multiplier`, or `min_step_w` |
| Area cues missing on generically named sensors (e.g. `sensor.aqara_th_04`) | [coordinator.py](file:///home/brendan/git/powerspy/custom_components/powerspy/coordinator.py) (`_resolve_entity_areas`) | Entity/device has no HA Area assigned, or registry lookup failed |
| Night/morning boosts wrong in Docker / HA Container | [coordinator.py](file:///home/brendan/git/powerspy/custom_components/powerspy/coordinator.py) (`_ha_timezone`), [classifier.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/classifier.py), [sensor_fusion.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/sensor_fusion.py) | `tz_name` not passed into `PowerSpyConfig` (defaults to container OS timezone) |
| Wrong wattage priors for North American 120V/240V homes | [catalog.py](file:///home/brendan/git/powerspy/custom_components/powerspy/engine/catalog.py) (`all_priors`), [config_flow.py](file:///home/brendan/git/powerspy/custom_components/powerspy/config_flow.py) | Set `region` to `na_120v` in Tuning/Options or `--region na_120v` in replay |
| Lovelace card `custom:powerspy-card` not found | [__init__.py](file:///home/brendan/git/powerspy/custom_components/powerspy/__init__.py) (`_async_register_frontend`) | Check `frontend.add_extra_js_url` registration for `/powerspy_frontend/powerspy-card.js` |

## 4. Quantitative Validation with Offline Replay

Before changing detection, reconciliation, clustering, or classification heuristics, benchmark against real exported HA history using leave-one-out sub-meter validation:

```bash
# Hold out a single real sub-meter as ground truth and score recall + kWh accuracy
python3 tools/replay.py data/ha_history.json --holdout sensor.dishwasher_power --html data/report.html

# Benchmark every discovered/configured sub-meter automatically
python3 tools/replay.py data/ha_history.json --benchmark-submeters --json data/bench.json --html data/report.html
```

Leave-one-out hides the chosen sub-meter from `SubmeterReconciler`, extracts its true transitions and kWh directly from its own trace, replays the rest of the home through `PowerSpyEngine`, and reports edge recall, estimated vs. true kWh error, best discovered cluster, and top guesses.
