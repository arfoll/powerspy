"""Tests covering correctness fixes, multi-phase grouping, modulation learning, and replay benchmarking."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from custom_components.powerspy.engine import (
    BayesianClassifier,
    ClassifierConfig,
    EdgeDetector,
    EdgeDetectorConfig,
    PowerEdge,
    PowerSpyConfig,
    PowerSpyEngine,
    SensorFusion,
    SubmeterReconciler,
)
from tools import replay


def _edge(edge_id: str, ts: float, phase: str, delta_w: float, *, pf: float | None = None, rise_time_s: float = 0.0) -> PowerEdge:
    return PowerEdge(
        id=edge_id,
        ts=ts,
        phase=phase,
        delta_w=delta_w,
        pf=pf,
        rise_time_s=rise_time_s,
        pre_w=0.0,
        post_w=max(0.0, delta_w),
    )


def test_three_phase_engine_ignores_duplicate_total_meter():
    engine = PowerSpyEngine(PowerSpyConfig(topology="3_phase", min_edge_w=25.0))
    for i in range(6):
        t = i * 5.0
        engine.ingest_meter_reading(t, "a", 100.0)
        engine.ingest_meter_reading(t, "b", 100.0)
        engine.ingest_meter_reading(t, "c", 100.0)
        engine.ingest_meter_reading(t, "total", 300.0)

    # Single appliance (+1000 W) on Phase A also shows up in total.
    for i in range(6, 14):
        t = i * 5.0
        engine.ingest_meter_reading(t, "a", 1100.0)
        engine.ingest_meter_reading(t, "b", 100.0)
        engine.ingest_meter_reading(t, "c", 100.0)
        engine.ingest_meter_reading(t, "total", 1300.0)

    snap = engine.get_snapshot(65.0)
    assert snap.stats["edges_detected"] == 1
    assert len(snap.active_loads) == 1
    assert snap.active_loads[0]["phase"] == "a"


def test_non_load_binary_sensors_excluded_and_hit_rate_penalizes_coincidence():
    fusion = SensorFusion()
    # Motion and door binary sensors must never learn a wattage footprint.
    fusion.ingest_state(0.0, "binary_sensor.kitchen_motion", "off", {"device_class": "motion"})
    fusion.ingest_state(0.0, "binary_sensor.oven_door", "off", {"device_class": "door"})
    for i in range(5):
        t = 100.0 + i * 200.0
        fusion.ingest_state(t, "binary_sensor.kitchen_motion", "on", {"device_class": "motion"})
        fusion.observe_edge(_edge(f"m{i}", t + 1.0, "a", 2000.0))
        fusion.ingest_state(t + 10.0, "binary_sensor.kitchen_motion", "off", {"device_class": "motion"})

        fusion.ingest_state(t + 50.0, "binary_sensor.oven_door", "on", {"device_class": "door"})
        fusion.observe_edge(_edge(f"d{i}", t + 51.0, "a", 2200.0))
        fusion.ingest_state(t + 60.0, "binary_sensor.oven_door", "off", {"device_class": "door"})

    assert fusion.get_model("binary_sensor.kitchen_motion") is None
    assert fusion.get_model("binary_sensor.oven_door") is None

    # A noisy switch that flips 30 times without power changes and coincides 3 times
    # must stay low-confidence due to hit-rate negative evidence.
    sw = "switch.noisy_relay"
    fusion.ingest_state(0.0, sw, "off", {"friendly_name": "Noisy Relay"})
    for i in range(25):
        t = 1000.0 + i * 40.0
        fusion.ingest_state(t, sw, "on", {"friendly_name": "Noisy Relay"})
        fusion.ingest_state(t + 10.0, sw, "off", {"friendly_name": "Noisy Relay"})
    for i in range(3):
        t = 3000.0 + i * 200.0
        fusion.ingest_state(t, sw, "on", {"friendly_name": "Noisy Relay"})
        fusion.observe_edge(_edge(f"sw_on{i}", t + 1.0, "b", 500.0))
        fusion.ingest_state(t + 60.0, sw, "off", {"friendly_name": "Noisy Relay"})

    model = fusion.get_model(sw)
    assert model is not None
    assert model.total_transitions > 50
    assert model.matched_transitions == 3
    assert fusion.is_confident(model, "on") is False
    assert model.confidence < 0.4


def test_numeric_modulation_slope_and_climate_action_and_dimmer_transitions():
    fusion = SensorFusion()
    hp = "sensor.cu401b_thermal_kw"
    fusion.ingest_state(0.0, hp, "0.0", {"unit_of_measurement": "kW"}, domain="sensor")
    # 3 startup cycles at varying thermal outputs (COP ~ 4 -> 250 W per kW)
    for i, (kw, watts) in enumerate([(4.0, 1000.0), (8.0, 2000.0), (6.0, 1500.0)]):
        t = 100.0 + i * 300.0
        fusion.ingest_state(t, hp, str(kw), {"unit_of_measurement": "kW"}, domain="sensor")
        fusion.observe_edge(_edge(f"hp_on{i}", t + 1.0, "a", watts))
        fusion.ingest_state(t + 120.0, hp, "0.0", {"unit_of_measurement": "kW"}, domain="sensor")
        fusion.observe_edge(_edge(f"hp_off{i}", t + 121.0, "a", -watts))

    # Mid-run modulation while staying active: 4 kW -> 8 kW (+1000 W).
    fusion.ingest_state(2000.0, hp, "4.0", {"unit_of_measurement": "kW"}, domain="sensor")
    fusion.observe_edge(_edge("hp_mod_start", 2001.0, "a", 1000.0))
    fusion.ingest_state(2060.0, hp, "8.0", {"unit_of_measurement": "kW"}, domain="sensor")
    mod_claim = fusion.observe_edge(_edge("hp_mod_step", 2061.0, "a", 1000.0))
    assert mod_claim is not None

    model = fusion.get_model(hp)
    assert model is not None
    assert model.numeric_slope_w == pytest.approx(250.0, rel=0.1)
    est_4 = fusion.estimate_for_state(hp, "on", numeric_value=4.0)
    est_8 = fusion.estimate_for_state(hp, "on", numeric_value=8.0)
    assert est_4 is not None and est_8 is not None
    assert est_4["estimated_w"] == pytest.approx(1000.0, rel=0.1)
    assert est_8["estimated_w"] == pytest.approx(2000.0, rel=0.1)

    # Climate transitioning directly heating -> cooling while active learns cooling W.
    clim = "climate.hvac"
    fusion.ingest_state(0.0, clim, "heat", {"hvac_action": "idle"})
    for i in range(3):
        t = 3000.0 + i * 300.0
        fusion.ingest_state(t, clim, "heat", {"hvac_action": "heating"})
        fusion.observe_edge(_edge(f"c_on{i}", t + 1.0, "b", 1500.0))
        fusion.ingest_state(t + 100.0, clim, "heat", {"hvac_action": "idle"})
        fusion.observe_edge(_edge(f"c_off{i}", t + 101.0, "b", -1500.0))
    fusion.ingest_state(4500.0, clim, "heat", {"hvac_action": "heating"})
    fusion.observe_edge(_edge("c_h", 4501.0, "b", 1500.0))
    fusion.ingest_state(4560.0, clim, "cool", {"hvac_action": "cooling"})
    fusion.observe_edge(_edge("c_c", 4561.0, "b", -500.0))
    clim_model = fusion.get_model(clim)
    assert clim_model is not None
    assert clim_model.state_watts_map["cooling"] == pytest.approx(1000.0, abs=20.0)


def test_submeter_phase_filtering_pinning_ramps_and_subset_sum():
    rec = SubmeterReconciler()
    rec.ingest_submeter(0.0, "sensor.plug_a", 0.0)
    rec.pin_phase("sensor.plug_a", "a")

    # Plug A (+500 W) must NOT absorb a +500 W edge on Phase B.
    rec.ingest_submeter(100.0, "sensor.plug_a", 500.0)
    edge_b = _edge("eb1", 101.0, "b", 500.0)
    assert rec.attribute_edge(edge_b) is False
    edge_a = _edge("ea1", 101.0, "a", 500.0)
    assert rec.attribute_edge(edge_a) is True
    assert edge_a.matched_submeters == ["sensor.plug_a"]

    # Ramp coalescing: 3 x +600 W steps from one submeter match a single +1800 W edge.
    rec.ingest_submeter(200.0, "sensor.ramping_dw", 0.0)
    rec.ingest_submeter(210.0, "sensor.ramping_dw", 600.0)
    rec.ingest_submeter(215.0, "sensor.ramping_dw", 1200.0)
    rec.ingest_submeter(220.0, "sensor.ramping_dw", 1800.0)
    ramp_edge = _edge("er1", 212.0, "c", 1800.0)
    assert rec.attribute_edge(ramp_edge) is True
    assert ramp_edge.matched_submeters == ["sensor.ramping_dw"]

    # Subset-sum: an unrelated closer submeter (+300 W) does not block B+C (+600 + +400 = +1000 W).
    rec.ingest_submeter(400.0, "sensor.noise_plug", 0.0)
    rec.ingest_submeter(400.0, "sensor.sub1", 0.0)
    rec.ingest_submeter(400.0, "sensor.sub2", 0.0)
    rec.ingest_submeter(410.0, "sensor.noise_plug", 300.0)  # dt = 0
    rec.ingest_submeter(412.0, "sensor.sub1", 600.0)  # dt = 2
    rec.ingest_submeter(414.0, "sensor.sub2", 400.0)  # dt = 4
    combo_edge = _edge("ec1", 410.0, "total", 1000.0)
    assert rec.attribute_edge(combo_edge) is True
    assert set(combo_edge.matched_submeters) == {"sensor.sub1", "sensor.sub2"}


def test_edge_detector_sigma_ema_prevents_post_edge_noise_triggers():
    detector = EdgeDetector(EdgeDetectorConfig(min_step_w=25.0, settling_window_s=18.0))
    # Build a noisy baseline (~ +/- 18 W jitter around 200 W)
    noisy = [200, 218, 184, 215, 188, 212, 185, 216, 183, 214, 186, 215]
    t = 0.0
    for w in noisy:
        assert detector.add_sample("total", t, float(w)) == []
        t += 5.0
    # Real +800 W step settles cleanly.
    edges = []
    for _ in range(6):
        edges.extend(detector.add_sample("total", t, 1000.0))
        t += 5.0
    assert len(edges) == 1
    # Immediately after settling, a +/- 30 W noise wiggle (larger than min_step_w=25)
    # should still be absorbed by the carried-over sigma_ema.
    for w in [1030.0, 975.0, 1020.0, 990.0]:
        assert detector.add_sample("total", t, w) == []
        t += 5.0


def test_multiphase_three_phase_ev_charger_grouping():
    engine = PowerSpyEngine(PowerSpyConfig(topology="3_phase", min_edge_w=25.0))
    # Baseline on all 3 phases
    for i in range(5):
        t = i * 5.0
        engine.ingest_meter_bundle(t, {"a": 100.0, "b": 100.0, "c": 100.0})
    # Balanced 3-phase EV charger turns ON: +3600 W on each phase (10.8 kW total)
    for i in range(5, 13):
        t = i * 5.0
        engine.ingest_meter_bundle(t, {"a": 3700.0, "b": 3700.0, "c": 3700.0})

    snap_on = engine.get_snapshot(60.0)
    assert len(snap_on.active_loads) == 1
    ev_load = snap_on.active_loads[0]
    assert ev_load["phase"] == "abc"
    assert ev_load["phases"] == ["a", "b", "c"]
    assert ev_load["estimated_w"] == pytest.approx(10800.0, abs=10.0)
    assert ev_load["name"] == "EV Charger"
    # Per-phase breakdown splits the 10.8 kW evenly across a, b, c.
    for p in ("a", "b", "c"):
        assert snap_on.per_phase[p]["guessed_w"] == pytest.approx(3600.0, abs=20.0)

    # EV charger turns OFF across all 3 phases -> completes one multi-phase cycle/cluster.
    for i in range(13, 21):
        t = i * 5.0
        engine.ingest_meter_bundle(t, {"a": 100.0, "b": 100.0, "c": 100.0})
    snap_off = engine.get_snapshot(105.0)
    assert snap_off.active_loads == []
    assert snap_off.stats["cycles_completed"] == 1
    clusters = engine.cluster_list()
    assert len(clusters) == 1
    assert clusters[0]["phase"] == "abc"
    assert clusters[0]["mean_w"] == pytest.approx(10800.0, abs=10.0)


def test_clock_gap_cap_pruning_conservation_and_feedback_loop():
    engine = PowerSpyEngine(
        PowerSpyConfig(topology="single_phase", min_edge_w=25.0, max_integrate_dt_s=300.0)
    )
    for i in range(5):
        engine.ingest_meter_reading(i * 5.0, "total", 100.0)
    # Turn ON 2000 W load
    for i in range(5, 12):
        engine.ingest_meter_reading(i * 5.0, "total", 2100.0)
    assert len(engine.active_loads) == 1
    on_event = engine.events[-1]
    assert on_event.cluster_id is None

    # Rename/label an event that has no cluster yet -> creates a confirmed cluster + VM!
    engine.confirm_event(on_event.id, label="Kettle", track_energy=True, now_ts=60.0)
    assert on_event.cluster_id is not None
    cid = on_event.cluster_id
    vm_key = f"cluster:{cid}"
    assert vm_key in engine.virtual_meters
    # Attach active load to this cluster and set VM power to simulate active load across restart.
    active_load = next(iter(engine.active_loads.values()))
    active_load.cluster_id = cid
    engine._update_virtual_powers(60.0)
    assert engine.virtual_meters[vm_key]["power_w"] == pytest.approx(2000.0)
    before_kwh = engine.virtual_meters[vm_key]["energy_kwh"]

    # Simulate a 3-hour downtime gap (10800 s > max_integrate_dt_s=300 s):
    # virtual energy MUST NOT jump by 6 kWh!
    engine.tick(60.0 + 10800.0)
    assert engine.virtual_meters[vm_key]["energy_kwh"] == pytest.approx(before_kwh)

    # Simulate missed OFF edge: actual residual drops back to 100 W without emitting OFF edge
    # (e.g. via reconciler update), conservation check should expire the stuck 2000 W load.
    t_now = 60.0 + 10800.0
    engine.reconciler.update_aggregate(t_now, "total", 100.0)
    engine.reconciler.accept_residual_change("total", now_ts=t_now)
    engine.tick(t_now + 10.0)
    engine.tick(t_now + 80.0)
    assert engine.active_loads == {}

    # Negative feedback lowers catalog prior score.
    clf = BayesianClassifier(ClassifierConfig(region="na_120v", tz_name="UTC"))
    midday = datetime(2026, 6, 1, 13, 0, tzinfo=timezone.utc).timestamp()
    slow_edge = _edge("hp1", midday, "total", 1500.0, pf=0.85, rise_time_s=20.0)
    guesses = clf.classify_edge(slow_edge, now_ts=midday)
    assert any("Slow ramp" in r for g in guesses for r in g.reasons)
    top_prior = guesses[0].prior_id
    top_conf_before = guesses[0].confidence
    assert top_prior is not None
    clf.record_prior_feedback(top_prior, -1.5)
    guesses_after = clf.classify_edge(slow_edge, now_ts=midday)
    after_conf = next((g.confidence for g in guesses_after if g.prior_id == top_prior), 0.0)
    assert after_conf < top_conf_before


def test_replay_leave_one_out_submeter_benchmark():
    # Build a synthetic 3-phase history with a sub-metered 1800 W dishwasher on phase A
    # AND a duplicate total_power sensor (verifies replay also avoids double-counting).
    events = []
    base = 1_700_000_000.0
    for step in range(0, 1200, 10):
        ts = base + step
        dw = 1800.0 if (100 <= step < 400 or 600 <= step < 900) else 0.0
        pa = 200.0 + dw
        pb = 150.0
        pc = 100.0
        events.append({"entity_id": "sensor.phase_a_power", "state": str(pa), "attributes": {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}, "ts": ts})
        events.append({"entity_id": "sensor.phase_b_power", "state": str(pb), "attributes": {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}, "ts": ts})
        events.append({"entity_id": "sensor.phase_c_power", "state": str(pc), "attributes": {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}, "ts": ts})
        events.append({"entity_id": "sensor.total_power", "state": str(pa + pb + pc), "attributes": {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}, "ts": ts})
        events.append({"entity_id": "sensor.dishwasher_power", "state": str(dw), "attributes": {"unit_of_measurement": "W", "device_class": "power", "state_class": "measurement"}, "ts": ts})

    summary = replay.replay_events(events)
    # Only 4 edges (2 ON + 2 OFF on phase A), NOT 8 (total_power skipped).
    assert summary["engine_stats"]["edges_detected"] == 4
    assert summary["engine_stats"]["edges_attributed_submeter"] == 4

    benchmarks = replay.benchmark_submeters(events, holdout_entities=["sensor.dishwasher_power"])
    assert len(benchmarks) == 1
    b = benchmarks[0]
    assert b["entity_id"] == "sensor.dishwasher_power"
    assert b["gt_edges"] == 4
    assert b["edge_recall"] == pytest.approx(1.0)
    assert b["true_kwh"] == pytest.approx(0.3, rel=0.05)
    assert b["estimated_cycle_kwh"] == pytest.approx(0.3, rel=0.1)
    assert b["kwh_error_pct"] is not None and b["kwh_error_pct"] < 10.0
    assert b["best_cluster_id"] is not None

    # HTML report includes the benchmark section when present.
    summary["benchmarks"] = benchmarks
    html_out = replay.build_html_report(summary)
    assert "Leave-one-out sub-meter benchmark" in html_out
    assert "sensor.dishwasher_power" in html_out


def test_guest_occupancy_and_hvac_temperature_pressure_exclusion():
    fusion = SensorFusion()
    t0 = 1_700_000_000.0
    # Everyone tracked is away -> occupancy is "away".
    fusion.ingest_state(t0, "zone.home", "0", {})
    fusion.ingest_state(t0 + 1, "person.alice", "not_home", {})
    assert fusion.occupancy_mode == "away"

    # A guest turns on a light -> occupancy switches to "guest" (treated as occupied).
    fusion.ingest_state(t0 + 10, "light.kitchen", "off", {})
    fusion.ingest_state(t0 + 20, "light.kitchen", "on", {})
    assert fusion.occupancy_mode == "guest"

    # Classifier should NOT apply away_penalty to Kettle while in "guest" mode.
    clf = BayesianClassifier()
    kettle_edge = _edge("k1", t0 + 30, "total", 2200.0, pf=0.99)
    guest_guesses = clf.classify_edge(kettle_edge, occupancy_mode="guest", now_ts=t0 + 30)
    away_guesses = clf.classify_edge(kettle_edge, occupancy_mode="away", now_ts=t0 + 30)
    guest_kettle = next((g.confidence for g in guest_guesses if g.prior_id == "kettle"), 0.0)
    away_kettle = next((g.confidence for g in away_guesses if g.prior_id == "kettle"), 0.0)
    assert guest_kettle > away_kettle

    # After guest_timeout_s with no further indoor activity, occupancy returns to "away".
    fusion.active_cues(t0 + 4000)
    assert fusion.occupancy_mode == "away"

    # HVAC-prefixed temperature/pressure sensors must NOT enter StatePowerLearner.
    fusion.ingest_state(
        t0 + 50,
        "sensor.cu401b_s_return_temperature",
        "28.5",
        {"unit_of_measurement": "°C", "device_class": "temperature"},
        domain="sensor",
    )
    fusion.ingest_state(
        t0 + 60,
        "sensor.cu401b_s_return_temperature",
        "35.0",
        {"unit_of_measurement": "°C", "device_class": "temperature"},
        domain="sensor",
    )
    fusion.observe_edge(_edge("hp_t", t0 + 61, "total", 1400.0))
    assert fusion.get_model("sensor.cu401b_s_return_temperature") is None


def test_modulating_hvac_binary_and_continuous_numeric_residual_regression():
    # 1. Modulating HVAC binary compressor with wide wattage spread (800 W heating vs 2000 W DHW)
    #    still reaches confidence because transition hit-rate is high.
    fusion = SensorFusion()
    comp = "binary_sensor.cu401b_s_compressor"
    fusion.ingest_state(0.0, comp, "off", {"friendly_name": "CU401B Compressor"})
    for i, w in enumerate([850.0, 2000.0, 950.0, 1950.0, 1100.0]):
        t = 100.0 + i * 300.0
        fusion.ingest_state(t, comp, "on", {"friendly_name": "CU401B Compressor"})
        fusion.observe_edge(_edge(f"comp_on{i}", t + 1.0, "a", w))
        fusion.ingest_state(t + 120.0, comp, "off", {"friendly_name": "CU401B Compressor"})
        fusion.observe_edge(_edge(f"comp_off{i}", t + 121.0, "a", -w))
    comp_model = fusion.get_model(comp)
    assert comp_model is not None
    assert fusion.is_confident(comp_model, "on") is True

    # 2. Smoothly modulating numeric sensor (no sharp edges at all) learns phase & slope
    #    purely from continuous residual regression in tick().
    engine = PowerSpyEngine(PowerSpyConfig(topology="3_phase", min_edge_w=25.0))
    mod_eid = "sensor.cu401b_s_compressor_modulation"
    # Baseline off (phase a=200, b=150, c=100)
    t = 0.0
    engine.ingest_context_state(t, mod_eid, "0", {"unit_of_measurement": "%"}, domain="sensor")
    for _ in range(4):
        engine.ingest_meter_bundle(t, {"a": 200.0, "b": 150.0, "c": 100.0})
        engine.tick(t)
        t += 35.0
    # Smooth ramp on phase C: 20 W per % modulation (20% -> +400 W ... 80% -> +1600 W)
    for pct in (20, 30, 40, 50, 60, 70, 80, 65):
        engine.ingest_context_state(t, mod_eid, str(pct), {"unit_of_measurement": "%"}, domain="sensor")
        engine.ingest_meter_bundle(t, {"a": 200.0, "b": 150.0, "c": 100.0 + pct * 20.0})
        engine.reconciler.accept_residual_change("c", now_ts=t)
        engine.tick(t)
        t += 35.0
    mod_model = engine.fusion.get_model(mod_eid)
    assert mod_model is not None
    assert mod_model.phase == "c"
    assert mod_model.numeric_slope_w == pytest.approx(20.0, rel=0.15)
    assert engine.fusion.is_confident(mod_model, "on") is True
    assert f"sensor:{mod_eid}" in engine.active_loads
    assert engine.active_loads[f"sensor:{mod_eid}"].estimated_w == pytest.approx(1300.0, rel=0.15)


