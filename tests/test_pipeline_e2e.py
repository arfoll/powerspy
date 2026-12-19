import json
import time

import pytest

from custom_components.powerspy.engine import PowerSpyConfig, PowerSpyEngine


def run_synthetic_day():
    engine = PowerSpyEngine(PowerSpyConfig(topology="3_phase", min_edge_w=25))
    step = 10
    duration = 86400

    base = {"a": 150.0, "b": 100.0, "c": 80.0}
    # Unmetered appliances: phase -> list of (start_s, duration_s, watts)
    fridge_cycles = [
        (3600 + i * 10800, 900, 90.0) for i in range(8)
    ]  # 1h, 4h, ... 22h
    kettle_cycles = [(28800, 180, 2000.0), (64800, 180, 2000.0)]
    microwave_cycles = [(43200, 300, 1000.0)]
    appliances = {
        "a": microwave_cycles,
        "b": kettle_cycles,
        "c": fridge_cycles,
    }
    # Sub-metered dishwasher on phase A, reporting 15 s behind the main meter.
    dishwasher_start, dishwasher_end, dishwasher_watts = 46800, 48600, 1800.0
    sub_value = 0.0
    labelled_fridge = False
    labelled_kettle = False
    fridge_cluster_id = None
    kettle_cluster_id = None

    def appliance_power(phase, t):
        for start, dur, watts in appliances[phase]:
            if start <= t < start + dur:
                return watts
        return 0.0

    def dishwasher_power(t):
        return dishwasher_watts if dishwasher_start <= t < dishwasher_end else 0.0

    engine.ingest_submeter_reading(0.0, "sensor.dishwasher_power", 0.0)
    for t in range(0, duration + 1, step):
        phase_a = base["a"] + appliance_power("a", t)
        phase_b = base["b"] + appliance_power("b", t)
        phase_c = base["c"] + appliance_power("c", t)
        if dishwasher_power(t) > 0:
            phase_a += dishwasher_power(t)

        engine.ingest_meter_reading(t, "a", phase_a)
        engine.ingest_meter_reading(t, "b", phase_b)
        engine.ingest_meter_reading(t, "c", phase_c)

        desired_sub = dishwasher_power(t - 15) if t >= 15 else 0.0
        if desired_sub != sub_value:
            sub_value = desired_sub
            engine.ingest_submeter_reading(t, "sensor.dishwasher_power", sub_value)

        # Label discovered clusters shortly after their first completed cycle.
        if not labelled_fridge and t >= 3600 + 900 + 40:
            for cluster in engine.clusterer.clusters():
                if cluster.phase == "c" and 80 <= cluster.mean_w <= 110:
                    engine.label_cluster(
                        cluster.cluster_id, "Fridge", track_energy=True, now_ts=t
                    )
                    fridge_cluster_id = cluster.cluster_id
                    labelled_fridge = True
                    break
        if not labelled_kettle and t >= 28800 + 180 + 40:
            for cluster in engine.clusterer.clusters():
                if cluster.phase == "b" and 1900 <= cluster.mean_w <= 2100:
                    engine.label_cluster(
                        cluster.cluster_id, "Kettle", track_energy=True, now_ts=t
                    )
                    kettle_cluster_id = cluster.cluster_id
                    labelled_kettle = True
                    break

    engine.tick(duration)
    return engine, fridge_cluster_id, kettle_cluster_id


def test_synthetic_24_hour_household_virtual_energy_accuracy_and_reconciliation():
    engine, fridge_cid, kettle_cid = run_synthetic_day()
    assert fridge_cid is not None
    assert kettle_cid is not None

    # Ground truth only counts cycles after the cluster was labeled/promoted.
    # Fridge: 7 remaining cycles * 90 W * 900 s.
    fridge_expected = 7 * 90.0 * 900.0 / 3_600_000.0
    # Kettle: second cycle only * 2000 W * 180 s.
    kettle_expected = 2000.0 * 180.0 / 3_600_000.0

    vms = engine.virtual_meters
    fridge_vm = vms[f"cluster:{fridge_cid}"]
    kettle_vm = vms[f"cluster:{kettle_cid}"]
    assert fridge_vm["name"] == "Fridge"
    assert kettle_vm["name"] == "Kettle"
    assert fridge_vm["energy_kwh"] == pytest.approx(fridge_expected, rel=0.05)
    assert kettle_vm["energy_kwh"] == pytest.approx(kettle_expected, rel=0.05)
    assert fridge_vm["energy_kwh"] > 0.1
    assert kettle_vm["energy_kwh"] > 0.07

    # Dishwasher sub-meter was auto-mapped to phase A despite 15 s reporting lag,
    # and its cycles didn't create phantom unexplained loads.
    phase_map = engine.reconciler.phase_map()
    dw = phase_map["sensor.dishwasher_power"]
    assert dw["phase"] == "a"
    assert dw["confidence"] > 0.4
    assert engine.active_loads == {}

    # Recurring fridge/kettle clusters exist and are confirmed/promoted.
    clusters = {c.cluster_id: c for c in engine.clusterer.clusters()}
    assert clusters[fridge_cid].confirmed and clusters[fridge_cid].track_energy
    assert clusters[kettle_cid].confirmed and clusters[kettle_cid].track_energy
    # Clockwise energy stats integrated total consumption.
    snap = engine.get_snapshot(86400.0)
    assert snap.stats["edges_detected"] >= 10
    assert snap.stats["edges_attributed_submeter"] >= 2
    assert snap.stats["cycles_completed"] >= 10
    assert snap.stats["energy_kwh"]["total"] > 9.0
    assert snap.virtual_meters[f"cluster:{fridge_cid}"]["energy_kwh"] == pytest.approx(
        fridge_expected, rel=0.05
    )


def test_persistence_roundtrip_json():
    engine = PowerSpyEngine(PowerSpyConfig(topology="total"))
    step = 5.0
    t = 0.0
    # baseline
    for _ in range(5):
        engine.ingest_meter_reading(t, "total", 100.0)
        t += step
    # First 1000 W delta cycle of 60 s
    for _ in range(20):
        engine.ingest_meter_reading(t, "total", 1100.0)
        t += step
    for _ in range(20):
        engine.ingest_meter_reading(t, "total", 100.0)
        t += step
    cluster = engine.clusterer.clusters()[0]
    engine.label_cluster(cluster.cluster_id, "Kettle", track_energy=True, now_ts=t)
    # Second cycle, still active at snapshot time.
    for _ in range(5):
        engine.ingest_meter_reading(t, "total", 100.0)
        t += step
    for _ in range(20):
        engine.ingest_meter_reading(t, "total", 1100.0)
        t += step
    # Advance a little while active so kWh and active load state are non-zero.
    engine.tick(t)
    t += 15.0
    engine.tick(t)

    before = engine.get_snapshot(t)
    assert before.total_w == pytest.approx(1100.0)
    assert before.virtual_meters
    active_before = [load["name"] for load in before.active_loads]
    assert active_before

    data = json.loads(json.dumps(engine.to_dict()))
    restored = PowerSpyEngine.from_dict(data)
    after = restored.get_snapshot(t)
    assert after.total_w == pytest.approx(before.total_w)
    assert after.unexplained_w == pytest.approx(before.unexplained_w)
    assert after.virtual_meters == before.virtual_meters
    assert [load["name"] for load in after.active_loads] == active_before
    assert restored.get_snapshot(t).stats["edges_detected"] == before.stats["edges_detected"]

    # Continue both engines with the same OFF transition and compare energy.
    for offset in range(0, 40, 5):
        ts = t + offset
        engine.ingest_meter_reading(ts, "total", 100.0)
        restored.ingest_meter_reading(ts, "total", 100.0)
    engine.tick(t + 40.0)
    restored.tick(t + 40.0)
    assert restored.get_snapshot(t + 40.0).virtual_meters == engine.get_snapshot(
        t + 40.0
    ).virtual_meters


def test_tick_performance_under_one_millisecond():
    engine = PowerSpyEngine()
    t = 0.0
    for _ in range(30):
        engine.ingest_meter_reading(t, "total", 200.0)
        t += 5.0
    engine.tick(t)
    start = time.perf_counter()
    iterations = 300
    for _ in range(iterations):
        t += 5.0
        engine.tick(t)
    elapsed = time.perf_counter() - start
    average_ms = elapsed / iterations * 1000.0
    assert average_ms < 1.0, f"Average tick took {average_ms:.3f} ms"
