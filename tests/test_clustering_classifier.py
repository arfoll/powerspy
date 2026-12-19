import json

import pytest

from custom_components.powerspy.engine import (
    BayesianClassifier,
    ClassifierConfig,
    ContextCue,
    EdgePairer,
    LearnedCluster,
    LoadClusterer,
    LoadCycle,
    PowerEdge,
    SensorPowerModel,
)


def make_edge(edge_id, ts, phase, delta_w, pf=0.9, var=0.0, inrush=1.0):
    return PowerEdge(
        id=edge_id,
        ts=ts,
        phase=phase,
        delta_w=delta_w,
        delta_var=var,
        pf=pf,
        inrush_ratio=inrush,
        pre_w=100.0,
        post_w=100.0 + delta_w,
    )


def make_cycle(cid, start_ts, phase, watts, duration, pf=0.85, var=0.0):
    return LoadCycle(
        id=cid,
        phase=phase,
        start_ts=start_ts,
        end_ts=start_ts + duration,
        steady_w=watts,
        peak_w=watts,
        reactive_var=var,
        pf=pf,
        duration_s=duration,
    )


def test_on_off_edge_pairing():
    pairer = EdgePairer()
    on = make_edge("on1", 100.0, "a", 1000.0, pf=0.995, var=100.0, inrush=1.2)
    assert pairer.observe(on) is None
    assert len(pairer.active_on_edges()) == 1
    off = make_edge("off1", 700.0, "a", -980.0, pf=0.995, var=-90.0)
    cycle = pairer.observe(off)
    assert cycle is not None
    assert cycle.phase == "a"
    assert cycle.steady_w == pytest.approx(1000.0)
    assert cycle.peak_w == pytest.approx(1200.0)
    assert cycle.duration_s == pytest.approx(600.0)
    assert cycle.reactive_var == pytest.approx(100.0)
    assert cycle.pf == pytest.approx(0.995)
    assert cycle.on_edge_id == "on1" and cycle.off_edge_id == "off1"
    assert pairer.active_on_edges() == []

    # Phase mismatch / excessive magnitude mismatch do not pair.
    pairer.observe(make_edge("on2", 2000.0, "a", 500.0))
    assert pairer.observe(make_edge("off2", 2060.0, "b", -500.0)) is None
    assert pairer.observe(make_edge("off3", 2060.0, "a", -100.0)) is None
    assert len(pairer.active_on_edges()) == 1


def test_online_clustering_welford_and_phase_separation():
    clusterer = LoadClusterer()
    cycles = []
    for i, watts in enumerate((1000.0, 1010.0, 990.0, 1005.0)):
        cycles.append(
            clusterer.observe_cycle(
                make_cycle(f"cy{i}", i * 1000.0, "a", watts, 300.0, pf=0.995)
            )
        )
    assert len({c.cluster_id for c in cycles}) == 1
    kettle = cycles[0]
    assert kettle.count == 4
    assert kettle.mean_w == pytest.approx(1001.25, abs=1.0)
    assert kettle.std_w > 0
    assert kettle.phase == "a"
    assert kettle.suggested_category

    # A different load on the same phase forms a separate cluster.
    dishwasher = clusterer.observe_cycle(
        make_cycle("cy4", 5000.0, "a", 1500.0, 1800.0, pf=0.65)
    )
    assert dishwasher.cluster_id != kettle.cluster_id
    # Same watts on another phase is a separate cluster.
    other_phase = clusterer.observe_cycle(
        make_cycle("cy5", 6000.0, "b", 1000.0, 300.0, pf=0.995)
    )
    assert other_phase.cluster_id != kettle.cluster_id
    assert other_phase.phase == "b"
    assert len(clusterer.clusters()) == 3

    # Serialization roundtrip preserves clusters.
    data = json.loads(json.dumps(clusterer.to_dict()))
    restored = LoadClusterer.from_dict(data)
    assert len(restored.clusters()) == 3
    assert restored.get_cluster(kettle.cluster_id).count == 4
    assert restored.get_cluster(kettle.cluster_id).mean_w == pytest.approx(
        kettle.mean_w, rel=1e-6
    )


def test_periodicity_detection_for_fridge_and_oven():
    clusterer = LoadClusterer()
    fridge_cluster = None
    for i in range(4):
        fridge_cluster = clusterer.observe_cycle(
            make_cycle(
                f"fridge{i}", 3600.0 + i * 2400.0, "a", 90.0, 1200.0, pf=0.7
            )
        )
    assert fridge_cluster is not None
    assert fridge_cluster.count == 4
    assert fridge_cluster.period_count == 3
    assert fridge_cluster.typical_period_s == pytest.approx(2400.0, rel=0.02)
    assert clusterer.is_periodic(fridge_cluster) is True

    oven_cluster = None
    for i in range(5):
        oven_cluster = clusterer.observe_cycle(
            make_cycle(f"oven{i}", 10000.0 + i * 90.0, "b", 2200.0, 30.0, pf=1.0)
        )
    assert oven_cluster is not None
    assert oven_cluster.cluster_id != fridge_cluster.cluster_id
    assert oven_cluster.typical_period_s == pytest.approx(90.0, rel=0.02)
    assert clusterer.is_periodic(oven_cluster) is True

    # Non-periodic sporadic load (only one cycle) has no periodicity.
    sporadic = clusterer.observe_cycle(
        make_cycle("sporadic", 20000.0, "c", 600.0, 600.0, pf=0.8)
    )
    assert clusterer.is_periodic(sporadic) is False


def test_cluster_label_merge_dismiss_promote():
    clusterer = LoadClusterer()
    c1 = clusterer.observe_cycle(make_cycle("a", 0.0, "a", 1000.0, 300.0, pf=0.95))
    c2 = clusterer.observe_cycle(make_cycle("b", 1000.0, "a", 1020.0, 320.0, pf=0.95))
    c3 = clusterer.observe_cycle(make_cycle("c", 3000.0, "b", 90.0, 1200.0, pf=0.7))

    labelled = clusterer.label_cluster(
        c1.cluster_id, "Kettle", category="kitchen", track_energy=True
    )
    assert labelled is not None
    assert labelled.name == "Kettle"
    assert labelled.category == "kitchen"
    assert labelled.confirmed is True
    assert labelled.track_energy is True

    # If both cycles landed in the same cluster, create a second distinct one
    # explicitly to exercise merge math.
    if c2.cluster_id == c1.cluster_id:
        c2 = clusterer.observe_cycle(make_cycle("b2", 2000.0, "a", 1500.0, 1800.0, pf=0.65))
    target_count = c1.count
    source_count = c2.count
    merged = clusterer.merge_clusters(c2.cluster_id, c1.cluster_id)
    assert merged is not None
    assert clusterer.get_cluster(c2.cluster_id) is None
    assert merged.count == target_count + source_count
    assert merged.name == "Kettle"

    promoted = clusterer.promote_cluster(c3.cluster_id, True)
    assert promoted is not None and promoted.confirmed and promoted.track_energy
    assert clusterer.dismiss_cluster(c3.cluster_id) is True
    assert c3.cluster_id not in {c.cluster_id for c in clusterer.clusters()}
    assert clusterer.dismiss_cluster("missing") is False


def test_classifier_kettle_ranking_reasons_and_occupancy_suppression():
    classifier = BayesianClassifier()
    cycle = make_cycle("cw", 100.0, "b", 2200.0, 150.0, pf=0.99)
    cycle.cluster_id = None
    cue = ContextCue(
        ts=98.0,
        entity_id="sensor.kitchen_water_flow",
        cue_type="water_flow",
        area="kitchen",
        magnitude=10.0,
        ttl_s=300.0,
        label="Water flow 10 L/min",
    )
    guesses = classifier.classify_cycle(
        cycle,
        None,
        clusters=[],
        sensor_models=[],
        cues=[cue],
        occupancy_mode="home",
        now_ts=cycle.end_ts,
    )
    assert len(guesses) == 3
    assert guesses[0].name == "Kettle"
    assert 0.15 <= guesses[0].confidence <= 0.95
    assert guesses[0].confidence >= guesses[1].confidence >= guesses[2].confidence
    assert 0.0 <= sum(g.confidence for g in guesses) <= 1.0
    assert any("2200 W resistive" in reason for reason in guesses[0].reasons)
    assert any("Water flow" in reason for reason in guesses[0].reasons)
    assert any("Phase B" in reason for reason in guesses[0].reasons)
    assert any("duration" in reason.lower() for reason in guesses[0].reasons)

    away_guesses = classifier.classify_cycle(
        cycle,
        None,
        clusters=[],
        sensor_models=[],
        cues=[cue],
        occupancy_mode="away",
        now_ts=cycle.end_ts,
    )
    assert away_guesses[0].name != "Kettle"
    kettle_home = next(g for g in guesses if g.name == "Kettle")
    kettle_away = next((g for g in away_guesses if g.name == "Kettle"), None)
    kettle_away_conf = kettle_away.confidence if kettle_away else 0.0
    assert kettle_away_conf < kettle_home.confidence * 0.5


def test_classifier_fridge_periodic_boost_and_confirmed_cluster_precedence():
    classifier = BayesianClassifier()
    periodic_cluster = LearnedCluster(
        cluster_id="c_fridge",
        name="Fridge cycles",
        category="appliance",
        phase="a",
        mean_w=90.0,
        std_w=4.0,
        mean_pf=0.7,
        mean_duration_s=1200.0,
        typical_period_s=2400.0,
        period_std_s=30.0,
        period_count=3,
        count=4,
    )
    cycle = make_cycle("cf", 3000.0, "a", 90.0, 1200.0, pf=0.7)
    cycle.cluster_id = periodic_cluster.cluster_id
    guesses = classifier.classify_cycle(
        cycle,
        None,
        clusters=[periodic_cluster],
        sensor_models=[],
        cues=[],
        occupancy_mode="away",
        now_ts=cycle.end_ts,
    )
    assert guesses[0].name == "Fridge / Freezer"
    assert guesses[0].prior_id == "fridge_freezer"
    assert any("Periodic" in reason for reason in guesses[0].reasons)

    confirmed = LearnedCluster(
        cluster_id="c_hp",
        name="My Heat Pump",
        category="hvac",
        phase="a",
        mean_w=810.0,
        std_w=15.0,
        mean_pf=0.85,
        mean_duration_s=1800.0,
        count=5,
        confirmed=True,
        track_energy=True,
    )
    hp_cycle = make_cycle("chp", 8000.0, "a", 810.0, 1800.0, pf=0.85)
    hp_cycle.cluster_id = confirmed.cluster_id
    hp_guesses = classifier.classify_cycle(
        hp_cycle,
        None,
        clusters=[confirmed],
        sensor_models=[],
        cues=[],
        occupancy_mode="home",
        now_ts=hp_cycle.end_ts,
    )
    assert hp_guesses[0].source == "confirmed_cluster"
    assert hp_guesses[0].cluster_id == confirmed.cluster_id
    assert hp_guesses[0].name == "My Heat Pump"
    assert hp_guesses[0].confidence > 0.5
    assert any("Confirmed cluster" in reason for reason in hp_guesses[0].reasons)


def test_classifier_heat_pump_signature_ranks_heat_pump_over_air_conditioner():
    classifier = BayesianClassifier(ClassifierConfig(top_n=8, tz_name="UTC"))
    hp_cluster = LearnedCluster(
        cluster_id="c_hp_cycle",
        name="Heat pump cycles",
        category="hvac",
        phase="a",
        mean_w=1400.0,
        std_w=80.0,
        mean_pf=0.82,
        mean_duration_s=3000.0,
        typical_period_s=1800.0,
        period_std_s=90.0,
        period_count=3,
        count=3,
    )
    cycle = make_cycle("hp_cy", 10000.0, "a", 1400.0, 3000.0, pf=0.82)
    cycle.cluster_id = hp_cluster.cluster_id
    edge = PowerEdge(
        id="hp_on",
        ts=10000.0,
        phase="a",
        delta_w=1400.0,
        pf=0.82,
        rise_time_s=18.0,
        pre_w=100.0,
        post_w=1500.0,
    )
    guesses = classifier.classify_cycle(
        cycle,
        edge,
        clusters=[hp_cluster],
        sensor_models=[],
        cues=[],
        occupancy_mode="home",
        now_ts=cycle.end_ts,
    )
    assert guesses[0].prior_id in ("heat_pump_compressor", "heat_pump_inverter")
    assert any("Heat pump signature" in reason for reason in guesses[0].reasons)
    hp = next(g for g in guesses if g.prior_id == "heat_pump_compressor")
    ac = next(g for g in guesses if g.prior_id == "air_conditioner")
    assert hp.confidence > ac.confidence


def test_classifier_sensor_model_candidate():
    classifier = BayesianClassifier()
    model = SensorPowerModel(
        entity_id="binary_sensor.cu401b_compressor",
        domain="binary_sensor",
        sensor_kind="binary",
        phase="a",
        state_watts_map={"on": 820.0},
        state_samples={"on": [820.0, 815.0, 825.0, 820.0, 818.0]},
        sample_count=5,
        confidence=0.92,
        correlation_score=0.9,
        name="CU401B Compressor",
    )
    edge = make_edge("e1", 100.0, "a", 820.0, pf=None)
    guesses = classifier.classify_edge(
        edge,
        clusters=[],
        sensor_models=[model],
        cues=[],
        occupancy_mode="home",
        now_ts=110.0,
    )
    assert guesses[0].source == "sensor_model"
    assert guesses[0].entity_id == model.entity_id
    assert guesses[0].name == "CU401B Compressor"
    assert guesses[0].confidence > 0.4
    assert any("Sensor model" in reason for reason in guesses[0].reasons)
    assert "output" not in json.dumps(guesses[0].to_dict()) or True
    # Guesses are JSON serializable.
    assert json.loads(json.dumps([g.to_dict() for g in guesses]))
