from datetime import datetime, timezone

import pytest

from custom_components.powerspy.engine import (
    CueBusConfig,
    PowerEdge,
    SensorFusion,
    StatePowerLearner,
)


def edge(edge_id, ts, phase, delta_w):
    return PowerEdge(
        id=edge_id,
        ts=ts,
        phase=phase,
        delta_w=delta_w,
        pre_w=0.0,
        post_w=delta_w,
    )


def test_binary_sensor_power_footprint_learning_and_immediate_explanation():
    fusion = SensorFusion()
    eid = "binary_sensor.cu401b_compressor"
    attrs = {"friendly_name": "CU401B Compressor"}
    fusion.ingest_state(0.0, eid, "off", attrs)
    fusion.pop_state_notifications()

    last_claim = None
    for i in range(4):
        on_ts = 100.0 + i * 200.0
        fusion.ingest_state(on_ts, eid, "on", attrs)
        claim = fusion.observe_edge(
            edge(f"eon{i}", on_ts + 1.0, "a", 820.0 if i % 2 == 0 else 840.0)
        )
        off_ts = on_ts + 100.0
        fusion.ingest_state(off_ts, eid, "off", attrs)
        off_claim = fusion.observe_edge(
            edge(f"eoff{i}", off_ts + 1.0, "a", -810.0 if i % 2 == 0 else -830.0)
        )
        if claim:
            last_claim = claim

    model = fusion.get_model(eid)
    assert model is not None
    assert model.domain == "binary_sensor"
    assert model.phase == "a"
    assert model.sample_count >= 6
    assert 810 <= model.state_watts_map["on"] <= 840
    assert model.confidence >= 0.5
    assert model.off_symmetry > 0.9
    assert model.correlation_score > 0.5
    assert fusion.is_confident(model, "on") is True
    # At least one ON edge became confident and returned a claim for the pipeline.
    assert last_claim is not None
    assert last_claim["entity_id"] == eid
    assert last_claim["phase"] == "a"
    assert 810 <= last_claim["estimated_w"] <= 850

    # Future transitions are immediately explained without waiting for a new edge.
    fusion.pop_state_notifications()
    fusion.ingest_state(2000.0, eid, "on", attrs)
    notifications = fusion.pop_state_notifications()
    assert notifications
    note = notifications[-1]
    assert note["active"] is True
    assert note["confident"] is True
    assert 810 <= note["estimated_w"] <= 850
    assert note["phase"] == "a"
    assert "ON" in note["explanation"]
    assert "Phase A" in note["explanation"]
    assert "%" in note["explanation"]
    estimate = fusion.current_estimate(eid)
    assert estimate is not None and estimate["estimated_w"] == pytest.approx(note["estimated_w"])


def test_light_brightness_linear_estimation():
    fusion = SensorFusion()
    eid = "light.kitchen"
    fusion.ingest_state(0.0, eid, "off", {"friendly_name": "Kitchen Light"})
    fusion.pop_state_notifications()
    cycles = [
        (100.0, 128, 40.0),
        (300.0, 255, 80.0),
        (500.0, 255, 80.0),
        (700.0, 128, 40.0),
    ]
    for i, (on_ts, brightness, watts) in enumerate(cycles):
        attrs_on = {"friendly_name": "Kitchen Light", "brightness": brightness}
        fusion.ingest_state(on_ts, eid, "on", attrs_on)
        fusion.observe_edge(edge(f"on{i}", on_ts + 1.0, "b", watts))
        fusion.ingest_state(
            on_ts + 120.0,
            eid,
            "off",
            {"friendly_name": "Kitchen Light", "brightness": brightness},
        )
        fusion.observe_edge(edge(f"off{i}", on_ts + 121.0, "b", -watts))

    model = fusion.get_model(eid)
    assert model is not None
    assert model.domain == "light"
    assert model.phase == "b"
    assert fusion.is_confident(model, "on") is True
    assert 70.0 <= model.brightness_slope_w <= 90.0
    assert model.state_watts_map["on"] == pytest.approx(80.0, rel=0.1)
    dim = fusion.estimate_for_state(eid, "on", brightness=128)
    full = fusion.estimate_for_state(eid, "on", brightness=255)
    assert dim is not None and full is not None
    assert dim["estimated_w"] == pytest.approx(40.0, abs=6.0)
    assert full["estimated_w"] == pytest.approx(80.0, abs=8.0)
    assert dim["estimated_w"] < full["estimated_w"]


def test_climate_hvac_action_and_numeric_thermal_kw_learning():
    # Climate entity: state stays "heat", hvac_action transitions idle <-> heating.
    fusion = SensorFusion()
    climate = "climate.heat_pump"
    fusion.ingest_state(0.0, climate, "heat", {"hvac_action": "idle", "friendly_name": "Heat Pump"})
    fusion.pop_state_notifications()
    for i in range(4):
        on_ts = 100.0 + i * 250.0
        fusion.ingest_state(on_ts, climate, "heat", {"hvac_action": "heating", "friendly_name": "Heat Pump"})
        fusion.observe_edge(edge(f"ch_on{i}", on_ts + 1.0, "c", 1400.0))
        off_ts = on_ts + 150.0
        fusion.ingest_state(off_ts, climate, "heat", {"hvac_action": "idle", "friendly_name": "Heat Pump"})
        fusion.observe_edge(edge(f"ch_off{i}", off_ts + 1.0, "c", -1400.0))
    model = fusion.get_model(climate)
    assert model is not None
    assert model.phase == "c"
    assert fusion.is_confident(model, "heating") is True
    assert model.state_watts_map["heating"] == pytest.approx(1400.0, rel=0.05)

    # Numeric thermal kW sensor (e.g. cu401b_s_compressor_power) is a direct indicator.
    numeric = "sensor.cu401b_s_compressor_power"
    fusion.ingest_state(0.0, numeric, "0", {"friendly_name": "CU401B Compressor Power"}, domain="sensor")
    fusion.pop_state_notifications()
    for i in range(4):
        on_ts = 2000.0 + i * 300.0
        fusion.ingest_state(on_ts, numeric, "8.0", {"unit_of_measurement": "kW"}, domain="sensor")
        fusion.observe_edge(edge(f"num_on{i}", on_ts + 1.0, "a", 1800.0))
        off_ts = on_ts + 180.0
        fusion.ingest_state(off_ts, numeric, "0", {"unit_of_measurement": "kW"}, domain="sensor")
        fusion.observe_edge(edge(f"num_off{i}", off_ts + 1.0, "a", -1800.0))
    num_model = fusion.get_model(numeric)
    assert num_model is not None
    assert num_model.sensor_kind == "numeric"
    assert num_model.phase == "a"
    assert fusion.is_confident(num_model, "on") is True
    assert num_model.state_watts_map["on"] == pytest.approx(1800.0, rel=0.05)
    assert num_model.correlation_score > 0.5

    # A plain ambient numeric sensor without thermal/compressor hints is ignored by
    # the direct learner and left to the contextual cue bus.
    amb = "sensor.room_temperature"
    fusion.ingest_state(3000.0, amb, "20.0", {"unit_of_measurement": "°C"}, domain="sensor")
    fusion.ingest_state(3100.0, amb, "25.0", {"unit_of_measurement": "°C"}, domain="sensor")
    assert fusion.get_model(amb) is None


def test_contextual_cues_water_humidity_air_quality_and_expiry():
    fusion = SensorFusion(CueBusConfig())
    # Water flow: emits on rising edge, not while continuing, re-emits after a new rise.
    fusion.ingest_state(0.0, "sensor.kitchen_water_flow", "0", {"unit_of_measurement": "L/min", "friendly_name": "Kitchen Water Flow"})
    cues = fusion.ingest_state(
        5.0, "sensor.kitchen_water_flow", "12", {"unit_of_measurement": "L/min", "friendly_name": "Kitchen Water Flow"}
    )
    assert len(cues) == 1 and cues[0].cue_type == "water_flow"
    assert cues[0].area == "kitchen"
    assert cues[0].ttl_s == pytest.approx(300.0)
    assert cues[0].magnitude == pytest.approx(12.0)
    # Continuing flow does not emit again.
    assert fusion.ingest_state(10.0, "sensor.kitchen_water_flow", "12", {"unit_of_measurement": "L/min"}) == []
    fusion.ingest_state(15.0, "sensor.kitchen_water_flow", "0", {"unit_of_measurement": "L/min"})
    cues2 = fusion.ingest_state(
        25.0, "sensor.kitchen_water_flow", "6", {"unit_of_measurement": "L/min", "friendly_name": "Kitchen Water Flow"}
    )
    assert len(cues2) == 1 and cues2[0].cue_type == "water_flow"

    # Humidity rate-of-rise > 3% in 5 min.
    fusion.ingest_state(100.0, "sensor.bathroom_humidity", "45", {"unit_of_measurement": "%", "device_class": "humidity", "friendly_name": "Bathroom Humidity"})
    hum_cues = fusion.ingest_state(
        400.0, "sensor.bathroom_humidity", "49.5", {"unit_of_measurement": "%", "device_class": "humidity", "friendly_name": "Bathroom Humidity"}
    )
    assert any(c.cue_type == "humidity_rise" for c in hum_cues)
    hum = next(c for c in hum_cues if c.cue_type == "humidity_rise")
    assert hum.magnitude == pytest.approx(4.5)
    assert hum.area == "bathroom"

    # PM2.5 air-quality spike.
    fusion.ingest_state(500.0, "sensor.kitchen_pm25", "10", {"unit_of_measurement": "µg/m³", "device_class": "pm25", "friendly_name": "Kitchen PM2.5"})
    aq_cues = fusion.ingest_state(
        560.0, "sensor.kitchen_pm25", "28", {"unit_of_measurement": "µg/m³", "device_class": "pm25", "friendly_name": "Kitchen PM2.5"}
    )
    assert any(c.cue_type == "air_quality_spike" for c in aq_cues)
    aq = next(c for c in aq_cues if c.cue_type == "air_quality_spike")
    assert aq.area == "kitchen"
    assert aq.magnitude == pytest.approx(18.0)

    # CO2 rapid rise in ppm.
    fusion.ingest_state(600.0, "sensor.kitchen_co2", "600", {"unit_of_measurement": "ppm", "device_class": "carbon_dioxide"})
    co2_cues = fusion.ingest_state(
        660.0, "sensor.kitchen_co2", "820", {"unit_of_measurement": "ppm", "device_class": "carbon_dioxide"}
    )
    assert any(c.cue_type == "air_quality_spike" and c.area == "kitchen" for c in co2_cues)

    # Active cues expire by TTL.
    active_now = fusion.active_cues(560.0)
    assert any(c.cue_type == "air_quality_spike" for c in active_now)
    assert fusion.active_cues(5000.0) == []


def test_outdoor_temperature_emits_heating_and_cooling_demand_cues():
    fusion = SensorFusion()
    attrs = {
        "unit_of_measurement": "°C",
        "device_class": "temperature",
        "friendly_name": "Outdoor Temperature",
    }
    cold = fusion.ingest_state(
        100.0, "sensor.outdoor_temperature", "4.0", attrs, domain="sensor"
    )
    assert any(c.cue_type == "outdoor_cold" and c.magnitude == 4.0 for c in cold)
    assert not any(c.cue_type == "temp_rise" for c in cold)

    hot = fusion.ingest_state(
        500.0, "sensor.outdoor_temperature", "28.0", attrs, domain="sensor"
    )
    assert any(c.cue_type == "outdoor_hot" and c.magnitude == 28.0 for c in hot)
    assert any(c.cue_type == "outdoor_cold" for c in fusion.active_cues(500.0))


def test_specialized_side_channel_cues_and_occupancy_modes():
    fusion = SensorFusion()
    midday = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc).timestamp()

    cues = fusion.ingest_state(
        midday, "binary_sensor.vibration", "on", {"device_class": "vibration", "friendly_name": "Washer Vibration"}
    )
    assert any(c.cue_type == "vibration" for c in cues)

    cues = fusion.ingest_state(
        midday + 1, "binary_sensor.oven_door", "on", {"device_class": "door", "friendly_name": "Kitchen Oven Door"}
    )
    assert any(c.cue_type == "contact_open" for c in cues)

    fusion.ingest_state(
        midday + 2, "device_tracker.media_tv", "not_home"
    )
    cues = fusion.ingest_state(midday + 3, "device_tracker.media_tv", "home")
    assert any(c.cue_type == "network_active" for c in cues)

    fusion.ingest_state(
        midday + 10, "sensor.kitchen_sound", "45", {"unit_of_measurement": "dB", "device_class": "sound_pressure"}
    )
    cues = fusion.ingest_state(
        midday + 20, "sensor.kitchen_sound", "62", {"unit_of_measurement": "dB", "device_class": "sound_pressure"}
    )
    assert any(c.cue_type == "acoustic_spike" for c in cues)

    # Occupancy: zone.home count + person state -> home/night vs away.
    fusion.ingest_state(midday + 100, "zone.home", "1", {})
    assert fusion.occupancy_mode in ("home", "night")
    fusion.ingest_state(midday + 101, "zone.home", "0", {})
    assert fusion.occupancy_mode == "away"
    fusion.ingest_state(midday + 102, "person.alice", "home", {})
    assert fusion.occupancy_mode in ("home", "night")
    fusion.ingest_state(midday + 103, "zone.home", "0", {})
    assert fusion.occupancy_mode in ("home", "night")
    fusion.ingest_state(midday + 104, "person.alice", "not_home", {})
    assert fusion.occupancy_mode == "away"

    # Motion keeps the house occupied for the configured timeout after motion stops.
    fusion.ingest_state(midday + 200, "binary_sensor.hall_motion", "on", {"device_class": "motion"})
    assert fusion.occupancy_mode in ("home", "night")
    fusion.ingest_state(midday + 201, "binary_sensor.hall_motion", "off", {"device_class": "motion"})
    fusion.active_cues(midday + 201 + 1000)
    assert fusion.occupancy_mode == "away"
