import math

import pytest

from custom_components.powerspy.engine.electrical import (
    ElectricalNormalizer,
    compute_reactive_pf,
    convert_current,
    convert_power,
    convert_voltage,
    derive_net_load_w,
)


def test_three_phase_apparent_reactive_pf_math():
    normalizer = ElectricalNormalizer("3_phase")
    readings = normalizer.normalize_bundle(
        1000.0,
        {
            "a": {"active_w": 2000, "current_a": 10, "voltage_v": 230},
            "b": {"active_w": 1000, "current_a": 5, "voltage_v": 230},
            "c": {"active_w": 500, "current_a": 2.5, "voltage_v": 230},
        },
    )
    assert set(readings) == {"a", "b", "c"}
    ra = readings["a"]
    assert ra.active_w == 2000
    assert ra.current_a == 10
    assert ra.voltage_v == 230
    apparent = 230 * 10
    expected_q = math.sqrt(apparent**2 - 2000**2)
    assert ra.reactive_var == pytest.approx(expected_q, rel=1e-6)
    assert ra.power_factor == pytest.approx(2000 / apparent, rel=1e-6)
    assert readings["b"].power_factor == pytest.approx(1000 / 1150, rel=1e-6)
    expected_qc = math.sqrt(575.0**2 - 500.0**2)
    assert readings["c"].reactive_var == pytest.approx(expected_qc, rel=1e-6)
    assert readings["c"].power_factor == pytest.approx(500.0 / 575.0, rel=1e-6)


def test_single_phase_fallback_without_vi():
    normalizer = ElectricalNormalizer("single_phase")
    reading = normalizer.normalize_reading(10.0, "total", active_w=500.0)
    assert reading.phase == "total"
    assert reading.active_w == 500.0
    assert reading.current_a is None
    assert reading.voltage_v is None
    assert reading.reactive_var is None
    assert reading.power_factor is None

    # Explicit reactive power and explicit power factor both derive the other.
    q, pf = compute_reactive_pf(500.0, reactive_var=300.0)
    assert q == pytest.approx(300.0)
    assert pf == pytest.approx(500.0 / math.hypot(500.0, 300.0))

    q2, pf2 = compute_reactive_pf(800.0, power_factor=0.8)
    assert q2 == pytest.approx(600.0)
    assert pf2 == pytest.approx(0.8)


def test_net_load_derivation_and_units():
    assert derive_net_load_w(
        grid_import_w=1500,
        grid_export_w=200,
        solar_w=800,
        battery_discharge_w=300,
        battery_charge_w=100,
    ) == pytest.approx(2300.0)

    normalizer = ElectricalNormalizer("net_load")
    reading = normalizer.normalize_net_load(
        5.0,
        grid_import_w=1.5,
        grid_export_w=0.2,
        solar_w=0.8,
        battery_discharge_w=0.3,
        battery_charge_w=0.1,
        power_unit="kW",
    )
    assert reading is not None
    assert reading.active_w == pytest.approx(2300.0)
    assert reading.phase == "total"

    bundle = normalizer.normalize_bundle(
        6.0,
        {
            "grid_import": 2000,
            "grid_export": 500,
            "solar": 1000,
            "battery_discharge": 0,
            "battery_charge": 0,
        },
        source="net_load",
    )
    assert bundle["total"].active_w == pytest.approx(2500.0)


def test_unit_conversions_and_invalid_spike_rejection():
    assert convert_power(1.5, "kW") == pytest.approx(1500.0)
    assert convert_power(2000, "mW") == pytest.approx(2.0)
    assert convert_power(0.5, "MW") == pytest.approx(500_000.0)
    assert convert_power(2.0, "MW") is None  # beyond safe range limit
    assert convert_power("nan", "W") is None
    assert convert_power("inf", "W") is None
    assert convert_power("not-a-number", "W") is None
    assert convert_power(10_000_000, "W") is None  # absurd out-of-range spike
    assert convert_current(500, "mA") == pytest.approx(0.5)
    assert convert_current(-1, "A") is None
    assert convert_voltage(230, "V") == pytest.approx(230.0)
    assert convert_voltage(0.23, "kV") == pytest.approx(230.0)
    assert convert_voltage(-230, "V") is None

    normalizer = ElectricalNormalizer()
    assert normalizer.normalize_reading(1.0, "total", active_w=float("nan")) is None
    assert normalizer.normalize_reading(1.0, "total", active_w="unknown") is None
    assert normalizer.normalize_reading(1.0, "total", active_w=10**9) is None
    # Negative net active power is preserved (solar feed-in).
    neg = normalizer.normalize_reading(2.0, "total", active_w=-300.0)
    assert neg is not None and neg.active_w == -300.0


def test_reactive_clamped_when_active_exceeds_apparent():
    q, pf = compute_reactive_pf(5000.0, current_a=1.0, voltage_v=230.0)
    assert q == pytest.approx(0.0)
    assert pf == pytest.approx(1.0)
