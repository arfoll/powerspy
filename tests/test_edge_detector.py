import math

import pytest

from custom_components.powerspy.engine.edge_detector import EdgeDetector, EdgeDetectorConfig


def feed(detector, phase, start_ts, values, step_s=5.0, q_fn=None):
    edges = []
    t = start_ts
    for value in values:
        w = value[0] if isinstance(value, tuple) else value
        q = value[1] if isinstance(value, tuple) and len(value) > 1 else (q_fn(w) if q_fn else None)
        edges.extend(detector.add_sample(phase, t, w, reactive_var=q))
        t += step_s
    return edges, t


def test_clean_steps_on_and_off_with_reactive_pf():
    cfg = EdgeDetectorConfig(min_step_w=25, settling_window_s=18)
    detector = EdgeDetector(cfg)
    # 20 s baseline at 100 W / 20 var
    edges, t = feed(detector, "a", 0.0, [(100.0, 20.0)] * 5)
    assert edges == []
    # step to 800 W / 100 var for 25 s
    edges2, t = feed(detector, "a", 25.0, [(800.0, 100.0)] * 6)
    assert len(edges2) == 1
    on = edges2[0]
    assert on.phase == "a"
    assert on.ts == 25.0
    assert on.pre_w == 100.0
    assert on.post_w == 800.0
    assert on.delta_w == 700.0
    assert on.delta_var == 80.0
    assert on.pf == pytest.approx(math.cos(math.atan2(80.0, 700.0)))
    assert on.attribution == "unexplained"
    # Return to 100 W
    edges3, t = feed(detector, "a", t, [(100.0, 20.0)] * 7)
    assert len(edges3) == 1
    off = edges3[0]
    assert off.delta_w == -700.0
    assert off.pre_w == 800.0
    assert off.post_w == 100.0
    assert off.pf is not None and 0.9 < off.pf <= 1.0


def test_noisy_baseline_does_not_emit_false_edges():
    detector = EdgeDetector(EdgeDetectorConfig(min_step_w=25, settling_window_s=18))
    pattern = [100, 104, 97, 102, 99, 101, 96, 103, 98, 100, 105, 95, 100, 102, 98, 101]
    edges, t = feed(detector, "total", 0.0, pattern * 3, step_s=5.0)
    assert edges == []
    # Real 400 W step is still detected.
    edges2, t = feed(detector, "total", t, [500.0] * 7, step_s=5.0)
    assert len(edges2) == 1
    assert edges2[0].delta_w > 350


def test_motor_inrush_captured_as_single_edge():
    detector = EdgeDetector(
        EdgeDetectorConfig(min_step_w=25, settling_window_s=18, max_settling_s=60)
    )
    edges, t = feed(detector, "total", 0.0, [50.0] * 5, step_s=5.0)
    assert edges == []
    # Inrush spike to 1500 W, settle to 900 W steady (delta 850 W).
    values = [900.0, 1500.0, 1150.0, 930.0, 900.0, 900.0, 900.0, 900.0]
    edges2, t = feed(detector, "total", 25.0, values, step_s=5.0)
    assert len(edges2) == 1
    edge = edges2[0]
    assert edge.ts == 25.0
    assert edge.delta_w == 850.0
    assert edge.post_w == 900.0
    assert edge.inrush_ratio > 1.5


def test_slow_heat_pump_ramp_is_one_edge_with_rise_time():
    detector = EdgeDetector(
        EdgeDetectorConfig(min_step_w=25, settling_window_s=18, max_settling_s=90)
    )
    edges, t = feed(detector, "b", 0.0, [100.0] * 6, step_s=5.0)
    assert edges == []
    # Ramp 100 -> 1300 over 25 s, then hold.
    ramp = [250, 400, 550, 700, 850, 1000, 1150, 1300]
    values = ramp + [1300.0] * 8
    edges2, t = feed(detector, "b", 30.0, values, step_s=5.0)
    assert len(edges2) == 1
    edge = edges2[0]
    assert edge.ts == 30.0
    assert edge.delta_w == 1200.0
    assert edge.post_w == 1300.0
    assert 5.0 <= edge.rise_time_s <= 60.0


def test_closely_spaced_events_emit_separate_edges_and_tick_finalizes():
    detector = EdgeDetector(EdgeDetectorConfig(min_step_w=25, settling_window_s=18))
    edges, t = feed(detector, "total", 0.0, [100.0] * 5, step_s=5.0)
    assert edges == []
    # Two steps 40 s apart.
    values = [400.0] * 8 + [1000.0] * 8
    edges2, t = feed(detector, "total", 25.0, values, step_s=5.0)
    assert len(edges2) == 2
    assert edges2[0].delta_w == 300.0
    assert edges2[0].ts == 25.0
    assert edges2[1].delta_w == 600.0
    assert edges2[1].ts == 65.0

    # Tick finalizes a stale pending candidate without a new sample.
    detector2 = EdgeDetector(EdgeDetectorConfig(min_step_w=25, settling_window_s=18))
    feed(detector2, "total", 0.0, [100.0] * 5, step_s=5.0)
    assert detector2.add_sample("total", 25.0, 600.0) == []
    assert detector2.add_sample("total", 30.0, 600.0) == []
    emitted = detector2.tick(50.0)
    assert len(emitted) == 1
    assert emitted[0].delta_w == 500.0
    assert emitted[0].detected_ts == 50.0


def test_spike_that_returns_to_baseline_is_not_emitted():
    detector = EdgeDetector(EdgeDetectorConfig(min_step_w=25, settling_window_s=18))
    feed(detector, "total", 0.0, [100.0] * 5, step_s=5.0)
    edges = []
    # one noisy spike sample then back to baseline for > settle window
    edges.extend(detector.add_sample("total", 25.0, 900.0))
    for idx in range(7):
        edges.extend(detector.add_sample("total", 30.0 + idx * 5.0, 100.0))
    assert edges == []
    assert detector.baseline_w("total") == 100.0
