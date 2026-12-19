import json

from custom_components.powerspy.engine import (
    PowerEdge,
    ReconcilerConfig,
    SubmeterReconciler,
)


def make_edge(edge_id="e1", ts=100.0, phase="a", delta=500.0):
    return PowerEdge(
        id=edge_id,
        ts=ts,
        phase=phase,
        delta_w=delta,
        pre_w=100.0,
        post_w=100.0 + delta,
    )


def test_auto_phase_discovery_from_phase_deltas():
    rec = SubmeterReconciler()
    # Initial readings.
    rec.ingest_submeter(0.0, "sensor.dishwasher", 240.0)
    rec.ingest_submeter(0.0, "sensor.ac", 0.0)
    # Dishwasher turns on/off twice with matching phase A edges (jittered timestamps).
    rec.observe_phase_delta(100.85, "a", 500.0)
    rec.ingest_submeter(100.0, "sensor.dishwasher", 740.0)
    rec.observe_phase_delta(300.15, "a", -520.0)
    rec.ingest_submeter(300.0, "sensor.dishwasher", 220.0)
    rec.ingest_submeter(500.0, "sensor.dishwasher", 1100.0)
    rec.observe_phase_delta(505.0, "a", 880.0)

    state = rec.submeter_state("sensor.dishwasher")
    assert state is not None
    assert state.phase == "a"
    assert state.phase_confidence > 0.4
    assert state.phase_scores["a"] > 2.0

    # AC on phase B must map to B, not A.
    rec.ingest_submeter(700.0, "sensor.ac", 1200.0)
    rec.observe_phase_delta(702.0, "b", 1200.0)
    rec.ingest_submeter(900.0, "sensor.ac", 0.0)
    rec.observe_phase_delta(895.0, "b", -1200.0)
    ac_state = rec.submeter_state("sensor.ac")
    assert ac_state.phase == "b"
    assert ac_state.phase_scores["b"] > ac_state.phase_scores.get("a", 0.0)
    phase_map = rec.phase_map()
    assert phase_map["sensor.ac"]["phase"] == "b"


def test_jitter_tolerant_edge_attribution_both_directions():
    rec = SubmeterReconciler()
    rec.ingest_submeter(0.0, "sensor.plug", 100.0)

    # Sub-meter lags behind the main edge by 20 s: edge emitted first.
    edge = make_edge("e1", ts=100.0, delta=500.0)
    assert rec.attribute_edge(edge) is False
    assert edge.attribution == "unexplained"
    reattributed = rec.ingest_submeter(120.0, "sensor.plug", 600.0)
    assert len(reattributed) == 1
    assert reattributed[0].id == "e1"
    assert edge.attribution == "submeter:sensor.plug"
    assert edge.matched_submeters == ["sensor.plug"]
    assert rec.pending_edge_ids() == []

    # Sub-meter change already present (leads the edge by 10 s): match immediately.
    rec.ingest_submeter(300.0, "sensor.plug", 200.0)
    edge2 = make_edge("e2", ts=310.0, delta=-400.0)
    assert rec.attribute_edge(edge2) is True
    assert edge2.attribution == "submeter:sensor.plug"

    # Amount mismatch is not attributed.
    edge3 = make_edge("e3", ts=500.0, delta=900.0)
    assert rec.attribute_edge(edge3) is False
    assert edge3.attribution == "unexplained"


def test_multiple_submeters_can_jointly_explain_one_edge():
    rec = SubmeterReconciler()
    rec.ingest_submeter(0.0, "sensor.left", 100.0)
    rec.ingest_submeter(0.0, "sensor.right", 100.0)
    edge = make_edge("e1", ts=100.0, delta=1000.0)
    assert rec.attribute_edge(edge) is False
    rec.ingest_submeter(104.0, "sensor.left", 700.0)  # +600
    reattributed = rec.ingest_submeter(110.0, "sensor.right", 500.0)  # +400
    assert len(reattributed) == 1
    assert set(edge.matched_submeters) == {"sensor.left", "sensor.right"}
    assert edge.attribution.startswith("submeter:")


def test_residual_power_damps_staggered_polling_spike():
    rec = SubmeterReconciler(
        ReconcilerConfig(residual_hold_s=25.0, reconcile_after_s=25.0)
    )
    rec.update_aggregate(0.0, "total", 1000.0)
    rec.ingest_submeter(0.0, "sensor.plug", 300.0)
    assert rec.residual_power("total", now_ts=0.0) == 700.0

    # Aggregate rises first at t=5 (true +500 W). Sub-meter still reports 300.
    # Raw residual would be 1200, but damping holds the stable 700 during the
    # jitter window.
    rec.update_aggregate(5.0, "total", 1500.0)
    assert rec.residual_power("total", now_ts=5.0) == 700.0
    # Sub-meter catches up 15 s later: residual returns to the true 700 W.
    rec.ingest_submeter(20.0, "sensor.plug", 800.0)
    assert rec.residual_power("total", now_ts=20.0) == 700.0
    # No lingering hold.
    assert abs(rec.residual_power("total", now_ts=21.0) - 700.0) < 1e-6

    # Genuine unexplained change is accepted immediately via accept_residual_change.
    rec.update_aggregate(30.0, "total", 2100.0)
    assert rec.residual_power("total", now_ts=30.0) == 700.0  # held initially
    rec.accept_residual_change("total", now_ts=30.0)
    assert rec.residual_power("total", now_ts=30.0) == 1300.0
    assert rec.residual_power("total", now_ts=31.0) == 1300.0


def test_residual_power_hold_expires_and_phase_subtraction():
    rec = SubmeterReconciler(ReconcilerConfig(residual_hold_s=10.0))
    rec.update_aggregate(0.0, "a", 1000.0)
    rec.update_aggregate(0.0, "b", 500.0)
    rec.update_aggregate(0.0, "total", 1500.0)
    rec.ingest_submeter(0.0, "sensor.a_load", 200.0)
    rec.ingest_submeter(100.0, "sensor.a_load", 250.0)
    rec.ingest_submeter(100.5, "sensor.a_load", 200.0)
    rec.observe_phase_delta(100.0, "a", 50.0)
    rec.observe_phase_delta(100.5, "a", -50.0)
    state = rec.submeter_state("sensor.a_load")
    assert state.phase == "a"
    assert rec.submetered_power("a") == 200.0
    assert rec.submetered_power(None) == 200.0
    assert rec.residual_power("a", now_ts=0.0) == 800.0
    assert rec.residual_power("b", now_ts=0.0) == 500.0
    assert rec.residual_power("total", now_ts=0.0) == 1300.0

    # A long-lived genuine change is accepted once the hold window expires.
    rec.update_aggregate(200.0, "a", 1400.0)
    assert rec.residual_power("a", now_ts=200.0) == 800.0
    rec.accept_residual_change("a", now_ts=200.0)
    assert rec.residual_power("a", now_ts=200.0) == 1200.0


def test_reconciler_persistence_roundtrip():
    rec = SubmeterReconciler()
    rec.ingest_submeter(0.0, "sensor.plug", 100.0)
    rec.ingest_submeter(50.0, "sensor.plug", 600.0)
    rec.observe_phase_delta(52.0, "b", 500.0)
    rec.update_aggregate(0.0, "total", 2000.0)
    rec.residual_power("total", now_ts=0.0)
    data = json.loads(json.dumps(rec.to_dict()))
    restored = SubmeterReconciler.from_dict(data)
    assert restored.phase_map() == rec.phase_map()
    assert restored.submetered_power() == 600.0
    assert restored.latest_aggregate("total") == 2000.0
    assert restored.residual_power("total", now_ts=0.0) == 1400.0
