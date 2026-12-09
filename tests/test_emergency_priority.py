"""
tests/test_emergency_priority.py
────────────────────────────────
Unit tests for Emergency Vehicle Prioritization (EVP) & Green Corridor engine.
"""

import pytest
from src.emergency_priority import (
    EMERGENCY_PRESETS,
    EMERGENCY_VEHICLE_TYPES,
    build_node_registry,
    compute_priority_route,
    simulate_emergency_step,
    get_preset_mission,
)
from src.gemini_copilot import generate_emergency_corridor_directive


def test_build_node_registry_contains_junctions_and_hospitals():
    reg = build_node_registry()
    assert len(reg) >= 23
    assert "cbe_07" in reg  # Ukkadam
    assert "hosp_kmch" in reg
    assert "hosp_psg" in reg
    assert "fire_hq" in reg


def test_compute_priority_route_saves_time():
    plan = compute_priority_route(
        origin_id="cbe_07",
        destination_id="hosp_kmch",
        vehicle_type="108_ambulance",
    )
    assert plan["path_ids"][0] == "cbe_07"
    assert plan["path_ids"][-1] == "hosp_kmch"
    assert plan["total_distance_km"] > 5.0
    assert plan["green_corridor_eta_min"] < plan["baseline_eta_min"]
    assert plan["time_saved_min"] > 0.5
    assert plan["signals_preempted_count"] >= 1


def test_compute_priority_route_invalid_node_raises():
    with pytest.raises(ValueError):
        compute_priority_route("nonexistent_origin", "hosp_kmch")
    with pytest.raises(ValueError):
        compute_priority_route("cbe_07", "nonexistent_dest")


def test_simulate_emergency_step_signal_states_and_arrival():
    mid = simulate_emergency_step(
        origin_id="cbe_07",
        destination_id="hosp_kmch",
        vehicle_type="organ_escort",
        vehicle_id="TN-38-EVP-01",
        progress=0.35,
    )
    states = {n["signal_state"] for n in mid["route_nodes"]}
    assert "CLEARED" in states
    assert "GREEN_LOCKED" in states
    assert mid["arrived"] is False
    assert 0.0 < mid["remaining_eta_min"] < mid["green_corridor_eta_min"]

    end = simulate_emergency_step(
        origin_id="cbe_07",
        destination_id="hosp_kmch",
        vehicle_type="organ_escort",
        vehicle_id="TN-38-EVP-01",
        progress=1.0,
    )
    assert end["arrived"] is True
    assert end["remaining_eta_min"] == 0.0
    assert all(n["signal_state"] == "CLEARED" for n in end["route_nodes"])


def test_all_presets_valid():
    for key in EMERGENCY_PRESETS:
        state = get_preset_mission(key, progress=0.25)
        assert state["preset_key"] == key
        assert len(state["route_nodes"]) >= 2
        assert state["vehicle_type"] in EMERGENCY_VEHICLE_TYPES


def test_gemini_emergency_corridor_directive():
    mission = get_preset_mission("amb_ukkadam_kmch", progress=0.25)
    directive = generate_emergency_corridor_directive(mission, api_key="")
    assert isinstance(directive, str)
    assert "GREEN_LOCKED" in directive
    assert "தமிழ்" in directive or "Tamil" in directive
