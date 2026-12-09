"""
src/emergency_priority.py
─────────────────────────
Emergency Vehicle Prioritization (EVP) & Green Corridor Engine
for Coimbatore Smart City Traffic Command & Control Centre (ICCC).

Capabilities:
- Coimbatore emergency hub & hospital network graph (17 ITMS junctions + major hospitals/fire HQ).
- Real-time congestion-aware Dijkstra routing using live sensor speeds.
- Signal preemption state machine (CLEARED -> GREEN_LOCKED -> PRE_FLUSH -> QUEUED).
- Baseline Congested ETA vs. Preempted Green Corridor ETA & Time-Saved calculations.
- Active vehicle GPS interpolation along corridor polyline for 5-second live tracking.
"""

import heapq
import math
from typing import Dict, Any, List, Optional, Tuple

from src.live_stream import COIMBATORE_BASE_JUNCTIONS


# ── Vehicle Types & Priority Tiers ─────────────────────────────────
EMERGENCY_VEHICLE_TYPES: Dict[str, Dict[str, Any]] = {
    "108_ambulance": {
        "label": "108 Critical Ambulance",
        "icon": "🚑",
        "priority_tier": 1,
        "code": "EVP-AMB",
        "green_lead_nodes": 2,
        "corridor_speed_boost": 1.45,
        "min_corridor_speed_kmh": 54.0,
        "signal_hold_sec": 45,
        "badge_color": "#EF4444",
    },
    "organ_escort": {
        "label": "Organ Transplant Green Corridor",
        "icon": "🚨",
        "priority_tier": 0,
        "code": "EVP-ORG",
        "green_lead_nodes": 4,
        "corridor_speed_boost": 1.65,
        "min_corridor_speed_kmh": 62.0,
        "signal_hold_sec": 60,
        "badge_color": "#00D4FF",
    },
    "fire_tender": {
        "label": "TN Fire & Rescue Tender",
        "icon": "🚒",
        "priority_tier": 1,
        "code": "EVP-FIR",
        "green_lead_nodes": 2,
        "corridor_speed_boost": 1.35,
        "min_corridor_speed_kmh": 48.0,
        "signal_hold_sec": 50,
        "badge_color": "#F97316",
    },
    "police_interceptor": {
        "label": "Traffic Police Rapid Response",
        "icon": "🚓",
        "priority_tier": 2,
        "code": "EVP-POL",
        "green_lead_nodes": 1,
        "corridor_speed_boost": 1.40,
        "min_corridor_speed_kmh": 52.0,
        "signal_hold_sec": 30,
        "badge_color": "#38BDF8",
    },
}


# ── Coimbatore Emergency Facilities (Hospitals & Fire Stations) ────
EMERGENCY_HUBS: List[Dict[str, Any]] = [
    {"id": "hosp_kmch", "name": "KMCH Hospital (Avinashi Rd)", "lat": 11.0398, "lon": 77.0412, "base_spd": 42, "kind": "Hospital"},
    {"id": "hosp_psg", "name": "PSG Hospitals (Peelamedu)", "lat": 11.0246, "lon": 77.0028, "base_spd": 34, "kind": "Hospital"},
    {"id": "hosp_cmch", "name": "Coimbatore Medical College (CMCH)", "lat": 10.9965, "lon": 76.9704, "base_spd": 28, "kind": "Hospital"},
    {"id": "hosp_gknm", "name": "GKNM Hospital (PN Palayam)", "lat": 11.0124, "lon": 76.9772, "base_spd": 32, "kind": "Hospital"},
    {"id": "hosp_kg", "name": "KG Hospital (Arts College Rd)", "lat": 11.0024, "lon": 76.9690, "base_spd": 27, "kind": "Hospital"},
    {"id": "hosp_ramakrishna", "name": "Sri Ramakrishna Hospital (Sidhapudur)", "lat": 11.0226, "lon": 76.9762, "base_spd": 31, "kind": "Hospital"},
    {"id": "hosp_royalcare", "name": "Royal Care Hospital (Neelambur)", "lat": 11.0580, "lon": 77.0815, "base_spd": 48, "kind": "Hospital"},
    {"id": "fire_hq", "name": "Coimbatore Fire & Rescue HQ", "lat": 10.9990, "lon": 76.9675, "base_spd": 30, "kind": "Fire Station"},
]


# ── Road Graph Adjacency (Realistic Coimbatore Arterial Network) ───
CORRIDOR_EDGES: List[Tuple[str, str]] = [
    # Avinashi Rd spine
    ("cbe_05", "cbe_01"), ("cbe_01", "hosp_gknm"), ("hosp_gknm", "cbe_01"),
    ("cbe_01", "hosp_psg"), ("hosp_psg", "cbe_02"), ("cbe_02", "cbe_03"),
    ("cbe_03", "hosp_kmch"), ("cbe_03", "cbe_04"), ("cbe_04", "hosp_kmch"),
    ("cbe_04", "hosp_royalcare"),
    # Sidhapudur / Gandhipuram connectors
    ("cbe_05", "hosp_ramakrishna"), ("hosp_ramakrishna", "cbe_01"),
    ("hosp_ramakrishna", "cbe_10"), ("hosp_ramakrishna", "hosp_gknm"),
    # Trichy Rd spine
    ("cbe_07", "hosp_cmch"), ("hosp_cmch", "cbe_17"), ("hosp_cmch", "cbe_08"),
    ("cbe_08", "cbe_09"), ("cbe_09", "cbe_02"), ("cbe_08", "cbe_01"),
    # City core & Race Course
    ("cbe_07", "hosp_kg"), ("hosp_kg", "fire_hq"), ("fire_hq", "cbe_17"),
    ("hosp_kg", "cbe_17"), ("cbe_17", "hosp_gknm"), ("cbe_17", "cbe_05"),
    ("cbe_05", "cbe_06"), ("cbe_06", "cbe_14"), ("cbe_14", "cbe_07"),
    ("cbe_14", "hosp_kg"),
    # Sathy Rd spine
    ("cbe_05", "cbe_10"), ("cbe_10", "cbe_11"), ("cbe_10", "cbe_01"),
    ("cbe_11", "cbe_03"), ("cbe_11", "hosp_royalcare"),
    # MTP Rd spine
    ("cbe_06", "cbe_12"), ("cbe_12", "cbe_13"), ("cbe_12", "cbe_14"),
    ("cbe_13", "cbe_11"),
    # South corridors (Pollachi & Palakkad)
    ("cbe_15", "cbe_07"), ("cbe_16", "cbe_07"), ("cbe_15", "cbe_16"),
]


# ── Pre-configured Coimbatore Emergency Presets ────────────────────
EMERGENCY_PRESETS: Dict[str, Dict[str, Any]] = {
    "amb_ukkadam_kmch": {
        "label": "108 Trauma Ambulance: Ukkadam → KMCH Hospital",
        "vehicle_id": "TN-38-G-1084",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_07",
        "destination_id": "hosp_kmch",
        "dispatch_reason": "Critical RTA trauma transfer — requires Avinashi Rd elevated green wave",
    },
    "amb_singanallur_psg": {
        "label": "108 Cardiac Ambulance: Singanallur → PSG Hospitals",
        "vehicle_id": "TN-38-G-1092",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_09",
        "destination_id": "hosp_psg",
        "dispatch_reason": "STEMI cardiac patient — Hope College / Peelamedu priority clearance",
    },
    "amb_thudiyalur_gknm": {
        "label": "108 Neonatal Ambulance: Thudiyalur → GKNM Hospital",
        "vehicle_id": "TN-38-G-1105",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_13",
        "destination_id": "hosp_gknm",
        "dispatch_reason": "NICU ventilator ambulance — MTP Rd & Saibaba Colony green corridor",
    },
    "amb_itpark_kg": {
        "label": "108 Stroke Ambulance: Saravanampatti → KG Hospital",
        "vehicle_id": "TN-38-G-1118",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_11",
        "destination_id": "hosp_kg",
        "dispatch_reason": "Acute ischemic stroke golden-hour transfer via Sathy Rd",
    },
    "amb_sundarapuram_cmch": {
        "label": "108 Critical Ambulance: Sundarapuram → CMCH",
        "vehicle_id": "TN-38-G-1129",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_15",
        "destination_id": "hosp_cmch",
        "dispatch_reason": "Polytrauma emergency — Pollachi Rd & Ukkadam Flyover priority",
    },
    "organ_airport_gknm": {
        "label": "Organ Transplant Corridor: Airport Jn → GKNM Hospital",
        "vehicle_id": "TN-38-EVP-01",
        "vehicle_type": "organ_escort",
        "origin_id": "cbe_04",
        "destination_id": "hosp_gknm",
        "dispatch_reason": "Zero-stop organ transport escort via Avinashi Rd express corridor",
    },
    "fire_hq_itpark": {
        "label": "Fire Tender: Fire HQ → Saravanampatti IT Hub",
        "vehicle_id": "TN-38-FR-207",
        "vehicle_type": "fire_tender",
        "origin_id": "fire_hq",
        "destination_id": "cbe_11",
        "dispatch_reason": "Commercial electrical fire alarm — Sathy Rd signal flush required",
    },
}


# ── Concurrent Live Medical Emergency Ambulance Fleet ──────────────
MEDICAL_AMBULANCE_FLEET: List[Dict[str, Any]] = [
    {
        "unit_key": "med_01",
        "vehicle_id": "108-AMB-01 (TN-38-G-1084)",
        "case_type": "Trauma ICU",
        "patient_priority": "P1 - CRITICAL",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_07",
        "destination_id": "hosp_kmch",
        "route_color": "#00D4FF",
        "phase_offset": 0.18,
        "step_rate": 0.065,
    },
    {
        "unit_key": "med_02",
        "vehicle_id": "108-AMB-02 (TN-38-G-1092)",
        "case_type": "Cardiac STEMI",
        "patient_priority": "P0 - STAT",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_09",
        "destination_id": "hosp_psg",
        "route_color": "#10B981",
        "phase_offset": 0.42,
        "step_rate": 0.075,
    },
    {
        "unit_key": "med_03",
        "vehicle_id": "108-AMB-03 (TN-38-G-1105)",
        "case_type": "Neonatal NICU",
        "patient_priority": "P1 - CRITICAL",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_13",
        "destination_id": "hosp_gknm",
        "route_color": "#F59E0B",
        "phase_offset": 0.10,
        "step_rate": 0.055,
    },
    {
        "unit_key": "med_04",
        "vehicle_id": "108-AMB-04 (TN-38-G-1118)",
        "case_type": "Acute Stroke",
        "patient_priority": "P1 - CRITICAL",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_11",
        "destination_id": "hosp_kg",
        "route_color": "#EC4899",
        "phase_offset": 0.58,
        "step_rate": 0.060,
    },
    {
        "unit_key": "med_05",
        "vehicle_id": "108-AMB-05 (TN-38-G-1129)",
        "case_type": "Emergency Trauma",
        "patient_priority": "P1 - CRITICAL",
        "vehicle_type": "108_ambulance",
        "origin_id": "cbe_15",
        "destination_id": "hosp_cmch",
        "route_color": "#A855F7",
        "phase_offset": 0.25,
        "step_rate": 0.070,
    },
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two GPS points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def build_node_registry(live_nodes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Combine the 17 live Coimbatore junctions with hospital/fire emergency hubs
    into a unified node dictionary indexed by node ID.
    """
    live_map = {n["id"]: n for n in (live_nodes or [])}
    registry: Dict[str, Dict[str, Any]] = {}

    for j in COIMBATORE_BASE_JUNCTIONS:
        nid = j["id"]
        live = live_map.get(nid, {})
        registry[nid] = {
            "id": nid,
            "name": j["name"],
            "lat": j["lat"],
            "lon": j["lon"],
            "speed": float(live.get("speed", j["base_spd"])),
            "pred_15m": float(live.get("pred_15m", j["base_spd"])),
            "status": live.get("status", "Moderate"),
            "kind": "ITMS Signal Junction",
        }

    for h in EMERGENCY_HUBS:
        nid = h["id"]
        registry[nid] = {
            "id": nid,
            "name": h["name"],
            "lat": h["lat"],
            "lon": h["lon"],
            "speed": float(h["base_spd"]),
            "pred_15m": float(h["base_spd"]),
            "status": "Emergency Hub",
            "kind": h["kind"],
        }

    return registry


def _build_adjacency(registry: Dict[str, Dict[str, Any]]) -> Dict[str, List[Tuple[str, float]]]:
    """Build undirected weighted adjacency list keyed by node_id -> [(neighbor_id, dist_km)]."""
    adj: Dict[str, List[Tuple[str, float]]] = {nid: [] for nid in registry}
    seen = set()
    for u, v in CORRIDOR_EDGES:
        if u not in registry or v not in registry or u == v:
            continue
        pair = tuple(sorted((u, v)))
        if pair in seen:
            continue
        seen.add(pair)
        dist = haversine_km(registry[u]["lat"], registry[u]["lon"], registry[v]["lat"], registry[v]["lon"])
        adj[u].append((v, dist))
        adj[v].append((u, dist))
    return adj


def compute_priority_route(
    origin_id: str,
    destination_id: str,
    vehicle_type: str = "108_ambulance",
    live_nodes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Compute the optimal congestion-aware emergency route between origin and destination
    using Dijkstra weighted by live travel time + intersection signal delay.
    """
    registry = build_node_registry(live_nodes)
    if origin_id not in registry:
        raise ValueError(f"Unknown origin node: {origin_id}")
    if destination_id not in registry:
        raise ValueError(f"Unknown destination node: {destination_id}")

    v_cfg = EMERGENCY_VEHICLE_TYPES.get(vehicle_type, EMERGENCY_VEHICLE_TYPES["108_ambulance"])
    adj = _build_adjacency(registry)

    # Dijkstra minimizing baseline travel time (minutes)
    dist_time: Dict[str, float] = {nid: float("inf") for nid in registry}
    prev: Dict[str, Optional[str]] = {nid: None for nid in registry}
    dist_time[origin_id] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, origin_id)]

    while pq:
        curr_t, u = heapq.heappop(pq)
        if curr_t > dist_time[u]:
            continue
        if u == destination_id:
            break
        for v, edge_km in adj[u]:
            seg_speed = max(12.0, (registry[u]["speed"] + registry[v]["speed"]) / 2.0)
            # Normal traffic experiences signal wait at congested intersections
            signal_wait_min = 0.75 if registry[v]["kind"] == "ITMS Signal Junction" else 0.25
            if registry[v]["speed"] < 25.0:
                signal_wait_min += 0.65
            edge_min = (edge_km / seg_speed) * 60.0 + signal_wait_min
            cand = curr_t + edge_min
            if cand < dist_time[v]:
                dist_time[v] = cand
                prev[v] = u
                heapq.heappush(pq, (cand, v))

    # Reconstruct node sequence
    path_ids: List[str] = []
    cur: Optional[str] = destination_id
    while cur is not None:
        path_ids.append(cur)
        cur = prev[cur]
    path_ids.reverse()

    if not path_ids or path_ids[0] != origin_id:
        # Fallback direct segment if disconnected
        path_ids = [origin_id, destination_id] if origin_id != destination_id else [origin_id]

    # Compute distance, baseline ETA, and preempted Green Corridor ETA
    total_km = 0.0
    baseline_min = 0.0
    green_min = 0.0
    route_nodes: List[Dict[str, Any]] = []
    cum_km = 0.0

    for idx, nid in enumerate(path_ids):
        node = dict(registry[nid])
        if idx > 0:
            prev_node = registry[path_ids[idx - 1]]
            seg_km = haversine_km(prev_node["lat"], prev_node["lon"], node["lat"], node["lon"])
            total_km += seg_km
            cum_km += seg_km

            base_spd = max(12.0, (prev_node["speed"] + node["speed"]) / 2.0)
            sig_delay = 0.85 if node["kind"] == "ITMS Signal Junction" and node["speed"] < 30 else 0.45
            baseline_min += (seg_km / base_spd) * 60.0 + sig_delay

            # Green corridor clears downstream queue -> boosted arterial speed & zero signal wait
            evp_spd = max(v_cfg["min_corridor_speed_kmh"], base_spd * v_cfg["corridor_speed_boost"])
            evp_spd = min(evp_spd, 75.0)
            green_min += (seg_km / evp_spd) * 60.0

        node["seq"] = idx + 1
        node["cum_km"] = round(cum_km, 2)
        route_nodes.append(node)

    # Ensure single-node edge case stays valid
    if len(path_ids) == 1:
        baseline_min = 1.0
        green_min = 0.5

    time_saved = max(0.2, round(baseline_min - green_min, 1))
    baseline_eta = round(baseline_min, 1)
    green_eta = round(green_min, 1)
    pct_saved = round((time_saved / baseline_eta) * 100.0, 1) if baseline_eta > 0 else 0.0
    signal_count = sum(1 for n in route_nodes if n["kind"] == "ITMS Signal Junction")

    return {
        "origin": registry[origin_id],
        "destination": registry[destination_id],
        "vehicle_type": vehicle_type,
        "vehicle_meta": v_cfg,
        "path_ids": path_ids,
        "route_nodes": route_nodes,
        "total_distance_km": round(total_km, 2),
        "baseline_eta_min": baseline_eta,
        "green_corridor_eta_min": green_eta,
        "time_saved_min": time_saved,
        "time_saved_pct": pct_saved,
        "signals_preempted_count": signal_count,
    }


def simulate_emergency_step(
    origin_id: str,
    destination_id: str,
    vehicle_type: str = "108_ambulance",
    vehicle_id: str = "TN-38-G-1084",
    progress: float = 0.25,
    live_nodes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Simulate live GPS position and per-junction ATCS signal preemption status
    for a given normalized route progress [0.0 .. 1.0].
    """
    progress = max(0.0, min(1.0, float(progress)))
    plan = compute_priority_route(
        origin_id=origin_id,
        destination_id=destination_id,
        vehicle_type=vehicle_type,
        live_nodes=live_nodes,
    )
    nodes = plan["route_nodes"]
    v_cfg = plan["vehicle_meta"]
    lead_n = v_cfg["green_lead_nodes"]

    # Interpolate current vehicle GPS coordinates along route polyline
    n_pts = len(nodes)
    if n_pts == 1:
        veh_lat, veh_lon = nodes[0]["lat"], nodes[0]["lon"]
        active_seg_idx = 0
    else:
        scaled = progress * (n_pts - 1)
        idx_low = min(int(math.floor(scaled)), n_pts - 2)
        frac = scaled - idx_low
        p1, p2 = nodes[idx_low], nodes[idx_low + 1]
        veh_lat = p1["lat"] + (p2["lat"] - p1["lat"]) * frac
        veh_lon = p1["lon"] + (p2["lon"] - p1["lon"]) * frac
        active_seg_idx = idx_low

    # Assign real-time ATCS signal preemption state to each node in the corridor
    preempted_nodes: List[Dict[str, Any]] = []
    active_green_junctions: List[str] = []
    next_junction_name = nodes[-1]["name"]

    for i, node in enumerate(nodes):
        item = dict(node)
        if progress >= 1.0 or i <= active_seg_idx:
            sig_state = "CLEARED"
            override_action = "Resume Normal ATCS Cycle"
            phase_color = "#10B981"
            lead_sec = 0
        elif i <= active_seg_idx + lead_n:
            sig_state = "GREEN_LOCKED"
            override_action = f"Hold Cross-Traffic RED • Lock Arterial GREEN ({v_cfg['signal_hold_sec']}s)"
            phase_color = "#00D4FF"
            lead_sec = (i - active_seg_idx) * 28
            active_green_junctions.append(node["name"])
            if len(active_green_junctions) == 1:
                next_junction_name = node["name"]
        elif i == active_seg_idx + lead_n + 1:
            sig_state = "PRE_FLUSH"
            override_action = "Queue Flush Active • Truncate Side-Street Green"
            phase_color = "#FACC15"
            lead_sec = (i - active_seg_idx) * 30
        else:
            sig_state = "QUEUED"
            override_action = "Armed for Downstream Preemption"
            phase_color = "#94A3B8"
            lead_sec = (i - active_seg_idx) * 35

        item["signal_state"] = sig_state
        item["override_action"] = override_action
        item["phase_color"] = phase_color
        item["lead_time_sec"] = lead_sec
        preempted_nodes.append(item)

    remaining_eta_min = round(max(0.0, plan["green_corridor_eta_min"] * (1.0 - progress)), 1)
    remaining_km = round(max(0.0, plan["total_distance_km"] * (1.0 - progress)), 2)

    return {
        **plan,
        "vehicle_id": vehicle_id,
        "progress": round(progress, 3),
        "progress_pct": int(round(progress * 100)),
        "vehicle_lat": round(veh_lat, 6),
        "vehicle_lon": round(veh_lon, 6),
        "remaining_eta_min": remaining_eta_min,
        "remaining_km": remaining_km,
        "next_junction": next_junction_name,
        "active_green_junctions": active_green_junctions,
        "route_nodes": preempted_nodes,
        "arrived": progress >= 1.0,
    }


def get_preset_mission(
    preset_key: str,
    progress: float = 0.25,
    live_nodes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a simulated mission snapshot from one of the Coimbatore emergency presets."""
    cfg = EMERGENCY_PRESETS.get(preset_key, EMERGENCY_PRESETS["amb_ukkadam_kmch"])
    state = simulate_emergency_step(
        origin_id=cfg["origin_id"],
        destination_id=cfg["destination_id"],
        vehicle_type=cfg["vehicle_type"],
        vehicle_id=cfg["vehicle_id"],
        progress=progress,
        live_nodes=live_nodes,
    )
    state["preset_key"] = preset_key
    state["preset_label"] = cfg["label"]
    state["dispatch_reason"] = cfg["dispatch_reason"]
    return state


def get_live_ambulance_fleet(
    step_index: int = 0,
    active_count: int = 4,
    extra_dispatches: Optional[List[Dict[str, Any]]] = None,
    live_nodes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Simulate multiple concurrent 108 medical emergency ambulances moving live
    across Coimbatore hospital corridors on each 5-second telemetry tick.
    """
    selected_units = list(MEDICAL_AMBULANCE_FLEET[:max(1, min(active_count, len(MEDICAL_AMBULANCE_FLEET)))])
    if extra_dispatches:
        selected_units.extend(extra_dispatches)

    ambulances: List[Dict[str, Any]] = []
    all_green_locked = set()
    total_time_saved = 0.0

    for idx, unit in enumerate(selected_units):
        rate = float(unit.get("step_rate", 0.065))
        offset = float(unit.get("phase_offset", (idx * 0.19) % 0.8))
        # Loops smoothly from 0.05 -> 0.98 along corridor with each simulation step
        raw_prog = (offset + (step_index * rate)) % 0.94 + 0.05
        state = simulate_emergency_step(
            origin_id=unit["origin_id"],
            destination_id=unit["destination_id"],
            vehicle_type=unit.get("vehicle_type", "108_ambulance"),
            vehicle_id=unit["vehicle_id"],
            progress=raw_prog,
            live_nodes=live_nodes,
        )
        # Estimate live boosted ambulance speed along current corridor
        v_cfg = state["vehicle_meta"]
        curr_node_spd = state["route_nodes"][0]["speed"] if state["route_nodes"] else 35.0
        amb_speed = round(min(74.0, max(v_cfg["min_corridor_speed_kmh"], curr_node_spd * v_cfg["corridor_speed_boost"])), 1)

        state["unit_key"] = unit.get("unit_key", f"extra_{idx+1}")
        state["case_type"] = unit.get("case_type", "Medical Emergency")
        state["patient_priority"] = unit.get("patient_priority", "P1 - CRITICAL")
        state["route_color"] = unit.get("route_color", "#00D4FF")
        state["current_speed_kmh"] = amb_speed

        for jname in state["active_green_junctions"]:
            all_green_locked.add(jname)
        total_time_saved += state["time_saved_min"]
        ambulances.append(state)

    return {
        "step_index": step_index,
        "total_ambulances": len(ambulances),
        "ambulances": ambulances,
        "all_green_locked_junctions": sorted(all_green_locked),
        "total_signals_preempted": len(all_green_locked),
        "avg_time_saved_min": round(total_time_saved / len(ambulances), 1) if ambulances else 0.0,
    }
