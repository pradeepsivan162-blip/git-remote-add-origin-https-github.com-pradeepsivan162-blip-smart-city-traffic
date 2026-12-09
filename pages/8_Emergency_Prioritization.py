"""
pages/8_Emergency_Prioritization.py
───────────────────────────────────
Page 8: Emergency Vehicle Prioritization (EVP) & Green Corridor Control.
Features:
1. Live Multi-Ambulance Medical Emergency Fleet (simultaneous 108 ambulances updating every 5s).
2. Ability to dispatch extra medical emergency ambulances onto any Coimbatore hospital corridor.
3. Single-corridor ATCS signal preemption matrix, ETA comparison, and Gemini AI Escort/VMS generator.
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.live_stream import get_live_telemetry_snapshot
from src.emergency_priority import (
    EMERGENCY_VEHICLE_TYPES,
    EMERGENCY_PRESETS,
    MEDICAL_AMBULANCE_FLEET,
    build_node_registry,
    get_live_ambulance_fleet,
    simulate_emergency_step,
)
from src.gemini_copilot import generate_emergency_corridor_directive, get_gemini_api_key

st.set_page_config(
    page_title="Emergency Vehicle Prioritization • Coimbatore ICCC",
    page_icon="🚑",
    layout="wide",
)

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Shared Session State ───────────────────────────────────────────
if "evp_active" not in st.session_state:
    st.session_state.evp_active = True
if "evp_preset" not in st.session_state:
    st.session_state.evp_preset = "amb_ukkadam_kmch"
if "evp_custom_mode" not in st.session_state:
    st.session_state.evp_custom_mode = False
if "evp_vehicle_type" not in st.session_state:
    st.session_state.evp_vehicle_type = "108_ambulance"
if "evp_vehicle_id" not in st.session_state:
    st.session_state.evp_vehicle_id = "TN-38-G-1084"
if "evp_origin_id" not in st.session_state:
    st.session_state.evp_origin_id = "cbe_07"
if "evp_dest_id" not in st.session_state:
    st.session_state.evp_dest_id = "hosp_kmch"
if "evp_progress" not in st.session_state:
    st.session_state.evp_progress = 0.28
if "evp_live_track" not in st.session_state:
    st.session_state.evp_live_track = True
if "evp_fleet_count" not in st.session_state:
    st.session_state.evp_fleet_count = 4
if "extra_medical_dispatches" not in st.session_state:
    st.session_state.extra_medical_dispatches = []
if "sim_step" not in st.session_state:
    st.session_state.sim_step = 102


def render_fleet_map(ambulances: list) -> go.Figure:
    """Render all concurrent medical emergency ambulances & Green Corridors on Coimbatore map."""
    all_lats = [n["lat"] for m in ambulances for n in m["route_nodes"]]
    all_lons = [n["lon"] for m in ambulances for n in m["route_nodes"]]
    center = {
        "lat": float(sum(all_lats) / len(all_lats)) if all_lats else 11.0183,
        "lon": float(sum(all_lons) / len(all_lons)) if all_lons else 76.9850,
    }

    if hasattr(go, "Scattermap"):
        try:
            fig = go.Figure()
            for m in ambulances:
                r_nodes = m["route_nodes"]
                r_clr = m.get("route_color", "#00D4FF")
                short_id = m["vehicle_id"].split(" ")[0]
                fig.add_trace(go.Scattermap(
                    lat=[n["lat"] for n in r_nodes],
                    lon=[n["lon"] for n in r_nodes],
                    mode="lines+markers",
                    line=dict(width=4, color=r_clr),
                    marker=dict(size=9, color=r_clr),
                    text=[f"{n['name']} ({n['signal_state']})" for n in r_nodes],
                    name=f"{short_id}: {m.get('case_type', 'Medical')}",
                ))
                fig.add_trace(go.Scattermap(
                    lat=[m["vehicle_lat"]],
                    lon=[m["vehicle_lon"]],
                    mode="markers+text",
                    marker=dict(size=18, color="#EF4444"),
                    text=[f"🚑 {short_id}"],
                    textposition="top right",
                    name=f"LIVE {short_id}",
                    hovertemplate=(
                        f"<b>{m['vehicle_id']}</b><br>"
                        f"Case: {m.get('case_type', 'Medical')}<br>"
                        f"Dest: {m['destination']['name']}<br>"
                        f"Speed: {m.get('current_speed_kmh', 55)} km/h<br>"
                        f"Remaining ETA: {m['remaining_eta_min']} min<br>"
                        f"Next Green: {m['next_junction']}<extra></extra>"
                    ),
                ))
            fig.update_layout(
                height=470,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                map=dict(style="carto-darkmatter", center=center, zoom=11.4),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    if hasattr(go, "Scattermapbox"):
        try:
            fig = go.Figure()
            for m in ambulances:
                r_nodes = m["route_nodes"]
                r_clr = m.get("route_color", "#00D4FF")
                short_id = m["vehicle_id"].split(" ")[0]
                fig.add_trace(go.Scattermapbox(
                    lat=[n["lat"] for n in r_nodes],
                    lon=[n["lon"] for n in r_nodes],
                    mode="lines+markers",
                    line=dict(width=4, color=r_clr),
                    marker=dict(size=9, color=r_clr),
                    name=f"{short_id}: {m.get('case_type', 'Medical')}",
                ))
                fig.add_trace(go.Scattermapbox(
                    lat=[m["vehicle_lat"]],
                    lon=[m["vehicle_lon"]],
                    mode="markers+text",
                    marker=dict(size=18, color="#EF4444"),
                    text=[f"🚑 {short_id}"],
                    name=f"LIVE {short_id}",
                ))
            fig.update_layout(
                height=470,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                mapbox=dict(style="carto-darkmatter", center=center, zoom=11.4),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    fig = go.Figure()
    for m in ambulances:
        r_nodes = m["route_nodes"]
        r_clr = m.get("route_color", "#00D4FF")
        short_id = m["vehicle_id"].split(" ")[0]
        fig.add_trace(go.Scatter(
            x=[n["lon"] for n in r_nodes], y=[n["lat"] for n in r_nodes],
            mode="lines+markers", line=dict(width=3, color=r_clr),
            name=f"{short_id} Route",
        ))
        fig.add_trace(go.Scatter(
            x=[m["vehicle_lon"]], y=[m["vehicle_lat"]],
            mode="markers+text", text=[f"🚑 {short_id}"],
            marker=dict(size=15, color="#EF4444"), name=short_id,
        ))
    fig.update_layout(
        height=470, template="plotly_dark", paper_bgcolor="#091524", plot_bgcolor="#0A1626",
        xaxis=dict(title="Longitude", gridcolor="#1E3A5F"),
        yaxis=dict(title="Latitude", gridcolor="#1E3A5F"),
    )
    return fig


def render_evp_map(mission: dict) -> go.Figure:
    """Render single-corridor Green Corridor map safely across Plotly 6+ and Plotly 5."""
    route_df = pd.DataFrame(mission["route_nodes"])
    veh_icon = mission["vehicle_meta"]["icon"]
    veh_label = f"{veh_icon} {mission['vehicle_id']} (LIVE)"

    state_colors = {
        "CLEARED": "#10B981",
        "GREEN_LOCKED": "#00D4FF",
        "PRE_FLUSH": "#FACC15",
        "QUEUED": "#94A3B8",
    }

    center = {
        "lat": float(route_df["lat"].mean()),
        "lon": float(route_df["lon"].mean()),
    }

    if hasattr(go, "Scattermap"):
        try:
            fig = go.Figure()
            fig.add_trace(go.Scattermap(
                lat=route_df["lat"], lon=route_df["lon"],
                mode="lines", line=dict(width=5, color="#00D4FF"),
                name="Green Corridor Path", hoverinfo="skip",
            ))
            for state, color in state_colors.items():
                sub = route_df[route_df["signal_state"] == state]
                if not sub.empty:
                    fig.add_trace(go.Scattermap(
                        lat=sub["lat"], lon=sub["lon"],
                        mode="markers+text", marker=dict(size=14, color=color),
                        text=sub["name"], textposition="top right",
                        name=f"Signal: {state}",
                        customdata=sub[["override_action", "speed", "lead_time_sec"]].values,
                        hovertemplate=(
                            "<b>%{text}</b><br>"
                            "Status: " + state + "<br>"
                            "Speed: %{customdata[1]:.1f} km/h<br>"
                            "Lead Time: %{customdata[2]}s<br>"
                            "ATCS: %{customdata[0]}<extra></extra>"
                        ),
                    ))
            fig.add_trace(go.Scattermap(
                lat=[mission["vehicle_lat"]], lon=[mission["vehicle_lon"]],
                mode="markers+text", marker=dict(size=20, color="#EF4444"),
                text=[veh_label], textposition="bottom right",
                name="Active Emergency Unit",
            ))
            fig.update_layout(
                height=440, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#091524",
                map=dict(style="carto-darkmatter", center=center, zoom=11.8),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    if hasattr(go, "Scattermapbox"):
        try:
            fig = go.Figure()
            fig.add_trace(go.Scattermapbox(
                lat=route_df["lat"], lon=route_df["lon"],
                mode="lines", line=dict(width=5, color="#00D4FF"),
                name="Green Corridor Path", hoverinfo="skip",
            ))
            for state, color in state_colors.items():
                sub = route_df[route_df["signal_state"] == state]
                if not sub.empty:
                    fig.add_trace(go.Scattermapbox(
                        lat=sub["lat"], lon=sub["lon"],
                        mode="markers+text", marker=dict(size=14, color=color),
                        text=sub["name"], name=f"Signal: {state}",
                    ))
            fig.add_trace(go.Scattermapbox(
                lat=[mission["vehicle_lat"]], lon=[mission["vehicle_lon"]],
                mode="markers+text", marker=dict(size=18, color="#EF4444"),
                text=[veh_label], name="Active Emergency Unit",
            ))
            fig.update_layout(
                height=440, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#091524",
                mapbox=dict(style="carto-darkmatter", center=center, zoom=11.8),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=route_df["lon"], y=route_df["lat"], mode="lines+markers+text",
        text=route_df["name"], textposition="top center",
        line=dict(width=3, color="#00D4FF"), marker=dict(size=10, color="#10B981"),
        name="Green Corridor",
    ))
    fig.add_trace(go.Scatter(
        x=[mission["vehicle_lon"]], y=[mission["vehicle_lat"]],
        mode="markers+text", text=[veh_label], textposition="bottom center",
        marker=dict(size=16, color="#EF4444"), name="Emergency Vehicle",
    ))
    fig.update_layout(
        height=440, template="plotly_dark", paper_bgcolor="#091524", plot_bgcolor="#0A1626",
        xaxis=dict(title="Longitude", gridcolor="#1E3A5F"),
        yaxis=dict(title="Latitude", gridcolor="#1E3A5F"),
    )
    return fig


# ── Page Header ────────────────────────────────────────────────────
st.markdown("## 🚑 Emergency Vehicle Prioritization (EVP) & Green Corridor Control")
st.markdown(
    "*Live Multi-Ambulance 108 Medical Fleet Tracking, ATCS Signal Preemption & Green-Wave Routing for Coimbatore City.*"
)

# ── Sidebar Controls ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🚨 EVP Live Controls")
    live_track = st.toggle("🔴 Live 5s Auto-Tracking", value=st.session_state.evp_live_track)
    if live_track != st.session_state.evp_live_track:
        st.session_state.evp_live_track = live_track
        st.rerun()

    fleet_n = st.slider(
        "Active 108 Medical Ambulances",
        min_value=1,
        max_value=len(MEDICAL_AMBULANCE_FLEET),
        value=st.session_state.evp_fleet_count,
        key="p8_fleet_slider"
    )
    if fleet_n != st.session_state.evp_fleet_count:
        st.session_state.evp_fleet_count = fleet_n
        st.rerun()

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("⏭️ Step +1", use_container_width=True):
            st.session_state.sim_step += 1
            nxt = st.session_state.evp_progress + 0.10
            st.session_state.evp_progress = 0.05 if nxt > 1.0 else round(nxt, 2)
            st.rerun()
    with col_sb2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.evp_progress = 0.05
            st.session_state.extra_medical_dispatches = []
            st.rerun()

    st.divider()
    st.caption("Coimbatore ICCC • 108 Medical Emergency Fleet, Fire & Rescue, and Organ Corridors")

registry = build_node_registry()
node_ids = list(registry.keys())
node_labels = {nid: f"{registry[nid]['name']} ({registry[nid]['kind']})" for nid in node_ids}
hospital_ids = [nid for nid, info in registry.items() if info["kind"] == "Hospital"]

tab_fleet, tab_single = st.tabs([
    "🚑 Live Multi-Ambulance Medical Fleet (5s Updates)",
    "🚦 Single-Corridor ATCS Signal Deep Dive",
])

# ═══════════════════════════════════════════════════════════════════
# TAB 1: MULTI-AMBULANCE LIVE FLEET & EXTRA MEDICAL DISPATCH
# ═══════════════════════════════════════════════════════════════════
with tab_fleet:
    with st.expander("➕ Dispatch Extra 108 Medical Emergency Ambulance onto Live Route", expanded=False):
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            ex_case = st.selectbox(
                "Medical Case Type",
                ["Trauma ICU", "Cardiac STEMI", "Neonatal NICU", "Acute Stroke", "Obstetric Emergency"],
                key="ex_case_sel",
            )
        with d2:
            ex_orig = st.selectbox(
                "Pickup Junction",
                node_ids,
                index=node_ids.index("cbe_16") if "cbe_16" in node_ids else 0,
                format_func=lambda k: node_labels[k],
                key="ex_orig_sel",
            )
        with d3:
            ex_dest = st.selectbox(
                "Target Hospital",
                hospital_ids,
                index=0,
                format_func=lambda k: registry[k]["name"],
                key="ex_dest_sel",
            )
        with d4:
            ex_id = st.text_input(
                "108 Ambulance Callsign",
                value=f"108-EX-0{len(st.session_state.extra_medical_dispatches) + 1}",
                key="ex_id_inp",
            )

        if st.button("🚨 Dispatch Extra Medical Ambulance Now", type="primary", key="btn_dispatch_extra_med"):
            if ex_orig == ex_dest:
                st.warning("Pickup Junction and Target Hospital must be different.")
            else:
                extra_colors = ["#22D3EE", "#F43F5E", "#84CC16", "#FB923C", "#38BDF8"]
                idx_e = len(st.session_state.extra_medical_dispatches)
                st.session_state.extra_medical_dispatches.append({
                    "unit_key": f"extra_{idx_e + 1}",
                    "vehicle_id": ex_id.strip() or f"108-EX-0{idx_e + 1}",
                    "case_type": ex_case,
                    "patient_priority": "P0 - STAT",
                    "vehicle_type": "108_ambulance",
                    "origin_id": ex_orig,
                    "destination_id": ex_dest,
                    "route_color": extra_colors[idx_e % len(extra_colors)],
                    "phase_offset": 0.05,
                    "step_rate": 0.08,
                })
                st.success(f"✅ Dispatched {ex_id} ({ex_case}) to {registry[ex_dest]['name']}!")
                st.rerun()

    interval_arg = 5 if st.session_state.evp_live_track else None

    @st.fragment(run_every=interval_arg)
    def render_live_medical_fleet_fragment():
        if st.session_state.evp_live_track:
            st.session_state.sim_step += 1

        snap = get_live_telemetry_snapshot(st.session_state.sim_step)
        fleet = get_live_ambulance_fleet(
            step_index=st.session_state.sim_step,
            active_count=st.session_state.evp_fleet_count,
            extra_dispatches=st.session_state.extra_medical_dispatches,
            live_nodes=snap["nodes"],
        )

        # Top Fleet KPIs
        fk1, fk2, fk3, fk4 = st.columns(4)
        fk1.metric("🚑 Active Medical Units", f"{fleet['total_ambulances']} Live", "108 Emergency Fleet")
        fk2.metric("🚦 Signals GREEN_LOCKED", f"{fleet['total_signals_preempted']} Junctions", "Active Preemption")
        fk3.metric("⏱️ Avg Time Saved", f"{fleet['avg_time_saved_min']} min", "Green Wave vs Baseline")
        fk4.metric("🕒 Live Telemetry Step", f"#{snap['step_index']:,}", snap["time_only_str"])

        col_fm, col_fc = st.columns([3, 2])
        with col_fm:
            st.markdown("#### 🗺️ Coimbatore Live Multi-Ambulance Green Corridors")
            fig_fleet = render_fleet_map(fleet["ambulances"])
            st.plotly_chart(fig_fleet, use_container_width=True)

        with col_fc:
            st.markdown("#### 🚨 Live En-Route Medical Units")
            for amb in fleet["ambulances"]:
                rc = amb.get("route_color", "#00D4FF")
                st.markdown(
                    f"""
                    <div style='background:#0B1E33; border:1px solid {rc}66; border-left:5px solid {rc};
                                border-radius:8px; padding:0.7rem 0.9rem; margin-bottom:0.55rem;'>
                        <div style='display:flex; justify-content:space-between; align-items:center;'>
                            <span style='font-weight:800; color:#F8FAFC; font-size:0.9rem;'>
                                🚑 {amb['vehicle_id']}
                            </span>
                            <span style='background:{rc}22; color:{rc}; border:1px solid {rc};
                                         border-radius:4px; padding:1px 6px; font-size:0.7rem; font-weight:800;'>
                                {amb['case_type']} &bull; {amb['patient_priority']}
                            </span>
                        </div>
                        <div style='font-size:0.78rem; color:#CBD5E1; margin-top:0.25rem;'>
                            <b>{amb['origin']['name']}</b> &rarr; <b>{amb['destination']['name']}</b>
                        </div>
                        <div style='display:flex; justify-content:space-between; font-size:0.75rem; color:#94A3B8; margin-top:0.35rem;'>
                            <span>Progress: <b style='color:#F8FAFC;'>{amb['progress_pct']}%</b></span>
                            <span>Speed: <b style='color:#00D4FF;'>{amb['current_speed_kmh']} km/h</b></span>
                            <span>Remaining ETA: <b style='color:#10B981;'>{amb['remaining_eta_min']} min</b> (-{amb['time_saved_min']}m saved)</span>
                        </div>
                        <div style='font-size:0.73rem; color:#FACC15; margin-top:0.25rem;'>
                            Next GREEN_LOCKED: <b>{amb['next_junction']}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Fleet Table
        rows = []
        for amb in fleet["ambulances"]:
            rows.append({
                "Ambulance ID": amb["vehicle_id"],
                "Medical Case": amb["case_type"],
                "Priority": amb["patient_priority"],
                "Origin": amb["origin"]["name"],
                "Hospital": amb["destination"]["name"],
                "Progress": f"{amb['progress_pct']}%",
                "Speed (km/h)": amb["current_speed_kmh"],
                "Remaining ETA (min)": amb["remaining_eta_min"],
                "Time Saved (min)": amb["time_saved_min"],
                "Next Preempted Signal": amb["next_junction"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    render_live_medical_fleet_fragment()


# ═══════════════════════════════════════════════════════════════════
# TAB 2: SINGLE-CORRIDOR ATCS PREEMPTION DEEP DIVE
# ═══════════════════════════════════════════════════════════════════
with tab_single:
    st.markdown("#### 🎯 Quick Coimbatore Emergency Dispatch Presets")
    preset_items = list(EMERGENCY_PRESETS.items())
    for row_start in range(0, len(preset_items), 4):
        chunk = preset_items[row_start:row_start + 4]
        p_cols = st.columns(len(chunk))
        for idx, (pkey, pcfg) in enumerate(chunk):
            btn_type = "primary" if (not st.session_state.evp_custom_mode and st.session_state.evp_preset == pkey) else "secondary"
            if p_cols[idx].button(pcfg["label"], key=f"preset_btn_{pkey}", use_container_width=True, type=btn_type):
                st.session_state.evp_custom_mode = False
                st.session_state.evp_preset = pkey
                st.session_state.evp_vehicle_type = pcfg["vehicle_type"]
                st.session_state.evp_vehicle_id = pcfg["vehicle_id"]
                st.session_state.evp_origin_id = pcfg["origin_id"]
                st.session_state.evp_dest_id = pcfg["destination_id"]
                st.session_state.evp_progress = 0.15
                st.session_state.evp_active = True
                st.rerun()

    with st.expander("🛠️ Custom Corridor Builder", expanded=st.session_state.evp_custom_mode):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            v_keys = list(EMERGENCY_VEHICLE_TYPES.keys())
            sel_vtype = st.selectbox(
                "Emergency Unit Type",
                v_keys,
                index=v_keys.index(st.session_state.evp_vehicle_type) if st.session_state.evp_vehicle_type in v_keys else 0,
                format_func=lambda k: f"{EMERGENCY_VEHICLE_TYPES[k]['icon']} {EMERGENCY_VEHICLE_TYPES[k]['label']}",
            )
        with c2:
            sel_vid = st.text_input("Vehicle Callsign / Reg", value=st.session_state.evp_vehicle_id)
        with c3:
            sel_orig = st.selectbox(
                "Origin Junction / Station",
                node_ids,
                index=node_ids.index(st.session_state.evp_origin_id) if st.session_state.evp_origin_id in node_ids else 0,
                format_func=lambda k: node_labels[k],
            )
        with c4:
            sel_dest = st.selectbox(
                "Destination Hospital / Zone",
                node_ids,
                index=node_ids.index(st.session_state.evp_dest_id) if st.session_state.evp_dest_id in node_ids else len(node_ids) - 1,
                format_func=lambda k: node_labels[k],
            )

        if st.button("🚨 Activate Single-Corridor View", type="primary"):
            if sel_orig == sel_dest:
                st.warning("Origin and Destination must be different nodes.")
            else:
                st.session_state.evp_custom_mode = True
                st.session_state.evp_vehicle_type = sel_vtype
                st.session_state.evp_vehicle_id = sel_vid.strip() or "TN-38-EVP-99"
                st.session_state.evp_origin_id = sel_orig
                st.session_state.evp_dest_id = sel_dest
                st.session_state.evp_progress = 0.05
                st.session_state.evp_active = True
                st.rerun()

    snap_single = get_live_telemetry_snapshot(st.session_state.sim_step)
    mission = simulate_emergency_step(
        origin_id=st.session_state.evp_origin_id,
        destination_id=st.session_state.evp_dest_id,
        vehicle_type=st.session_state.evp_vehicle_type,
        vehicle_id=st.session_state.evp_vehicle_id,
        progress=st.session_state.evp_progress,
        live_nodes=snap_single["nodes"],
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📏 Corridor Distance", f"{mission['total_distance_km']} km")
    k2.metric("🐢 Baseline Traffic ETA", f"{mission['baseline_eta_min']} min")
    k3.metric("⚡ Green Corridor ETA", f"{mission['green_corridor_eta_min']} min", f"-{mission['time_saved_min']} min saved")
    k4.metric("⏱️ Remaining ETA", f"{mission['remaining_eta_min']} min", f"{mission['time_saved_pct']}% faster")
    k5.metric("🚦 Signals Preempted", f"{mission['signals_preempted_count']} Nodes", f"{len(mission['active_green_junctions'])} GREEN_LOCKED")

    col_map, col_sig = st.columns([3, 2])
    with col_map:
        st.markdown("#### 🗺️ Corridor GPS & Signal State Map")
        st.plotly_chart(render_evp_map(mission), use_container_width=True)

    with col_sig:
        st.markdown("#### 🚦 ATCS Signal Preemption Queue")
        for node in mission["route_nodes"]:
            s_state = node["signal_state"]
            p_clr = node["phase_color"]
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #1E3A5F; border-left:4px solid {p_clr};
                            border-radius:6px; padding:0.5rem 0.75rem; margin-bottom:0.4rem;'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span style='font-weight:700; font-size:0.83rem; color:#F1F5F9;'>{node['seq']}. {node['name']}</span>
                        <span style='background:{p_clr}22; color:{p_clr}; border:1px solid {p_clr};
                                     border-radius:4px; padding:1px 6px; font-size:0.68rem; font-weight:800;'>{s_state}</span>
                    </div>
                    <div style='font-size:0.73rem; color:#94A3B8; margin-top:0.15rem;'>
                        {node['override_action']} &bull; Speed: <b style='color:#E2E8F0;'>{node['speed']} km/h</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("### 🤖 Gemini AI Green Corridor Escort Directive & Bilingual VMS Broadcast")
    if st.button("✨ Generate Escort Directive & Tamil/English VMS Alert", type="primary"):
        with st.spinner("Gemini AI drafting ATCS preemption checklist & bilingual VMS broadcast..."):
            directive = generate_emergency_corridor_directive(
                mission,
                api_key=get_gemini_api_key(),
            )
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #00D4FF; border-radius:8px; padding:1.3rem; line-height:1.7;'>
                    {directive}
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()
st.caption("Coimbatore ICCC Emergency Vehicle Prioritization (EVP) • Live 108 Medical Fleet & ATCS Signal Preemption")
