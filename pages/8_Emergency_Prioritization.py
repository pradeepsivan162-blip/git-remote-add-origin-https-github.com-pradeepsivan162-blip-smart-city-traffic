"""
pages/8_Emergency_Prioritization.py
───────────────────────────────────
Page 8: Emergency Vehicle Prioritization (EVP) & Green Corridor Control.
Provides real-time congestion-aware emergency routing, ATCS signal preemption
simulation, live vehicle GPS tracking, ETA savings analysis, and Gemini AI
escort/VMS advisory generation across Coimbatore Smart City.
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.live_stream import get_live_telemetry_snapshot
from src.emergency_priority import (
    EMERGENCY_VEHICLE_TYPES,
    EMERGENCY_PRESETS,
    build_node_registry,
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
if "sim_step" not in st.session_state:
    st.session_state.sim_step = 102


def render_evp_map(mission: dict) -> go.Figure:
    """Render Green Corridor map safely across Plotly 6+ (map) and Plotly 5 (mapbox)."""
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

    # 1. Plotly 6+ MapLibre (`go.Scattermap`)
    if hasattr(go, "Scattermap"):
        try:
            fig = go.Figure()
            # Corridor polyline
            fig.add_trace(go.Scattermap(
                lat=route_df["lat"],
                lon=route_df["lon"],
                mode="lines",
                line=dict(width=5, color="#00D4FF"),
                name="Green Corridor Path",
                hoverinfo="skip",
            ))
            # Signalized junctions grouped by preemption state
            for state, color in state_colors.items():
                sub = route_df[route_df["signal_state"] == state]
                if not sub.empty:
                    fig.add_trace(go.Scattermap(
                        lat=sub["lat"],
                        lon=sub["lon"],
                        mode="markers+text",
                        marker=dict(size=14, color=color),
                        text=sub["name"],
                        textposition="top right",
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
            # Active emergency vehicle beacon
            fig.add_trace(go.Scattermap(
                lat=[mission["vehicle_lat"]],
                lon=[mission["vehicle_lon"]],
                mode="markers+text",
                marker=dict(size=20, color="#EF4444"),
                text=[veh_label],
                textposition="bottom right",
                name="Active Emergency Unit",
                hovertemplate=(
                    f"<b>{veh_label}</b><br>"
                    f"Progress: {mission['progress_pct']}%<br>"
                    f"Remaining ETA: {mission['remaining_eta_min']} min<extra></extra>"
                ),
            ))
            fig.update_layout(
                height=460,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                map=dict(style="carto-darkmatter", center=center, zoom=11.8),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    # 2. Plotly 5.x Mapbox (`go.Scattermapbox`)
    if hasattr(go, "Scattermapbox"):
        try:
            fig = go.Figure()
            fig.add_trace(go.Scattermapbox(
                lat=route_df["lat"],
                lon=route_df["lon"],
                mode="lines",
                line=dict(width=5, color="#00D4FF"),
                name="Green Corridor Path",
                hoverinfo="skip",
            ))
            for state, color in state_colors.items():
                sub = route_df[route_df["signal_state"] == state]
                if not sub.empty:
                    fig.add_trace(go.Scattermapbox(
                        lat=sub["lat"],
                        lon=sub["lon"],
                        mode="markers+text",
                        marker=dict(size=14, color=color),
                        text=sub["name"],
                        name=f"Signal: {state}",
                    ))
            fig.add_trace(go.Scattermapbox(
                lat=[mission["vehicle_lat"]],
                lon=[mission["vehicle_lon"]],
                mode="markers+text",
                marker=dict(size=18, color="#EF4444"),
                text=[veh_label],
                name="Active Emergency Unit",
            ))
            fig.update_layout(
                height=460,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                mapbox=dict(style="carto-darkmatter", center=center, zoom=11.8),
                legend=dict(
                    orientation="h", yanchor="bottom", y=0.01, xanchor="center", x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.88)", font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    # 3. Universal Scatter Fallback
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
        height=460, template="plotly_dark", paper_bgcolor="#091524", plot_bgcolor="#0A1626",
        xaxis=dict(title="Longitude", gridcolor="#1E3A5F"),
        yaxis=dict(title="Latitude", gridcolor="#1E3A5F"),
    )
    return fig


# ── Page Header ────────────────────────────────────────────────────
st.markdown("## 🚑 Emergency Vehicle Prioritization (EVP) & Green Corridor Control")
st.markdown(
    "*AI-driven ATCS Traffic Signal Preemption, Congestion-Aware Routing & Live Green-Wave Escort for Coimbatore City.*"
)

# ── Sidebar Controls ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🚨 EVP Dispatch Controls")
    live_track = st.toggle("🔴 Live 5s Auto-Tracking", value=st.session_state.evp_live_track)
    if live_track != st.session_state.evp_live_track:
        st.session_state.evp_live_track = live_track
        st.rerun()

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        if st.button("⏭️ Advance +10%", use_container_width=True):
            nxt = st.session_state.evp_progress + 0.10
            st.session_state.evp_progress = 0.0 if nxt > 1.0 else round(nxt, 2)
            st.rerun()
    with col_sb2:
        if st.button("🔄 Reset Route", use_container_width=True):
            st.session_state.evp_progress = 0.0
            st.rerun()

    st.divider()
    st.caption("Coimbatore ICCC • 108 Ambulance, TN Fire & Rescue, and Organ Green Corridor Network")

# ── Mission Builder & Presets ──────────────────────────────────────
st.markdown("#### 🎯 Quick Coimbatore Emergency Dispatch Presets")
p_cols = st.columns(4)
for idx, (pkey, pcfg) in enumerate(EMERGENCY_PRESETS.items()):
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

with st.expander("🛠️ Custom Emergency Dispatch & Corridor Builder", expanded=st.session_state.evp_custom_mode):
    registry = build_node_registry()
    node_ids = list(registry.keys())
    node_labels = {nid: f"{registry[nid]['name']} ({registry[nid]['kind']})" for nid in node_ids}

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

    if st.button("🚨 Activate Custom Green Corridor", type="primary"):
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


# ── Live Auto-Updating EVP Tracking Fragment ───────────────────────
interval_arg = 5 if st.session_state.evp_live_track else None

@st.fragment(run_every=interval_arg)
def render_live_evp_console():
    if st.session_state.evp_live_track:
        st.session_state.sim_step += 1
        nxt = st.session_state.evp_progress + 0.08
        st.session_state.evp_progress = 0.05 if nxt > 1.0 else round(nxt, 3)

    snap = get_live_telemetry_snapshot(st.session_state.sim_step)
    mission = simulate_emergency_step(
        origin_id=st.session_state.evp_origin_id,
        destination_id=st.session_state.evp_dest_id,
        vehicle_type=st.session_state.evp_vehicle_type,
        vehicle_id=st.session_state.evp_vehicle_id,
        progress=st.session_state.evp_progress,
        live_nodes=snap["nodes"],
    )

    v_meta = mission["vehicle_meta"]
    badge_clr = v_meta["badge_color"]
    status_text = "ARRIVED AT DESTINATION" if mission["arrived"] else f"GREEN CORRIDOR ACTIVE • {mission['progress_pct']}% COMPLETE"

    # Active Mission Banner
    st.markdown(
        f"""
        <div style='background:linear-gradient(90deg, #1B0A12 0%, #0B1E33 65%, #06282E 100%);
                    border:1px solid {badge_clr}; border-left:5px solid {badge_clr};
                    border-radius:10px; padding:1rem 1.3rem; margin:0.6rem 0 1rem;'>
            <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.6rem;'>
                <div style='display:flex; align-items:center; gap:0.8rem;'>
                    <span style='font-size:1.8rem;'>{v_meta['icon']}</span>
                    <div>
                        <div style='font-size:1.05rem; font-weight:800; color:#F8FAFC;'>
                            {v_meta['label']} &bull; <span style='color:#00D4FF;'>{mission['vehicle_id']}</span>
                        </div>
                        <div style='font-size:0.82rem; color:#CBD5E1;'>
                            Route: <b>{mission['origin']['name']}</b> &rarr; <b>{mission['destination']['name']}</b>
                        </div>
                    </div>
                </div>
                <div style='text-align:right;'>
                    <span style='background:{badge_clr}33; color:{badge_clr}; border:1px solid {badge_clr};
                                 padding:4px 10px; border-radius:20px; font-size:0.75rem; font-weight:800;'>
                        {status_text}
                    </span>
                    <div style='font-size:0.75rem; color:#94A3B8; margin-top:0.3rem;'>
                        Next Preempted Signal: <b style='color:#00D4FF;'>{mission['next_junction']}</b>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Progress Bar
    st.progress(mission["progress"], text=f"Corridor Progress: {mission['progress_pct']}% • Remaining Distance: {mission['remaining_km']} km")

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📏 Corridor Distance", f"{mission['total_distance_km']} km")
    k2.metric("🐢 Baseline Traffic ETA", f"{mission['baseline_eta_min']} min")
    k3.metric("⚡ Green Corridor ETA", f"{mission['green_corridor_eta_min']} min", f"-{mission['time_saved_min']} min saved")
    k4.metric("⏱️ Remaining ETA", f"{mission['remaining_eta_min']} min", f"{mission['time_saved_pct']}% faster")
    k5.metric("🚦 Signals Preempted", f"{mission['signals_preempted_count']} Nodes", f"{len(mission['active_green_junctions'])} GREEN_LOCKED")

    # Map + Signal Matrix Split
    col_map, col_sig = st.columns([3, 2])
    with col_map:
        st.markdown("#### 🗺️ Live Green Corridor GPS & Signal Map")
        fig_evp = render_evp_map(mission)
        st.plotly_chart(fig_evp, use_container_width=True)

    with col_sig:
        st.markdown("#### 🚦 ATCS Signal Preemption Queue")
        for node in mission["route_nodes"]:
            s_state = node["signal_state"]
            p_clr = node["phase_color"]
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #1E3A5F; border-left:4px solid {p_clr};
                            border-radius:6px; padding:0.55rem 0.8rem; margin-bottom:0.45rem;'>
                    <div style='display:flex; justify-content:space-between; align-items:center;'>
                        <span style='font-weight:700; font-size:0.84rem; color:#F1F5F9;'>{node['seq']}. {node['name']}</span>
                        <span style='background:{p_clr}22; color:{p_clr}; border:1px solid {p_clr};
                                     border-radius:4px; padding:1px 6px; font-size:0.68rem; font-weight:800;'>{s_state}</span>
                    </div>
                    <div style='font-size:0.74rem; color:#94A3B8; margin-top:0.2rem;'>
                        {node['override_action']} &bull; Live Speed: <b style='color:#E2E8F0;'>{node['speed']} km/h</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Full Junction Table
    with st.expander("📊 Detailed Corridor Preemption Telemetry Table"):
        tbl_df = pd.DataFrame(mission["route_nodes"])[
            ["seq", "name", "kind", "cum_km", "speed", "signal_state", "lead_time_sec", "override_action"]
        ].rename(columns={
            "seq": "#",
            "name": "Junction / Facility",
            "kind": "Node Type",
            "cum_km": "Distance (km)",
            "speed": "Live Speed (km/h)",
            "signal_state": "ATCS Signal State",
            "lead_time_sec": "Green Wave Lead (s)",
            "override_action": "Controller Command",
        })
        st.dataframe(tbl_df, use_container_width=True, hide_index=True)

    return mission


active_mission = render_live_evp_console()

# ── Gemini AI Green Corridor Escort & VMS Briefing ─────────────────
st.divider()
st.markdown("### 🤖 Gemini AI Green Corridor Escort Directive & Bilingual VMS Broadcast")
if st.button("✨ Generate Escort Directive & Tamil/English VMS Alert", type="primary"):
    with st.spinner("Gemini AI drafting ATCS preemption checklist & bilingual VMS broadcast..."):
        directive = generate_emergency_corridor_directive(
            active_mission,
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
st.caption("Coimbatore ICCC Emergency Vehicle Prioritization (EVP) • Real-Time ATCS Signal Preemption & Green Corridor Routing")
