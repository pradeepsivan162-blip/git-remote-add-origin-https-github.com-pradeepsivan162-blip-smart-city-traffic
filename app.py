"""
app.py
──────
Smart City Traffic Analytics & AI-Based Congestion Prediction System
Coimbatore Smart City Traffic Command & Control Centre (ICCC) Dashboard
Features: Live 5-second automatic sliding-window updating based on dataset telemetry.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Guard against OpenCV loader leaving `site-packages/cv2` in sys.path (which contains `cv2/config.py`)
sys.path = [p for p in sys.path if not (p.endswith("/cv2") or p.endswith("\\cv2"))]
_ROOT_DIR = str(Path(__file__).resolve().parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
from config.settings import APP_TITLE
from src.live_stream import get_live_telemetry_snapshot
from src.emergency_priority import (
    EMERGENCY_PRESETS,
    MEDICAL_AMBULANCE_FLEET,
    get_live_ambulance_fleet,
    get_preset_mission,
)
from src.gemini_copilot import (
    get_gemini_api_key, is_gemini_available, query_gemini,
    generate_traffic_situation_report
)

# ── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="Coimbatore Traffic Management Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Inject Custom CSS ───────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Session State for Live Simulation ───────────────────────────────
if "live_mode" not in st.session_state:
    st.session_state.live_mode = True
if "sim_step" not in st.session_state:
    st.session_state.sim_step = 102  # Starts during morning peak window (08:30 AM)
if "refresh_interval" not in st.session_state:
    st.session_state.refresh_interval = 5
if "evp_active" not in st.session_state:
    st.session_state.evp_active = True
if "evp_preset" not in st.session_state:
    st.session_state.evp_preset = "amb_ukkadam_kmch"
if "evp_progress" not in st.session_state:
    st.session_state.evp_progress = 0.25
if "evp_fleet_count" not in st.session_state:
    st.session_state.evp_fleet_count = 3
if "extra_medical_dispatches" not in st.session_state:
    st.session_state.extra_medical_dispatches = []

# ── Safe Map Renderer Helper (Supports Plotly 6+, Plotly 5 & Fallbacks) ──
def render_traffic_map(map_df, evp_mission=None, fleet_missions=None):
    """Safely render interactive map across all Plotly / Streamlit versions."""
    missions = list(fleet_missions) if fleet_missions else ([evp_mission] if evp_mission else [])
    map_colors = {
        "Free Flow": "#00C851",
        "Moderate": "#FFD700",
        "Heavy": "#FF8C00",
        "Severe": "#FF1744",
    }
    
    # 1. Plotly 6.0+ px.scatter_map
    if hasattr(px, "scatter_map"):
        try:
            fig = px.scatter_map(
                map_df,
                lat="lat",
                lon="lon",
                color="status",
                size=[18] * len(map_df),
                hover_name="name",
                hover_data={
                    "speed": ":.1f km/h",
                    "pred_15m": ":.1f km/h",
                    "status": True,
                    "lat": False,
                    "lon": False
                },
                color_discrete_map=map_colors,
                zoom=11.3,
                center={"lat": 11.0183, "lon": 76.9850},
            )
            if missions and hasattr(go, "Scattermap"):
                for m in missions:
                    r_nodes = m["route_nodes"]
                    r_clr = m.get("route_color", "#00D4FF")
                    short_id = m["vehicle_id"].split(" ")[0]
                    fig.add_trace(go.Scattermap(
                        lat=[n["lat"] for n in r_nodes],
                        lon=[n["lon"] for n in r_nodes],
                        mode="lines",
                        line=dict(width=4, color=r_clr),
                        name=f"{short_id} Route",
                        hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scattermap(
                        lat=[m["vehicle_lat"]],
                        lon=[m["vehicle_lon"]],
                        mode="markers+text",
                        marker=dict(size=18, color="#EF4444"),
                        text=[f"{m['vehicle_meta']['icon']} {short_id}"],
                        textposition="top right",
                        name=short_id,
                        hovertemplate=(
                            f"<b>{m['vehicle_id']}</b><br>"
                            f"Case: {m.get('case_type', 'Emergency')}<br>"
                            f"Dest: {m['destination']['name']}<br>"
                            f"ETA: {m['remaining_eta_min']} min<br>"
                            f"Next Green: {m['next_junction']}<extra></extra>"
                        ),
                    ))
            fig.update_layout(
                height=320,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                map_style="carto-darkmatter",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=0.02,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.85)",
                    font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    # 2. Plotly 5.x px.scatter_mapbox
    if hasattr(px, "scatter_mapbox"):
        try:
            fig = px.scatter_mapbox(
                map_df,
                lat="lat",
                lon="lon",
                color="status",
                size=[18] * len(map_df),
                hover_name="name",
                hover_data={
                    "speed": ":.1f km/h",
                    "pred_15m": ":.1f km/h",
                    "status": True,
                    "lat": False,
                    "lon": False
                },
                color_discrete_map=map_colors,
                zoom=11.3,
                center={"lat": 11.0183, "lon": 76.9850},
                mapbox_style="carto-darkmatter",
            )
            if missions and hasattr(go, "Scattermapbox"):
                for m in missions:
                    r_nodes = m["route_nodes"]
                    r_clr = m.get("route_color", "#00D4FF")
                    short_id = m["vehicle_id"].split(" ")[0]
                    fig.add_trace(go.Scattermapbox(
                        lat=[n["lat"] for n in r_nodes],
                        lon=[n["lon"] for n in r_nodes],
                        mode="lines",
                        line=dict(width=4, color=r_clr),
                        name=f"{short_id} Route",
                        hoverinfo="skip",
                    ))
                    fig.add_trace(go.Scattermapbox(
                        lat=[m["vehicle_lat"]],
                        lon=[m["vehicle_lon"]],
                        mode="markers+text",
                        marker=dict(size=18, color="#EF4444"),
                        text=[f"{m['vehicle_meta']['icon']} {short_id}"],
                        name=short_id,
                    ))
            fig.update_layout(
                height=320,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="#091524",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=0.02,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(10, 22, 38, 0.85)",
                    font=dict(size=10, color="#E2E8F0"),
                ),
            )
            return fig
        except Exception:
            pass

    # 3. Universal Fallback: go.Scatter
    fig = go.Figure()
    for status, color in map_colors.items():
        sub = map_df[map_df["status"] == status]
        if not sub.empty:
            fig.add_trace(go.Scatter(
                x=sub["lon"],
                y=sub["lat"],
                mode="markers+text",
                name=status,
                text=sub["name"],
                textposition="top center",
                marker=dict(size=12, color=color),
            ))
    for m in missions:
        r_nodes = m["route_nodes"]
        r_clr = m.get("route_color", "#00D4FF")
        short_id = m["vehicle_id"].split(" ")[0]
        fig.add_trace(go.Scatter(
            x=[n["lon"] for n in r_nodes],
            y=[n["lat"] for n in r_nodes],
            mode="lines",
            line=dict(width=3, color=r_clr),
            name=f"{short_id} Route",
        ))
        fig.add_trace(go.Scatter(
            x=[m["vehicle_lon"]],
            y=[m["vehicle_lat"]],
            mode="markers+text",
            marker=dict(size=15, color="#EF4444"),
            text=[f"{m['vehicle_meta']['icon']} {short_id}"],
            name=short_id,
        ))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="#091524",
        plot_bgcolor="#0A1626",
        xaxis=dict(gridcolor="#162E4A", title="Longitude"),
        yaxis=dict(gridcolor="#162E4A", title="Latitude"),
        legend=dict(orientation="h", bgcolor="#0A1626"),
    )
    return fig

# ── Sidebar Navigation ──────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 0.5rem 0;'>
            <h2 style='color:#00D4FF; margin:0;'>🚦 Coimbatore ICCC</h2>
            <p style='color:#8B9DC3; font-size:0.8rem; margin:0;'>Smart City Traffic Management System</p>
            <hr style='border-color:#1E3A5F; margin: 0.8rem 0;'>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### 🎛️ Live Simulation Controls")
    
    live_toggle = st.toggle("🔴 Live Auto-Update Mode", value=st.session_state.live_mode)
    if live_toggle != st.session_state.live_mode:
        st.session_state.live_mode = live_toggle
        st.rerun()

    chosen_int = st.select_slider(
        "Update Interval",
        options=[2, 3, 5, 10],
        value=st.session_state.refresh_interval,
        format_func=lambda x: f"{x} seconds"
    )
    if chosen_int != st.session_state.refresh_interval:
        st.session_state.refresh_interval = chosen_int
        st.rerun()

    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("⏭️ Next (+5m)", use_container_width=True):
            st.session_state.sim_step += 1
            st.rerun()
    with c_btn2:
        if st.button("🔄 Reset (8:30A)", use_container_width=True):
            st.session_state.sim_step = 102
            st.rerun()

    if st.button("🌆 Jump to Evening Rush (5:30 PM)", use_container_width=True):
        st.session_state.sim_step = 210
        st.rerun()

    st.divider()
    with st.expander("🤖 Google Gemini AI Key", expanded=not is_gemini_available()):
        sidebar_key = st.text_input(
            "Gemini API Key",
            value=st.session_state.get("gemini_api_key", ""),
            type="password",
            placeholder="AIzaSy... (Paste key)",
            help="Get free key at https://aistudio.google.com/app/apikey",
            key="sidebar_gemini_key_input"
        )
        if st.button("💾 Apply API Key", use_container_width=True, key="sidebar_gemini_apply"):
            if sidebar_key.strip():
                st.session_state["gemini_api_key"] = sidebar_key.strip()
                st.success("✅ Gemini Key Active!")
                st.rerun()
            else:
                st.session_state.pop("gemini_api_key", None)
                st.info("ℹ️ Using Dynamic Copilot Engine")
                st.rerun()

        if is_gemini_available():
            st.caption("🟢 **Live Gemini API Connected**")
        else:
            st.caption("🟡 **Dynamic Copilot Engine Active**")

    st.divider()
    with st.expander("🚨 Emergency Green Corridor (EVP)", expanded=True):
        evp_toggle = st.toggle("🚑 Activate Medical EVP Fleet", value=st.session_state.evp_active, key="home_evp_toggle")
        if evp_toggle != st.session_state.evp_active:
            st.session_state.evp_active = evp_toggle
            st.rerun()

        fleet_n = st.slider(
            "Active 108 Medical Ambulances",
            min_value=1,
            max_value=len(MEDICAL_AMBULANCE_FLEET),
            value=st.session_state.evp_fleet_count,
            key="home_evp_fleet_slider"
        )
        if fleet_n != st.session_state.evp_fleet_count:
            st.session_state.evp_fleet_count = fleet_n
            st.rerun()

        extra_cnt = len(st.session_state.extra_medical_dispatches)
        if st.button("➕ Dispatch Extra 108 Ambulance", use_container_width=True, key="home_dispatch_extra"):
            extra_templates = [
                ("cbe_04", "hosp_ramakrishna", "108-EX-01 (Airport ICU)", "Emergency Transfer", "#22D3EE"),
                ("cbe_16", "hosp_kg", "108-EX-02 (Kuniyamuthur)", "Cardiac Emergency", "#F43F5E"),
                ("cbe_09", "hosp_royalcare", "108-EX-03 (Singanallur)", "Trauma Support", "#84CC16"),
            ]
            tpl = extra_templates[extra_cnt % len(extra_templates)]
            st.session_state.extra_medical_dispatches.append({
                "unit_key": f"extra_{extra_cnt + 1}",
                "vehicle_id": tpl[2],
                "case_type": tpl[3],
                "patient_priority": "P0 - STAT",
                "vehicle_type": "108_ambulance",
                "origin_id": tpl[0],
                "destination_id": tpl[1],
                "route_color": tpl[4],
                "phase_offset": (0.12 * (extra_cnt + 1)) % 0.8,
                "step_rate": 0.08,
            })
            st.session_state.evp_active = True
            st.rerun()

        if extra_cnt > 0:
            if st.button(f"Clear Extra Units ({extra_cnt})", use_container_width=True, key="home_clear_extra"):
                st.session_state.extra_medical_dispatches = []
                st.rerun()

    st.divider()
    st.markdown(
        """
        **Pages Navigation:**
        - 🏠 **Home:** Coimbatore Traffic Command Center
        - 🏠 **Page 1:** Executive Overview
        - 🔍 **Page 2:** Traffic Explorer
        - 🤖 **Page 3:** AI Prediction (15/30/60m Live)
        - 🚨 **Page 4:** Congestion Analysis
        - 🗺️ **Page 5:** Geospatial Analytics
        - 🤖 **Page 6:** Gemini AI Traffic Copilot
        - 📊 **Page 7:** Model Evaluation
        - 🚑 **Page 8:** Emergency Prioritization
        - 📹 **Page 9:** Vehicle Count & Helmet ANPR
        """
    )
    st.caption("Coimbatore Traffic Police & Smart City Telemetry Network")


# ── LIVE COMMAND CENTER FRAGMENT (AUTO-UPDATES WITHIN 5 SECONDS) ────
# When live_mode is True, st.fragment re-executes every `refresh_interval` seconds automatically.
interval_arg = st.session_state.refresh_interval if st.session_state.live_mode else None

@st.fragment(run_every=interval_arg)
def live_command_center():
    # Advance step automatically on each 5-second tick when live mode is active
    if st.session_state.live_mode:
        st.session_state.sim_step += 1
        if st.session_state.evp_active:
            nxt_p = st.session_state.evp_progress + 0.08
            st.session_state.evp_progress = 0.05 if nxt_p > 1.0 else round(nxt_p, 3)

    # Fetch instant snapshot with live ML predictions
    snap = get_live_telemetry_snapshot(st.session_state.sim_step)
    wall_clock = datetime.now().strftime("%H:%M:%S")
    fleet_snap = (
        get_live_ambulance_fleet(
            step_index=st.session_state.sim_step,
            active_count=st.session_state.evp_fleet_count,
            extra_dispatches=st.session_state.extra_medical_dispatches,
            live_nodes=snap["nodes"],
        )
        if st.session_state.evp_active
        else None
    )

    # ── LIVE STREAM STATUS HEADER BAR ───────────────────────────────
    st.markdown(
        f"""
        <div class='live-stream-bar'>
            <div style='display:flex; align-items:center; gap:0.8rem;'>
                <span class='live-stream-badge'><span class='live-pulse' style='background:#EF4444; box-shadow:0 0 8px #EF4444;'></span>LIVE 5S STREAM</span>
                <span style='color:#E2E8F0; font-size:0.85rem; font-weight:600;'>COIMBATORE ICCC TELEMETRY FEED</span>
                <span class='badge-brand' style='font-size:0.7rem;'>STEP #{snap['step_index']:,}</span>
            </div>
            <div style='display:flex; align-items:center; gap:1.2rem;'>
                <div class='live-timer-text'>SIM TIME: <span style='color:#00D4FF; font-weight:bold;'>{snap['timestamp_str']}</span></div>
                <div class='live-timer-text'>REFRESH: <span style='color:#10B981; font-weight:bold;'>{st.session_state.refresh_interval}s</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── TOP COMMAND HEADER ──────────────────────────────────────────
    st.markdown(
        f"""
        <div class='top-command-bar'>
            <div style='display:flex; align-items:center; gap:0.6rem;'>
                <span class='badge-brand'>ICCC-CBE 3.2</span>
                <span style='color:#64748B; font-size:0.8rem;'>COIMBATORE SMART CITY &bull; TN POLICE</span>
            </div>
            <div class='top-title'>Traffic Management Dashboard</div>
            <div style='display:flex; align-items:center; gap:1rem;'>
                <div style='font-size:0.8rem; color:#94A3B8;'>
                    <span class='live-pulse'></span>MONITORING &bull; {wall_clock} IST
                </div>
                <span class='badge-brand' style='border-color:#38BDF8; color:#38BDF8;'>SYSTEM ACTIVE</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── ROW 1: FOUR TOP KPI CARDS (DYNAMICALLY UPDATING) ────────────
    speed_diff = round(snap['avg_speed'] - 50.0, 1)
    speed_color = "#00C851" if snap['avg_speed'] >= 45 else ("#FACC15" if snap['avg_speed'] >= 30 else "#EF4444")
    speed_arrow = "&#9650;" if speed_diff >= 0 else "&#9660;"
    diff_text = f"{abs(speed_diff)} km/h above norm" if speed_diff >= 0 else f"{abs(speed_diff)} km/h below posted limit"

    st.markdown(
        f"""
        <div class='kpi-row-grid'>
            <div class='cmd-kpi-card' style='border-top: 3px solid {speed_color};'>
                <div class='cmd-kpi-title'>Average Network Speed</div>
                <div style='display:flex; align-items:baseline; justify-content:space-between;'>
                    <div class='cmd-kpi-val' style='color:{speed_color};'>{snap['avg_speed']} <span style='font-size:1.1rem; color:#94A3B8;'>km/h</span></div>
                    <div style='color:{speed_color}; font-size:1.3rem; font-weight:bold;'>{speed_arrow}</div>
                </div>
                <div class='cmd-kpi-sub' style='color:{speed_color};'>{diff_text}</div>
            </div>
            <div class='cmd-kpi-card' style='border-top: 3px solid #00C851;'>
                <div class='cmd-kpi-title'>Traffic Volume Rate</div>
                <div style='display:flex; align-items:baseline; justify-content:space-between;'>
                    <div class='cmd-kpi-val' style='color:#00C851;'>{snap['volume']:,} <span style='font-size:1rem; color:#94A3B8;'>veh/hr</span></div>
                    <div style='color:#00C851; font-size:1.3rem; font-weight:bold;'>&#9650;</div>
                </div>
                <div class='cmd-kpi-sub' style='color:#00C851;'>Gandhipuram-Avinashi sensor sweep</div>
            </div>
            <div class='cmd-kpi-card' style='border-top: 3px solid #FF1744;'>
                <div class='cmd-kpi-title'>Active Congestion Alerts</div>
                <div style='display:flex; align-items:baseline; justify-content:space-between;'>
                    <div class='cmd-kpi-val' style='color:#FF1744;'>{snap['active_alerts']} <span style='font-size:1rem; color:#94A3B8;'>Active</span></div>
                    <div style='background:#FF174422; color:#FF1744; border-radius:4px; padding:2px 6px; font-size:0.75rem; font-weight:bold;'>LIVE</div>
                </div>
                <div class='cmd-kpi-sub' style='color:#EF4444;'>Bottlenecks detected at junctions</div>
            </div>
            <div class='cmd-kpi-card' style='border-top: 3px solid #FF8C00;'>
                <div class='cmd-kpi-title'>Travel Time Index (TTI)</div>
                <div style='display:flex; align-items:baseline; justify-content:space-between;'>
                    <div class='cmd-kpi-val' style='color:#FF8C00;'>{snap['tti']} <span style='font-size:1rem; color:#94A3B8;'>Index</span></div>
                    <span style='background:#FF8C0022; color:#FF8C00; border-radius:4px; padding:2px 6px; font-size:0.75rem; font-weight:bold;'>{'CONGESTED' if snap['tti']>1.4 else 'NORMAL'}</span>
                </div>
                <div class='cmd-kpi-sub' style='color:#FB923C;'>Peak corridor delay multiplier</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── LIVE MULTI-AMBULANCE MEDICAL EMERGENCY FLEET STRIP ──────────
    if fleet_snap and fleet_snap["ambulances"]:
        ambs = fleet_snap["ambulances"]
        cards_html = ""
        for amb in ambs:
            rc = amb.get("route_color", "#00D4FF")
            short_id = amb["vehicle_id"].split(" ")[0]
            cards_html += (
                f"<div style='flex:1 1 220px; background:#0A1B2E; border:1px solid {rc}55; "
                f"border-left:4px solid {rc}; border-radius:7px; padding:0.45rem 0.7rem;'>"
                f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
                f"<span style='font-size:0.8rem; font-weight:800; color:#F8FAFC;'>🚑 {short_id} &bull; "
                f"<span style='color:{rc};'>{amb['case_type']}</span></span>"
                f"<span style='background:{rc}22; color:{rc}; border-radius:4px; padding:1px 5px; font-size:0.65rem; font-weight:800;'>{amb['progress_pct']}%</span>"
                f"</div>"
                f"<div style='font-size:0.72rem; color:#CBD5E1; margin-top:0.15rem;'>"
                f"{amb['origin']['name'].split('/')[-1].strip()} &rarr; <b>{amb['destination']['name']}</b>"
                f"</div>"
                f"<div style='display:flex; justify-content:space-between; font-size:0.7rem; color:#94A3B8; margin-top:0.2rem;'>"
                f"<span>⚡ {amb['current_speed_kmh']} km/h</span>"
                f"<span style='color:#00D4FF;'>Next: <b>{amb['next_junction'].split('/')[-1].strip()}</b></span>"
                f"<span style='color:#10B981; font-weight:700;'>ETA {amb['remaining_eta_min']}m</span>"
                f"</div></div>"
            )

        st.markdown(
            f"""
            <div style='background:linear-gradient(90deg, #1E0B14 0%, #0A1D32 60%, #05262B 100%);
                        border:1px solid #EF444466; border-radius:8px; padding:0.5rem 0.75rem; margin:0.45rem 0 0.6rem;'>
                <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem; flex-wrap:wrap; gap:0.4rem;'>
                    <div style='display:flex; align-items:center; gap:0.55rem;'>
                        <span class='live-pulse' style='background:#EF4444;'></span>
                        <span style='color:#F8FAFC; font-size:0.78rem; font-weight:800; letter-spacing:0.4px;'>
                            LIVE 108 MEDICAL EMERGENCY FLEET ({fleet_snap['total_ambulances']} AMBULANCES EN ROUTE)
                        </span>
                    </div>
                    <div style='font-size:0.74rem; color:#00D4FF;'>
                        <b>{fleet_snap['total_signals_preempted']}</b> Junction Signals GREEN_LOCKED &bull; Avg <b>-{fleet_snap['avg_time_saved_min']} min</b> Saved
                    </div>
                </div>
                <div style='display:flex; gap:0.55rem; flex-wrap:wrap;'>
                    {cards_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── THREE-COLUMN MAIN GRID ──────────────────────────────────────
    col_left, col_mid, col_right = st.columns([4.4, 2.8, 2.8])

    # ═════════════════════════════════════════════════════════════════
    # COLUMN 1: LIVE TRAFFIC MAP (COIMBATORE) & CORRIDOR SPEEDS
    # ═════════════════════════════════════════════════════════════════
    with col_left:
        st.markdown(
            f"""
            <div class='cmd-panel-header' style='margin-bottom:0.3rem;'>
                <span>&#9989; Live Traffic Map &bull; Coimbatore City Corridors</span>
                <span style='color:#38BDF8; font-size:0.75rem;'>{len(snap['nodes'])} ITMS Junctions &bull; Live Predictions</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cbe_df = pd.DataFrame(snap["nodes"])
        fig_map = render_traffic_map(
            cbe_df,
            fleet_missions=fleet_snap["ambulances"] if fleet_snap else None,
        )
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})

        # Average Speed by Corridor with Dynamic Fill
        corr_html = ""
        for c in snap["corridors"]:
            bar_color = "#10B981" if c['speed'] >= 35 else ("#F59E0B" if c['speed'] >= 25 else "#EF4444")
            corr_html += f"""
            <div class='corridor-row'>
                <div class='corridor-meta'><span>{c['name']}</span><span style='color:{bar_color}; font-weight:bold;'>{c['speed']} km/h</span></div>
                <div class='corridor-track'><div class='corridor-fill' style='width:{c['pct']}%; background:{bar_color};'></div></div>
            </div>
            """

        st.markdown(
            f"""
            <div class='cmd-panel' style='margin-top:0.4rem;'>
                <div class='cmd-panel-header'>
                    <span>Live Average Speed by Corridor</span>
                    <span style='color:#94A3B8; font-size:0.75rem;'>Speed vs 50 km/h Limit</span>
                </div>
                {corr_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Status Pill Row
        evp_pill = (
            f"<div class='status-pill' style='color:#00D4FF; border-color:#00D4FF;'><span>🚑</span> {fleet_snap['total_ambulances']} Ambulances ({fleet_snap['total_signals_preempted']} Signals)</div>"
            if fleet_snap
            else "<div class='status-pill' style='color:#10B981; border-color:#059669;'><span>🚆</span> Railway Feeds Normal</div>"
        )
        st.markdown(
            f"""
            <div class='status-pill-row'>
                <div class='status-pill' style='color:#FACC15; border-color:#CA8A04;'>
                    <span>🚌</span> {snap['active_alerts'] * 3} Bus Delays (TNSTC)
                </div>
                <div class='status-pill' style='color:#EF4444; border-color:#DC2626;'>
                    <span>⚡</span> {snap['active_alerts']} Signal Alerts
                </div>
                {evp_pill}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ═════════════════════════════════════════════════════════════════
    # COLUMN 2: CCTV FEEDS, DUAL-WAVE CONGESTION TRENDS & INCIDENTS
    # ═════════════════════════════════════════════════════════════════
    with col_mid:
        st.markdown(
            """
            <div class='cmd-panel-header'>
                <span>&#128249; Live CCTV Feeds &bull; Coimbatore City</span>
                <span class='badge-brand' style='font-size:0.65rem;'>4 CHANNELS</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        n0_spd = snap['nodes'][4]['speed']   # Gandhipuram
        n1_spd = snap['nodes'][1]['speed']   # Hope College
        n2_spd = snap['nodes'][6]['speed']   # Ukkadam
        n3_spd = snap['nodes'][10]['speed']  # Saravanampatti

        st.markdown(
            f"""
            <div class='cctv-grid'>
                <div class='cctv-box' style='background: radial-gradient(circle, #1E293B 0%, #020617 100%); display:flex; align-items:center; justify-content:center;'>
                    <div style='text-align:center;'>
                        <div style='font-size:1.8rem; opacity:0.7;'>🛣️</div>
                        <div style='font-size:0.68rem; color:#94A3B8; font-weight:bold;'>Gandhipuram Flyover</div>
                    </div>
                    <div class='cctv-rec'><span class='live-pulse' style='background:#EF4444;'></span>REC</div>
                    <div class='cctv-overlay'><span>CAM-01</span><span>{n0_spd} KM/H</span></div>
                </div>
                <div class='cctv-box' style='background: radial-gradient(circle, #1E293B 0%, #020617 100%); display:flex; align-items:center; justify-content:center;'>
                    <div style='text-align:center;'>
                        <div style='font-size:1.8rem; opacity:0.7;'>🏢</div>
                        <div style='font-size:0.68rem; color:#94A3B8; font-weight:bold;'>Hope College / CIT</div>
                    </div>
                    <div class='cctv-rec'><span class='live-pulse' style='background:#EF4444;'></span>REC</div>
                    <div class='cctv-overlay'><span>CAM-02</span><span>{n1_spd} KM/H</span></div>
                </div>
                <div class='cctv-box' style='background: radial-gradient(circle, #1E293B 0%, #020617 100%); display:flex; align-items:center; justify-content:center;'>
                    <div style='text-align:center;'>
                        <div style='font-size:1.8rem; opacity:0.7;'>🌉</div>
                        <div style='font-size:0.68rem; color:#94A3B8; font-weight:bold;'>Ukkadam Flyover Jn</div>
                    </div>
                    <div class='cctv-rec'><span class='live-pulse' style='background:#EF4444;'></span>REC</div>
                    <div class='cctv-overlay'><span>CAM-03</span><span>{n2_spd} KM/H</span></div>
                </div>
                <div class='cctv-box' style='background: radial-gradient(circle, #1E293B 0%, #020617 100%); display:flex; align-items:center; justify-content:center;'>
                    <div style='text-align:center;'>
                        <div style='font-size:1.8rem; opacity:0.7;'>💻</div>
                        <div style='font-size:0.68rem; color:#94A3B8; font-weight:bold;'>Saravanampatti IT Hub</div>
                    </div>
                    <div class='cctv-rec'><span class='live-pulse' style='background:#EF4444;'></span>REC</div>
                    <div class='cctv-overlay'><span>CAM-04</span><span>{n3_spd} KM/H</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # YOLO + OpenCV CCTV Detection Summary Strip
        step_v = snap["step_index"]
        rush_f = snap["rush_intensity"]
        det_cars = int(14 + rush_f * 16 + (step_v % 5))
        det_bikes = int(18 + rush_f * 22 + ((step_v * 2) % 7))
        det_autos = int(7 + rush_f * 9 + (step_v % 4))
        det_buses = int(2 + (step_v % 3))
        det_trucks = int(1 + ((step_v + 1) % 3))
        det_density = min(98, int(28 + rush_f * 52 + (step_v % 6)))
        det_no_helmet = int(1 + (step_v % 3))
        det_fine_tot = det_no_helmet * 1000
        st.markdown(
            f"""
            <div style='background:#081628; border:1px solid #1E3A5F; border-radius:7px; padding:0.45rem 0.65rem; margin-top:0.45rem;'>
                <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:0.25rem;'>
                    <span style='font-size:0.72rem; font-weight:800; color:#00D4FF;'>🎯 YOLO + OpenCV CCTV Detection</span>
                    <span style='font-size:0.68rem; color:#F59E0B; font-weight:700;'>Density: {det_density}% &bull; 🪖 {det_no_helmet} No-Helmet (₹{det_fine_tot:,})</span>
                </div>
                <div style='display:flex; justify-content:space-between; font-size:0.7rem; color:#CBD5E1; flex-wrap:wrap; gap:0.3rem;'>
                    <span>🚗 {det_cars}</span>
                    <span>🏍️ {det_bikes}</span>
                    <span>🛺 {det_autos}</span>
                    <span>🚌 {det_buses}</span>
                    <span>🚚 {det_trucks}</span>
                    <a href='/Vehicle_Detection_YOLO' target='_self' style='color:#38BDF8; text-decoration:none; font-weight:700;'>YOLO Count & ANPR ➔</a>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Congestion Trends Dual Wave (This Week vs Last Week)
        st.markdown(
            f"""
            <div class='cmd-panel' style='margin-top:0.6rem; margin-bottom:0.4rem;'>
                <div class='cmd-panel-header'>
                    <span>Congestion Trends</span>
                    <span style='color:#38BDF8; font-size:0.7rem;'>Current Step: {snap['hour_label']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        hours = ["6 AM", "8 AM", "10 AM", "12 PM", "2 PM", "5 PM", "7 PM", "9 PM"]
        this_week = [120, int(310 + snap['rush_intensity'] * 60), 190, 170, 210, int(320 + snap['rush_intensity'] * 70), 240, 110]
        last_week = [140, 380, 230, 190, 240, 410, 290, 130]

        fig_trends = go.Figure()
        fig_trends.add_trace(go.Scatter(
            x=hours, y=this_week,
            name="This Week",
            mode="lines+markers",
            line=dict(color="#00D4FF", width=3, shape="spline"),
            marker=dict(size=6, color="#00D4FF"),
        ))
        fig_trends.add_trace(go.Scatter(
            x=hours, y=last_week,
            name="Last Week",
            mode="lines+markers",
            line=dict(color="#F59E0B", width=3, shape="spline"),
            marker=dict(size=6, color="#F59E0B"),
        ))
        fig_trends.update_layout(
            height=180,
            margin=dict(l=25, r=10, t=10, b=25),
            paper_bgcolor="#091524",
            plot_bgcolor="#091524",
            xaxis=dict(gridcolor="#162E4A", tickfont=dict(size=9, color="#94A3B8")),
            yaxis=dict(gridcolor="#162E4A", tickfont=dict(size=9, color="#94A3B8")),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(size=9, color="#CBD5E1"),
            ),
        )
        st.plotly_chart(fig_trends, use_container_width=True, config={"displayModeBar": False})

        # Incident Response Times
        st.markdown(
            f"""
            <div class='cmd-panel'>
                <div class='cmd-panel-header'>
                    <span>Incident Response Times</span>
                </div>
                <div style='display:grid; grid-template-columns:1fr 1fr 1fr; gap:0.4rem; text-align:center;'>
                    <div style='background:#0A1626; border:1px solid #162E4A; border-radius:6px; padding:0.5rem 0.2rem;'>
                        <div style='font-size:1.4rem; font-weight:800; color:#EF4444;'>{max(6, int(snap['delay_secs'] / 8))} <span style='font-size:0.75rem;'>min</span></div>
                        <div style='font-size:0.65rem; color:#94A3B8;'>Avg Patrol</div>
                    </div>
                    <div style='background:#0A1626; border:1px solid #162E4A; border-radius:6px; padding:0.5rem 0.2rem;'>
                        <div style='font-size:1.4rem; font-weight:800; color:#F59E0B;'>{max(10, int(snap['delay_secs'] / 5))} <span style='font-size:0.75rem;'>min</span></div>
                        <div style='font-size:0.65rem; color:#94A3B8;'>Clearance Time</div>
                    </div>
                    <div style='background:#0A1626; border:1px solid #162E4A; border-radius:6px; padding:0.5rem 0.2rem;'>
                        <div style='font-size:1.4rem; font-weight:800; color:#10B981;'>15%</div>
                        <div style='font-size:0.65rem; color:#94A3B8;'>Secondary Reduction</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ═════════════════════════════════════════════════════════════════
    # COLUMN 3: INCIDENT SUMMARY, GAUGES, WEATHER & AI FORECAST TILES
    # ═════════════════════════════════════════════════════════════════
    with col_right:
        st.markdown(
            f"""
            <div class='cmd-panel-header'>
                <span>Incident Summary &bull; Coimbatore</span>
                <span style='color:#EF4444; font-size:0.75rem; font-weight:bold;'>{snap['active_alerts']} ACTIVE</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Incident Summary Cards for Coimbatore
        st.markdown(
            f"""
            <div class='incident-card'>
                <div><span style='color:#EF4444; font-weight:bold;'>&#9632; Accident on Avinashi Rd (Near CIT)</span></div>
                <span style='color:#94A3B8; font-size:0.7rem;'>7 mins ago</span>
            </div>
            <div class='incident-card warn'>
                <div><span style='color:#F59E0B; font-weight:bold;'>&#9632; Flyover Work at Singanallur Jn</span></div>
                <span style='color:#94A3B8; font-size:0.7rem;'>Slow Moving</span>
            </div>
            <div class='incident-card caution'>
                <div><span style='color:#FACC15; font-weight:bold;'>&#9632; Heavy Traffic at Gandhipuram Jn</span></div>
                <span style='color:#94A3B8; font-size:0.7rem;'>Traffic En Route</span>
            </div>
            <div class='incident-card warn'>
                <div><span style='color:#F59E0B; font-weight:bold;'>&#9632; Water Logging at Lanka Corner</span></div>
                <span style='color:#94A3B8; font-size:0.7rem;'>Caution</span>
            </div>
            <div class='incident-card info'>
                <div><span style='color:#38BDF8; font-weight:bold;'>&#9632; Weather Alert: Rain in Saravanampatti</span></div>
                <span style='color:#94A3B8; font-size:0.7rem;'>Wet Roads</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Signal Performance Gauges
        st.markdown(
            """
            <div class='cmd-panel' style='margin-top:0.4rem;'>
                <div class='cmd-panel-header'>
                    <span>Signal Performance</span>
                    <span style='color:#38BDF8; font-size:0.7rem;'>ATCS AI Control</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        g1, g2 = st.columns(2)
        with g1:
            fig_g1 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=snap["delay_secs"],
                number={"suffix": "s", "font": {"size": 22, "color": "#FACC15"}},
                title={"text": "Intersection Delay", "font": {"size": 11, "color": "#94A3B8"}},
                gauge={
                    "axis": {"range": [0, 120], "tickwidth": 1, "tickcolor": "#1E3A5F"},
                    "bar": {"color": "#F59E0B"},
                    "steps": [
                        {"range": [0, 45], "color": "#064E3B"},
                        {"range": [45, 90], "color": "#78350F"},
                        {"range": [90, 120], "color": "#7F1D1D"},
                    ],
                },
            ))
            fig_g1.update_layout(height=125, margin=dict(l=10, r=10, t=25, b=5), paper_bgcolor="#091524")
            st.plotly_chart(fig_g1, use_container_width=True, config={"displayModeBar": False})

        with g2:
            fig_g2 = go.Figure(go.Indicator(
                mode="gauge+number",
                value=snap["signal_efficiency"],
                number={"suffix": "%", "font": {"size": 22, "color": "#10B981"}},
                title={"text": "Signal Efficiency", "font": {"size": 11, "color": "#94A3B8"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#1E3A5F"},
                    "bar": {"color": "#10B981"},
                    "steps": [
                        {"range": [0, 50], "color": "#7F1D1D"},
                        {"range": [50, 75], "color": "#78350F"},
                        {"range": [75, 100], "color": "#064E3B"},
                    ],
                },
            ))
            fig_g2.update_layout(height=125, margin=dict(l=10, r=10, t=25, b=5), paper_bgcolor="#091524")
            st.plotly_chart(fig_g2, use_container_width=True, config={"displayModeBar": False})

        # Weather & Roadway Throughput Card
        st.markdown(
            """
            <div class='cmd-panel' style='margin-top:0.4rem;'>
                <div class='cmd-panel-header'>
                    <span>Weather & Conditions &bull; Coimbatore</span>
                    <span style='color:#38BDF8; font-size:0.75rem;'>Weather Radar</span>
                </div>
                <div style='display:flex; justify-content:space-between; align-items:center;'>
                    <div style='display:flex; align-items:center; gap:0.6rem;'>
                        <span style='font-size:2rem;'>🌧️</span>
                        <div>
                            <div style='font-size:1.3rem; font-weight:800; color:#E2E8F0;'>26&deg;C / 78&deg;F</div>
                            <div style='font-size:0.7rem; color:#94A3B8;'>Monsoon Showers &bull; Wet Surface</div>
                        </div>
                    </div>
                    <div style='text-align:right;'>
                        <div style='font-size:0.75rem; color:#38BDF8; font-weight:bold;'>Humidity: 78%</div>
                        <div style='font-size:0.65rem; color:#94A3B8;'>Wind: 14 km/h WNW</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # AI Forecast Quick Tile for Hope College Junction
        hope_node = snap['nodes'][1]
        st.markdown(
            f"""
            <div class='cmd-panel' style='margin-top:0.4rem;'>
                <div class='cmd-panel-header'>
                    <span>🤖 AI Forecast &bull; Hope College Jn</span>
                    <span style='color:#00D4FF; font-size:0.7rem;'>XGBoost Live</span>
                </div>
                <div style='display:grid; grid-template-columns:1fr 1fr 1fr; gap:0.4rem; text-align:center;'>
                    <div class='live-prediction-pill'>
                        <div style='font-size:0.68rem; color:#94A3B8;'>+15 Min</div>
                        <div style='font-size:1.1rem; font-weight:bold; color:#00D4FF;'>{hope_node['pred_15m']} <span style='font-size:0.65rem;'>km/h</span></div>
                        <div style='font-size:0.65rem; color:#CBD5E1;'>{hope_node['forecast_15_label']}</div>
                    </div>
                    <div class='live-prediction-pill'>
                        <div style='font-size:0.68rem; color:#94A3B8;'>+30 Min</div>
                        <div style='font-size:1.1rem; font-weight:bold; color:#F59E0B;'>{hope_node['pred_30m']} <span style='font-size:0.65rem;'>km/h</span></div>
                        <div style='font-size:0.65rem; color:#CBD5E1;'>{hope_node['forecast_30_label']}</div>
                    </div>
                    <div class='live-prediction-pill'>
                        <div style='font-size:0.68rem; color:#94A3B8;'>+60 Min</div>
                        <div style='font-size:1.1rem; font-weight:bold; color:#EF4444;'>{hope_node['pred_60m']} <span style='font-size:0.65rem;'>km/h</span></div>
                        <div style='font-size:0.65rem; color:#CBD5E1;'>{hope_node['forecast_60_label']}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Render the active live fragment
live_command_center()

# ── GEMINI AI ICCC COPILOT COMMAND MODULE ───────────────────────────
st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
with st.expander("🤖 Gemini AI Traffic Copilot • Real-Time Command Assistant", expanded=True):
    # Header status badge
    copilot_key_active = is_gemini_available()
    st_c1, st_c2 = st.columns([3, 1])
    with st_c1:
        if copilot_key_active:
            st.markdown("<span style='color:#10B981; font-weight:bold; font-size:0.85rem;'>🟢 Live Google Gemini API Connected (gemini-1.5-flash)</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span style='color:#F59E0B; font-weight:bold; font-size:0.85rem;'>🟡 Coimbatore Traffic AI Copilot Active (Enter API Key in sidebar for live Gemini cloud LLM)</span>", unsafe_allow_html=True)
    with st_c2:
        st.markdown(
            "<div style='text-align:right;'><a href='/AI_Insights' target='_self' style='color:#00D4FF; font-size:0.8rem; text-decoration:none;'>Full Copilot Page ➔</a></div>",
            unsafe_allow_html=True
        )

    # Initialize session history for home copilot
    if "home_copilot_history" not in st.session_state:
        st.session_state.home_copilot_history = []

    # Quick prompt scenario buttons
    st.markdown("<div style='font-size:0.75rem; color:#94A3B8; margin-bottom:0.2rem;'>QUICK QUESTIONS:</div>", unsafe_allow_html=True)
    qp1, qp2, qp3, qp4 = st.columns(4)
    quick_q = None
    if qp1.button("🛫 Route to Airport", use_container_width=True, key="hq_airport"):
        quick_q = "What is the quickest route to Coimbatore Airport during evening traffic?"
    if qp2.button("⚡ Avinashi Diversion", use_container_width=True, key="hq_avinashi"):
        quick_q = "How should we reroute traffic to avoid Avinashi Road and Peelamedu bottlenecks?"
    if qp3.button("🚦 Signal Timing Plan", use_container_width=True, key="hq_signal"):
        quick_q = "What dynamic signal timing adjustments are recommended for Gandhipuram and Lakshmi Mills?"
    if qp4.button("📢 Tamil Traffic Alert", use_container_width=True, key="hq_tamil"):
        quick_q = "Generate a public traffic advisory in Tamil and English for Trichy Road."

    # Question Input Form
    with st.form("home_gemini_form", clear_on_submit=False):
        f_col1, f_col2, f_col3 = st.columns([3, 1, 1])
        with f_col1:
            user_input = st.text_input(
                "Ask a question to Gemini Copilot",
                placeholder="Ask about routes, junctions, signal timing, diversions, or AI predictions...",
                label_visibility="collapsed",
                value=quick_q or ""
            )
        with f_col2:
            submit_ask = st.form_submit_button("💬 Ask Copilot", use_container_width=True, type="primary")
        with f_col3:
            submit_briefing = st.form_submit_button("📋 Live Briefing", use_container_width=True)

    # Process query
    active_prompt = quick_q or (user_input.strip() if submit_ask and user_input.strip() else None)

    if active_prompt:
        with st.spinner("AI Copilot analyzing query & telemetry..."):
            snap = get_live_telemetry_snapshot()
            ctx = {
                "city": "Coimbatore, Tamil Nadu",
                "network_avg_speed": snap["avg_speed"],
                "active_alerts": snap["active_alerts"],
                "monitored_junctions": len(snap["nodes"]),
                "step": snap["step_index"],
                "timestamp": snap["timestamp_str"]
            }
            ans = query_gemini(active_prompt, context=ctx)
            st.session_state.home_copilot_history.insert(0, {"question": active_prompt, "answer": ans})

    elif submit_briefing:
        with st.spinner("Generating live situational briefing..."):
            snap = get_live_telemetry_snapshot()
            briefing = generate_traffic_situation_report(snap)
            st.session_state.home_copilot_history.insert(0, {
                "question": "Executive Traffic Situation Briefing (Live)",
                "answer": briefing
            })

    # Display results
    if st.session_state.home_copilot_history:
        for i, item in enumerate(st.session_state.home_copilot_history[:3]):
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #1E3A5F; border-left:4px solid #00D4FF; border-radius:6px; padding:1rem; margin-top:0.6rem;'>
                    <div style='font-size:0.85rem; font-weight:bold; color:#38BDF8; margin-bottom:0.4rem;'>👤 Question: {item['question']}</div>
                    <div style='color:#E2E8F0; line-height:1.7; font-size:0.88rem;'>{item['answer']}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        if len(st.session_state.home_copilot_history) > 1:
            if st.button("🗑️ Clear Responses", key="clear_home_history"):
                st.session_state.home_copilot_history = []
                st.rerun()
    else:
        st.markdown(
            "<div style='font-size:0.8rem; color:#64748B; padding:0.5rem 0;'>Type any traffic question above or click one of the quick scenario buttons to get an immediate answer.</div>",
            unsafe_allow_html=True
        )

st.markdown(
    """
    <div style='text-align:center; padding: 0.8rem 0 0.2rem; font-size:0.75rem; color:#64748B;'>
        Coimbatore Smart City Traffic Management Dashboard &bull; Live Telemetry Feed (5s Polling) &bull; XGBoost & Random Forest Models Active
    </div>
    """,
    unsafe_allow_html=True,
)
