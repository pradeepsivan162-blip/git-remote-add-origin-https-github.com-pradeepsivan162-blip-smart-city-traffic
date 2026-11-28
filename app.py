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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config.settings import APP_TITLE
from src.live_stream import get_live_telemetry_snapshot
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

# ── Safe Map Renderer Helper (Supports Plotly 6+, Plotly 5 & Fallbacks) ──
def render_traffic_map(map_df):
    """Safely render interactive map across all Plotly / Streamlit versions."""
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

    # Fetch instant snapshot with live ML predictions
    snap = get_live_telemetry_snapshot(st.session_state.sim_step)
    wall_clock = datetime.now().strftime("%H:%M:%S")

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
        fig_map = render_traffic_map(cbe_df)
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
        st.markdown(
            f"""
            <div class='status-pill-row'>
                <div class='status-pill' style='color:#FACC15; border-color:#CA8A04;'>
                    <span>🚌</span> {snap['active_alerts'] * 3} Bus Delays (TNSTC)
                </div>
                <div class='status-pill' style='color:#EF4444; border-color:#DC2626;'>
                    <span>⚡</span> {snap['active_alerts']} Signal Alerts
                </div>
                <div class='status-pill' style='color:#10B981; border-color:#059669;'>
                    <span>🚆</span> Railway Feeds Normal
                </div>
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
with st.expander("🤖 Gemini AI Traffic Copilot • Real-Time Command Assistant", expanded=False):
    g_col1, g_col2 = st.columns([3, 1])
    with g_col1:
        gemini_q = st.text_input(
            "Ask Gemini Copilot",
            placeholder="e.g. 'How should we reroute traffic around Peelamedu?' or 'Optimize signal timings for Avinashi Rd'",
            key="home_gemini_input"
        )
    with g_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        gen_briefing_btn = st.button("✨ Generate Incident Briefing", use_container_width=True, key="home_briefing_btn")

    if gemini_q:
        with st.spinner("Gemini AI Copilot analyzing query..."):
            ans = query_gemini(gemini_q)
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #00D4FF; border-radius:8px; padding:1.2rem; margin-top:0.5rem; line-height:1.7;'>
                    {ans}
                </div>
                """,
                unsafe_allow_html=True
            )
    elif gen_briefing_btn:
        with st.spinner("Generating live situational briefing..."):
            snap = get_live_telemetry_snapshot()
            briefing = generate_traffic_situation_report(snap)
            st.markdown(
                f"""
                <div style='background:#0B1E33; border:1px solid #00D4FF; border-radius:8px; padding:1.2rem; margin-top:0.5rem; line-height:1.7;'>
                    {briefing}
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.caption("💡 Powered by Google Gemini AI. Go to **Page 6: Gemini AI Traffic Copilot** for multi-turn chat, bilingual VMS dispatch generator, and detailed incident analytics.")

st.markdown(
    """
    <div style='text-align:center; padding: 0.8rem 0 0.2rem; font-size:0.75rem; color:#64748B;'>
        Coimbatore Smart City Traffic Management Dashboard &bull; Live Telemetry Feed (5s Polling) &bull; XGBoost & Random Forest Models Active
    </div>
    """,
    unsafe_allow_html=True,
)
