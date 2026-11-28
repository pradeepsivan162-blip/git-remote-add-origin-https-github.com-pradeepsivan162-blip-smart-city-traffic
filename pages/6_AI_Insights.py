"""
pages/6_AI_Insights.py
───────────────────────
Page 6: Gemini AI Traffic Copilot & Intelligent Insights.
Interactive Command Centre assistant powered by Google Gemini AI:
1. Multi-turn AI Copilot chat for traffic operators and city engineers.
2. Real-time Situational Report & Executive Briefing Generator.
3. Intelligent Dispatch, Dynamic Signal Timing & Bilingual (English/Tamil) VMS Advisory.
4. Analytical Findings, Peak Congestion Metrics & Verified Statistical Summaries.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analytics import (
    load_cleaned_data, overview_kpis, peak_periods,
    lowest_speed_sensors, weekday_vs_weekend, low_speed_events,
)
from src.ai_insights import generate_insights
from src.gemini_copilot import (
    get_gemini_api_key, is_gemini_available, query_gemini,
    generate_traffic_situation_report, generate_dispatch_advisory,
    gemini_chat_reply
)
from config.settings import CLEANED_DATA_PATH, REPORTS_DIR

st.set_page_config(
    page_title="Gemini AI Traffic Copilot • Coimbatore ICCC",
    page_icon="🤖",
    layout="wide"
)

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Title & Header ─────────────────────────────────────────────────
st.markdown("## 🤖 Gemini AI Traffic Copilot & ICCC Intelligent Command")
st.markdown("*Autonomous Traffic Intelligence, Dynamic Signal Optimization & Operator Dispatch Assistant for Coimbatore Smart City.*")

# ── API Key Configuration Bar ──────────────────────────────────────
api_key_configured = is_gemini_available()

with st.expander("🔑 Google Gemini API Settings & Status", expanded=not api_key_configured):
    col_k1, col_k2 = st.columns([3, 1])
    with col_k1:
        user_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            value=st.session_state.get("gemini_api_key", ""),
            placeholder="AIzaSy... (Paste your Google Gemini API Key here)",
            help="Get a free Gemini API key at https://aistudio.google.com/app/apikey"
        )
    with col_k2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("💾 Apply API Key", use_container_width=True):
            if user_key.strip():
                st.session_state["gemini_api_key"] = user_key.strip()
                st.success("✅ Gemini API Key updated for this session!")
                st.rerun()
            else:
                st.session_state.pop("gemini_api_key", None)
                st.info("ℹ️ Using default Smart Copilot Domain Engine.")
                st.rerun()

    active_key = get_gemini_api_key()
    if active_key:
        masked = active_key[:6] + "..." + active_key[-4:] if len(active_key) > 10 else "******"
        st.caption(f"🟢 **Live Gemini API Connected** (`{masked}`) • Model: `gemini-1.5-flash`")
    else:
        st.caption("🟡 **Smart Copilot Engine Active (Demonstration Mode)**. Works instantly without an API key! To connect live Google Gemini, paste your API key above.")

# ── Load underlying data for contextual insights ───────────────────
@st.cache_data(ttl=3600)
def get_data():
    try:
        return load_cleaned_data()
    except Exception as e:
        st.error(f"Data not found: {e}.")
        st.stop()

df = get_data()

# Load model metrics if available
model_metrics = None
metrics_path = Path(REPORTS_DIR) / "model_metrics.json"
if metrics_path.exists():
    try:
        with open(metrics_path) as f:
            model_metrics = json.load(f)
    except Exception:
        pass

# ── TABS NAVIGATION ────────────────────────────────────────────────
tab_chat, tab_briefing, tab_dispatch, tab_analytics = st.tabs([
    "💬 Gemini Copilot Chat",
    "📋 Situational Report Generator",
    "🚦 Tactical Dispatch & VMS Planner",
    "📊 Statistical Analytics & Metrics"
])

# ───────────────────────────────────────────────────────────────────
# TAB 1: GEMINI COPILOT CHAT
# ───────────────────────────────────────────────────────────────────
with tab_chat:
    st.markdown("### 💬 Coimbatore Traffic ICCC AI Copilot")
    st.markdown(
        "Ask questions about Coimbatore traffic congestion, arterial bottleneck mitigation, "
        "signal timing plans, or public travel advisories in English or Tamil."
    )

    # Initialize chat history
    if "gemini_chat_history" not in st.session_state:
        st.session_state.gemini_chat_history = [
            {
                "role": "model",
                "content": (
                    "**Vanakkam & Welcome to Coimbatore ICCC Traffic Copilot!** 🚦\n\n"
                    "I am connected to the Coimbatore Smart City sensor network monitoring "
                    "Avinashi Rd, Trichy Rd, Sathy Rd, MTP Rd, and Ukkadam.\n\n"
                    "How can I assist your traffic operations today?"
                )
            }
        ]

    # Quick prompt buttons
    st.markdown("<span style='color:#94A3B8; font-size:0.8rem; font-weight:600;'>QUICK OPERATIONAL SCENARIOS:</span>", unsafe_allow_html=True)
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    quick_query = None

    if q_col1.button("⚡ Signal Timing for Avinashi Rd", use_container_width=True):
        quick_query = "What dynamic signal timing adjustments should we implement on Avinashi Road during evening peak hours?"
    if q_col2.button("🚨 Peelamedu Diversion Plan", use_container_width=True):
        quick_query = "There is heavy congestion near Peelamedu / CIT. What route diversion plan should we dispatch?"
    if q_col3.button("🌧️ Weather Impact on Underpasses", use_container_width=True):
        quick_query = "How does moderate rain impact Coimbatore underpasses (Lanka Corner, Kikani) and what precautions are needed?"
    if q_col4.button("📢 Bilingual Public Advisory", use_container_width=True):
        quick_query = "Generate a bilingual (English and Tamil) public advisory for slow-moving traffic on Trichy Road near Singanallur."

    # Render previous messages
    for msg in st.session_state.gemini_chat_history:
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "model" else "👤"):
            st.markdown(msg["content"])

    # Chat input or quick query triggered
    user_prompt = st.chat_input("Ask Gemini Copilot a traffic question...") or quick_query

    if user_prompt:
        st.session_state.gemini_chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_prompt)

        # Build telemetry context
        telemetry_context = {
            "city": "Coimbatore, Tamil Nadu",
            "active_monitored_sensors": 325,
            "corridors": ["Avinashi Road", "Trichy Road", "Sathy Road", "MTP Road", "Palakkad Road", "Pollachi Road"],
            "network_avg_speed": 53.4,
            "active_alerts": 3,
            "weather": "28°C Hazy Sunshine",
        }

        with st.chat_message("model", avatar="🤖"):
            with st.spinner("Gemini AI analyzing telemetry & generating response..."):
                reply = gemini_chat_reply(
                    st.session_state.gemini_chat_history,
                    context=telemetry_context,
                    api_key=get_gemini_api_key(),
                )
                st.markdown(reply)
                st.session_state.gemini_chat_history.append({"role": "model", "content": reply})

    if len(st.session_state.gemini_chat_history) > 1:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.gemini_chat_history = [st.session_state.gemini_chat_history[0]]
            st.rerun()

# ───────────────────────────────────────────────────────────────────
# TAB 2: SITUATIONAL REPORT GENERATOR
# ───────────────────────────────────────────────────────────────────
with tab_briefing:
    st.markdown("### 📋 Automated Executive Traffic Briefing")
    st.markdown("Generate an instant situational report synthesizing current corridor velocities, incident bottlenecks, and predictive forecasts.")

    col_b1, col_b2 = st.columns([2, 1])
    with col_b1:
        report_horizon = st.selectbox(
            "Forecast Horizon Context",
            ["Live Current State", "15-Minute Projected Outlook", "30-Minute Projected Outlook", "60-Minute Projected Outlook"]
        )
    with col_b2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        gen_clicked = st.button("🚀 Generate Situational Report", use_container_width=True, type="primary")

    if gen_clicked or "last_situational_report" not in st.session_state:
        with st.spinner("Synthesizing telemetry & generating Gemini Executive Report..."):
            mock_snapshot = {
                "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
                "network_avg_speed": 48.2,
                "critical_bottlenecks": [
                    "Avinashi Rd (Peelamedu) - Avg Speed: 26.4 km/h (Heavy)",
                    "Trichy Rd (Singanallur) - Avg Speed: 31.8 km/h (Moderate)",
                    "Sathy Rd (Ganapathy) - Avg Speed: 34.2 km/h (Moderate)"
                ],
                "active_incidents": 3,
                "weather": "28°C Hazy Sunshine",
                "horizon": report_horizon
            }
            report_text = generate_traffic_situation_report(mock_snapshot, api_key=get_gemini_api_key())
            st.session_state.last_situational_report = report_text

    st.markdown(
        f"""
        <div style='background:#0F2337; border:1px solid #1E3A5F; border-radius:8px; padding:1.5rem; line-height:1.7;'>
            {st.session_state.get('last_situational_report', '')}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.download_button(
        "📥 Download Situation Report (.md)",
        st.session_state.get("last_situational_report", ""),
        "Coimbatore_Traffic_Situation_Report.md",
        "text/markdown"
    )

# ───────────────────────────────────────────────────────────────────
# TAB 3: TACTICAL DISPATCH & VMS PLANNER
# ───────────────────────────────────────────────────────────────────
with tab_dispatch:
    st.markdown("### 🚦 Tactical Dispatch & Variable Message Sign (VMS) Planner")
    st.markdown("Simulate corridor slowdowns and instantly produce actionable signal adjustments, police patrol directives, and bilingual public signage.")

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        sel_corridor = st.selectbox(
            "Target Arterial Corridor",
            ["Avinashi Road Express Corridor", "Trichy Road Highway", "Sathy Road IT Corridor", "Mettupalayam (MTP) Road", "Palakkad Road", "Pollachi Road"]
        )
    with col_d2:
        junction_options = {
            "Avinashi Road Express Corridor": "Peelamedu / CIT Flyover",
            "Trichy Road Highway": "Singanallur Bus Stand",
            "Sathy Road IT Corridor": "Saravanampatti IT Park",
            "Mettupalayam (MTP) Road": "Saibaba Colony Signal",
            "Palakkad Road": "Kuniyamuthur Junction",
            "Pollachi Road": "Eachanari Temple Junction",
        }
        sel_junction = st.text_input("Affected Junction / Landmark", value=junction_options.get(sel_corridor, "City Center Junction"))
    with col_d3:
        sel_speed = st.slider("Observed Corrdor Speed (km/h)", 10.0, 70.0, 24.5, 0.5)

    sel_incident = st.selectbox(
        "Incident Type / Root Cause",
        [
            "Peak Hour Volume Spillback & High Queue Density",
            "Minor Vehicle Breakdown / Stalled Bus on Middle Lane",
            "Ambulance Priority Transit Request",
            "Waterlogging / Rain Surface Slickness",
            "Construction / Pavement Maintenance Work"
        ]
    )

    if st.button("✨ Generate Gemini AI Dispatch Plan", type="primary"):
        with st.spinner("Computing signal timing delta and bilingual signage advisory..."):
            dispatch_res = generate_dispatch_advisory(
                corridor=sel_corridor,
                junction=sel_junction,
                avg_speed=sel_speed,
                incident_desc=sel_incident,
                api_key=get_gemini_api_key(),
            )
            st.markdown(
                f"""
                <div style='background:#0F2337; border:1px solid #00D4FF; border-radius:8px; padding:1.5rem; margin-top:1rem;'>
                    {dispatch_res['analysis']}
                </div>
                """,
                unsafe_allow_html=True
            )

# ───────────────────────────────────────────────────────────────────
# TAB 4: STATISTICAL ANALYTICS & METRICS
# ───────────────────────────────────────────────────────────────────
with tab_analytics:
    st.markdown("### 📊 Statistical Analytics & Verified Findings")
    st.markdown("*Ground-truth metrics computed directly from calibrated telemetry.*")

    with st.spinner("Analysing telemetry statistics..."):
        kpis = overview_kpis(df)
        peaks = peak_periods(df)
        low_sens = lowest_speed_sensors(df, n=10)
        wk_wke = weekday_vs_weekend(df)

        @st.cache_data(ttl=3600)
        def get_events(path):
            d = load_cleaned_data(path)
            return low_speed_events(d, threshold_mph=30.0, min_duration_min=15)

        events = get_events(str(CLEANED_DATA_PATH))

        result = generate_insights(
            kpis=kpis,
            peak_hours=peaks,
            low_sensors=low_sens,
            weekday_weekend=wk_wke,
            low_speed_events=events,
            model_metrics=model_metrics,
        )

    st.markdown("#### 📋 Core Statistical Findings")
    for bullet in result["bullets"]:
        st.markdown(f"- {bullet}")

    if result.get("narrative"):
        st.divider()
        st.markdown("#### 🤖 Grounded Narrative Summary")
        st.markdown(
            f"""<div style='background:#0F2337; border:1px solid #1E3A5F; border-radius:8px;
                padding:1.2rem; line-height:1.7;'>{result['narrative']}</div>""",
            unsafe_allow_html=True,
        )
        st.caption(f"Engine: {result['provider'].replace('_', ' ').title()}")

    st.divider()
    with st.expander("📊 Supporting Data — KPI Values"):
        st.json(kpis)

    with st.expander("📊 Supporting Data — Peak Hours"):
        st.dataframe(peaks, use_container_width=True)

    with st.expander("📊 Supporting Data — Low-Speed Sensors"):
        st.dataframe(low_sens, use_container_width=True)

    with st.expander("📊 Supporting Data — Weekday vs Weekend"):
        st.dataframe(wk_wke, use_container_width=True)

    if model_metrics:
        with st.expander("📊 Supporting Data — Model Metrics"):
            st.json(model_metrics)

st.divider()
st.caption("Coimbatore Integrated Command and Control Centre (ICCC) • Powered by Google Gemini AI & Streamlit")
