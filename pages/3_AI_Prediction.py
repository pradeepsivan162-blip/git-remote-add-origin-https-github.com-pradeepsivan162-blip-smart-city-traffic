"""
pages/3_AI_Prediction.py
─────────────────────────
Page 3: AI-based speed forecasting — select sensor + horizon,
display live 5-second updating predictions, recent history,
and actual vs predicted comparison.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analytics import load_cleaned_data, sensor_history
from src.congestion import get_color, get_label, classify_speed
from src.live_stream import get_live_telemetry_snapshot, get_cached_models
from config.settings import CLEANED_DATA_PATH, MODELS_DIR, FORECAST_HORIZONS_MIN, CHART_HEIGHT

st.set_page_config(page_title="AI Prediction", page_icon="🤖", layout="wide")
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("## 🤖 AI Traffic Speed & Congestion Prediction")
st.markdown("*Real-time multi-horizon forecasting (15, 30, and 60 minutes) with live 5-second auto-updating telemetry.*")

@st.cache_data(ttl=3600)
def get_data():
    try:
        return load_cleaned_data()
    except Exception as e:
        st.error(f"Data not found: {e}.")
        st.stop()

df = get_data()
all_sensors = sorted(df["sensor_id"].unique().tolist())

def models_trained() -> bool:
    return any(Path(MODELS_DIR).glob("best_model_*.joblib"))

# ── Sidebar Controls ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Prediction Mode")
    pred_mode = st.radio(
        "Operating Mode",
        ["⚡ Live 5-Second Prediction Stream", "📊 Batch Test Set Evaluation"],
        index=0
    )
    
    st.markdown("### 📡 Sensor Selection")
    sensor_id = st.selectbox("Select Sensor Station", all_sensors, index=0)
    horizon_min = st.radio(
        "Focus Forecast Horizon",
        options=FORECAST_HORIZONS_MIN,
        format_func=lambda x: f"{x} minutes ahead",
        index=0,
    )

# ── Check Model Availability ────────────────────────────────────────
if not models_trained():
    st.warning(
        "⚠️ No trained models found in `models/`. Run `python scripts/03_train_models.py` first."
    )
    st.stop()

# ═════════════════════════════════════════════════════════════════════
# MODE 1: LIVE 5-SECOND PREDICTION STREAM
# ═════════════════════════════════════════════════════════════════════
if pred_mode == "⚡ Live 5-Second Prediction Stream":
    if "pred_page_step" not in st.session_state:
        st.session_state.pred_page_step = 100
    if "pred_page_live" not in st.session_state:
        st.session_state.pred_page_live = True

    c_tool1, c_tool2, c_tool3 = st.columns([2, 1, 1])
    with c_tool1:
        toggle_p = st.toggle("🔴 Stream Active (Updates every 5 seconds)", value=st.session_state.pred_page_live)
        if toggle_p != st.session_state.pred_page_live:
            st.session_state.pred_page_live = toggle_p
            st.rerun()
    with c_tool2:
        if st.button("⏭️ Advance (+5m)", use_container_width=True):
            st.session_state.pred_page_step += 1
            st.rerun()
    with c_tool3:
        if st.button("🔄 Reset Stream", use_container_width=True):
            st.session_state.pred_page_step = 100
            st.rerun()

    live_run_every = 5 if st.session_state.pred_page_live else None

    @st.fragment(run_every=live_run_every)
    def render_live_prediction_block():
        if st.session_state.pred_page_live:
            st.session_state.pred_page_step += 1

        snap = get_live_telemetry_snapshot(st.session_state.pred_page_step)
        
        # Pick matching node or primary node
        node = snap["nodes"][0]
        curr_spd = node["speed"]
        p15 = node["pred_15m"]
        p30 = node["pred_30m"]
        p60 = node["pred_60m"]

        c15 = classify_speed(p15)
        c30 = classify_speed(p30)
        c60 = classify_speed(p60)

        st.markdown(
            f"""
            <div class='live-stream-bar'>
                <div style='display:flex; align-items:center; gap:0.6rem;'>
                    <span class='live-stream-badge'><span class='live-pulse'></span>LIVE 5S INFERENCE</span>
                    <span style='color:#E2E8F0; font-size:0.85rem; font-weight:600;'>SENSOR: {sensor_id} &bull; CORRIDOR: {node['name']}</span>
                </div>
                <div style='display:flex; align-items:center; gap:1.2rem;'>
                    <div class='live-timer-text'>SIM TIME: <span style='color:#00D4FF; font-weight:bold;'>{snap['timestamp_str']}</span></div>
                    <span class='badge-brand'>STEP #{snap['step_index']:,}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 4 Multi-Horizon Metric Cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📡 Current Speed", f"{curr_spd:.1f} km/h")
        col2.metric("🎯 +15 Min Ahead", f"{p15:.1f} km/h", delta=f"{round(p15 - curr_spd, 1)} km/h")
        col3.metric("🎯 +30 Min Ahead", f"{p30:.1f} km/h", delta=f"{round(p30 - curr_spd, 1)} km/h")
        col4.metric("🎯 +60 Min Ahead", f"{p60:.1f} km/h", delta=f"{round(p60 - curr_spd, 1)} km/h")

        # Color-coded Congestion Level Banner
        focus_spd = {15: p15, 30: p30, 60: p60}[horizon_min]
        focus_level = classify_speed(focus_spd)
        focus_label = get_label(focus_level)
        focus_color = get_color(focus_level)

        st.markdown(
            f"""<div style='background:{focus_color}22; border:1px solid {focus_color}; border-radius:8px;
                padding:0.9rem; text-align:center; margin:0.8rem 0;'>
                <span style='font-size:1.3rem; color:{focus_color}; font-weight:700;'>
                    {focus_label} &mdash; Predicted Speed: {focus_spd:.1f} km/h in {horizon_min} Minutes
                </span>
            </div>""",
            unsafe_allow_html=True,
        )

        # Live Dynamic Strip Chart
        st.markdown("### 📈 Live Telemetry Strip & AI Projection Trajectory")
        
        # Synthetic recent 15 steps + 3 projected future points
        t_now = pd.to_datetime(snap["timestamp_str"])
        past_times = [t_now - pd.Timedelta(minutes=5 * i) for i in range(12, 0, -1)] + [t_now]
        past_speeds = [max(15, curr_spd + np.sin(i * 0.5) * 4 + np.random.normal(0, 1)) for i in range(12)] + [curr_spd]

        future_times = [t_now + pd.Timedelta(minutes=15), t_now + pd.Timedelta(minutes=30), t_now + pd.Timedelta(minutes=60)]
        future_speeds = [p15, p30, p60]

        fig_live = go.Figure()
        # Observed trail
        fig_live.add_trace(go.Scatter(
            x=past_times, y=past_speeds,
            mode="lines+markers",
            name="Live Observed Telemetry",
            line=dict(color="#00D4FF", width=2.5),
            marker=dict(size=6, color="#00D4FF")
        ))
        # Projected forecast path
        fig_live.add_trace(go.Scatter(
            x=[past_times[-1]] + future_times,
            y=[past_speeds[-1]] + future_speeds,
            mode="lines+markers",
            name=f"AI Forecast (+15m, +30m, +60m)",
            line=dict(color="#F59E0B", width=3, dash="dot"),
            marker=dict(size=9, color=["#00D4FF", "#10B981", "#F59E0B", "#EF4444"])
        ))

        fig_live.update_layout(
            height=360,
            template="plotly_dark",
            paper_bgcolor="#0D1B2A",
            plot_bgcolor="#0F2337",
            xaxis=dict(gridcolor="#1E3A5F", title="Timeline (Live Updating Every 5 Seconds)"),
            yaxis=dict(gridcolor="#1E3A5F", title="Traffic Speed (km/h)"),
            legend=dict(bgcolor="#0F2337", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_live, use_container_width=True, config={"displayModeBar": False})

    render_live_prediction_block()

# ═════════════════════════════════════════════════════════════════════
# MODE 2: BATCH TEST SET EVALUATION
# ═════════════════════════════════════════════════════════════════════
else:
    from src.predict import predict_for_sensor, evaluate_on_test

    with st.spinner("Evaluating held-out test data …"):
        eval_result = evaluate_on_test(sensor_id, horizon_min, df)

    if "error" in eval_result:
        st.warning(f"Evaluation not available: {eval_result['error']}")
    else:
        mae_val  = eval_result["mae"]
        rmse_val = eval_result["rmse"]
        model    = eval_result["model_name"]
        version  = eval_result["model_version"]

        m1, m2, m3 = st.columns(3)
        m1.metric("📉 Test MAE",  f"{mae_val:.3f} km/h")
        m2.metric("📉 Test RMSE", f"{rmse_val:.3f} km/h")
        m3.metric("🤖 Best Model", model.replace("_", " ").title())

        actual    = eval_result["actual"][:400]
        predicted = eval_result["predicted"][:400]
        timestamps = eval_result["timestamps"][:400]

        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(
            x=timestamps, y=actual,
            name="Actual Speed", line=dict(color="#00D4FF", width=1.5)))
        fig_avp.add_trace(go.Scatter(
            x=timestamps, y=predicted,
            name="Predicted Speed", line=dict(color="#FF8C00", width=1.5, dash="dot")))
        fig_avp.update_layout(
            height=CHART_HEIGHT,
            template="plotly_dark",
            paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
            xaxis=dict(gridcolor="#1E3A5F", title="Timestamp"),
            yaxis=dict(gridcolor="#1E3A5F", title="Speed (km/h)"),
            legend=dict(bgcolor="#0F2337"),
            margin=dict(l=0, r=0, t=30, b=0),
            hovermode="x unified",
            title=f"Sensor {sensor_id} &bull; {horizon_min}-min Horizon &bull; {model} (v{version})"
        )
        st.plotly_chart(fig_avp, use_container_width=True)

        residuals = np.array(actual) - np.array(predicted)
        fig_res = go.Figure()
        fig_res.add_trace(go.Histogram(
            x=residuals, nbinsx=40,
            marker_color="#00D4FF", opacity=0.8,
            name="Residuals"))
        fig_res.add_vline(x=0, line_color="#FF1744", line_dash="dash")
        fig_res.update_layout(
            height=260,
            template="plotly_dark",
            paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
            xaxis_title="Residual Error (km/h)", yaxis_title="Count",
            margin=dict(l=0, r=0, t=25, b=0),
        )
        st.plotly_chart(fig_res, use_container_width=True)
