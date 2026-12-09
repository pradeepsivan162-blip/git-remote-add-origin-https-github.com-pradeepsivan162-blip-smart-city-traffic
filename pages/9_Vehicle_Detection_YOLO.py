"""
pages/9_Vehicle_Detection_YOLO.py
─────────────────────────────────
Page 9: Real-Time Vehicle Detection, Counting, Density Estimation & Movement Tracking.
Technology: Ultralytics YOLOv8 + OpenCV (cv2).

Supports:
1. Real CCTV Video Upload (.mp4, .avi, .mov, .mkv) with live frame-by-frame analysis.
2. Live CCTV Image / Frame Detection (cars, motorcycles, buses, trucks, autos).
3. Built-in Coimbatore 4-Lane CCTV Demo Stream for instant testing.
"""

import sys
import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.vehicle_detection import (
    TARGET_CLASSES,
    YOLOVehicleAnalyzer,
    generate_coimbatore_cctv_video,
)

st.set_page_config(
    page_title="YOLO + OpenCV Vehicle Detection • Coimbatore ICCC",
    page_icon="📹",
    layout="wide",
)

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("## 📹 Real-Time Vehicle Detection, Counting & Movement Tracking")
st.markdown(
    "*Powered by **Ultralytics YOLOv8 + OpenCV** — Detects **Cars, Motorcycles, Buses, Trucks & Autos**, "
    "counts CCTV line crossings, estimates **PCU Spatial Density**, and tracks **Vehicle Movement**.*"
)

# ── Sidebar Controls ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ YOLO + OpenCV Settings")
    engine_choice = st.selectbox(
        "Detection Engine",
        ["auto", "yolo", "opencv_mog2"],
        format_func=lambda x: {
            "auto": "Auto (YOLOv8 + OpenCV Fallback)",
            "yolo": "YOLOv8 Deep Learning (yolov8n.pt)",
            "opencv_mog2": "OpenCV MOG2 Motion + Centroid Tracker",
        }[x],
    )
    conf_thresh = st.slider("YOLO Confidence Threshold", 0.15, 0.80, 0.30, 0.05)
    enable_auto_hsv = st.toggle("🛺 Enable Auto-Rickshaw Classifier", value=True)
    tripwire_ratio = st.slider("Counting Tripwire Position (Y)", 0.30, 0.85, 0.62, 0.02)
    frame_stride = st.slider("Video Frame Stride", 1, 5, 2)
    max_frames = st.slider("Max Frames to Analyze", 30, 150, 75, 15)

    st.divider()
    st.markdown(
        "**Supported Classes:**\n"
        "- 🚗 Car (`PCU 1.0`)\n"
        "- 🏍️ Motorcycle (`PCU 0.5`)\n"
        "- 🛺 Auto-Rickshaw (`PCU 0.8`)\n"
        "- 🚌 Bus (`PCU 2.5`)\n"
        "- 🚚 Truck (`PCU 2.5`)"
    )

# ── Main Input Tabs ────────────────────────────────────────────────
tab_video, tab_image, tab_live_cam = st.tabs([
    "🎬 CCTV Video Detection & Counting",
    "🖼️ CCTV Frame / Photo Detection (YOLOv8)",
    "📡 Live Coimbatore CCTV Stream Simulator",
])


def _render_class_metrics(counts: dict, title_prefix: str = "") -> None:
    """Render 5-column breakdown for cars, motorcycles, buses, trucks, and autos."""
    icons = {"car": "🚗", "motorcycle": "🏍️", "bus": "🚌", "truck": "🚚", "auto": "🛺"}
    cols = st.columns(5)
    for idx, cls in enumerate(TARGET_CLASSES):
        cols[idx].metric(f"{icons[cls]} {title_prefix}{cls.title()}s", f"{counts.get(cls, 0):,}")


def _render_video_results(res: dict) -> None:
    """Display comprehensive CCTV video analysis metrics, frames, charts, and tracking table."""
    latest = res.get("latest_metrics", {})
    st.success(
        f"✅ Processed **{res['frames_processed']} frames** using **{res['engine_used']}**."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🔢 Total Crossed (Unique)", f"{res['unique_total_counted']:,}")
    k2.metric("📊 Avg Vehicle Density", f"{res['avg_density_score']}%", latest.get("density_level", "Moderate"))
    k3.metric("🔥 Peak Density", f"{res['peak_density_score']}%")
    k4.metric("⚡ Avg Tracked Speed", f"{res['avg_speed_kmh']} km/h")
    dirs = res.get("direction_counts", {})
    k5.metric("↕️ Flow Split", f"{dirs.get('Inbound', 0)} In / {dirs.get('Outbound', 0)} Out")

    st.markdown("#### 🚘 Vehicle Class Counts (Unique CCTV Line Crossings)")
    _render_class_metrics(res["unique_counts_by_class"])

    # Annotated Keyframes Gallery
    if res["preview_frames_rgb"]:
        st.markdown("#### 🎯 Annotated CCTV Tracking Keyframes (Bounding Boxes, Track IDs & Motion Trails)")
        frames = res["preview_frames_rgb"]
        g_cols = st.columns(min(3, len(frames)))
        for idx, frm in enumerate(frames[:3]):
            with g_cols[idx]:
                st.image(frm, caption=f"Tracked Keyframe #{idx + 1}", use_container_width=True)

        if len(frames) > 3:
            with st.expander("🖼️ View Additional Tracked Keyframes"):
                extra_cols = st.columns(min(3, len(frames) - 3))
                for idx, frm in enumerate(frames[3:6]):
                    extra_cols[idx].image(frm, caption=f"Tracked Keyframe #{idx + 4}", use_container_width=True)

    # Timeline Charts
    tl_df = res["timeline_df"]
    if not tl_df.empty:
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.markdown("#### 📈 Vehicle Density & Cumulative Count Over Time")
            fig_d = go.Figure()
            fig_d.add_trace(go.Scatter(
                x=tl_df["time_sec"], y=tl_df["density_score"],
                mode="lines+markers", name="Density Score (%)",
                line=dict(color="#FF8C00", width=3),
            ))
            fig_d.add_trace(go.Scatter(
                x=tl_df["time_sec"], y=tl_df["unique_total_counted"],
                mode="lines", name="Cumulative Counted",
                line=dict(color="#00D4FF", width=3),
                yaxis="y2",
            ))
            fig_d.update_layout(
                height=340, template="plotly_dark",
                paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
                xaxis=dict(title="Video Time (s)", gridcolor="#1E3A5F"),
                yaxis=dict(title="Density Score (%)", gridcolor="#1E3A5F"),
                yaxis2=dict(title="Unique Vehicles", overlaying="y", side="right"),
                legend=dict(orientation="h", y=1.12),
                margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig_d, use_container_width=True)

        with c_chart2:
            st.markdown("#### 📊 In-Frame Vehicle Mix by Class")
            cls_sums = {c.title(): int(tl_df[c].sum()) for c in TARGET_CLASSES}
            bar_df = pd.DataFrame({"Vehicle Class": list(cls_sums.keys()), "Detections": list(cls_sums.values())})
            fig_b = px.bar(
                bar_df, x="Vehicle Class", y="Detections",
                color="Vehicle Class",
                color_discrete_sequence=["#00D4FF", "#00C851", "#FF8C00", "#FF1744", "#FFD700"],
                template="plotly_dark",
            )
            fig_b.update_layout(
                height=340, paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
                showlegend=False, margin=dict(l=10, r=10, t=30, b=10),
            )
            st.plotly_chart(fig_b, use_container_width=True)

    # Tracked Movement Registry Table
    tracked = latest.get("tracked_vehicles", [])
    if tracked:
        st.markdown("#### 🧭 Active Tracked Vehicle Movement Telemetry (Latest Frame)")
        tr_df = pd.DataFrame([
            {
                "Track ID": f"#{t['track_id']}",
                "Class": t["class_name"].title(),
                "Direction": t["direction"],
                "Speed (km/h)": t["speed_kmh"],
                "Move Vector (dx, dy)": f"({t['dx']}, {t['dy']})",
                "Confidence": t["conf"],
            }
            for t in tracked
        ])
        st.dataframe(tr_df, use_container_width=True, hide_index=True)

    if not tl_df.empty:
        st.download_button(
            "📥 Download CCTV Detection Telemetry CSV",
            tl_df.to_csv(index=False),
            "coimbatore_yolo_cctv_telemetry.csv",
            "text/csv",
        )


# ───────────────────────────────────────────────────────────────────
# TAB 1: CCTV VIDEO UPLOAD & BUILT-IN DEMO VIDEO
# ───────────────────────────────────────────────────────────────────
with tab_video:
    st.markdown("### 🎬 Analyze CCTV Video Feed (Upload or Run Coimbatore Demo)")
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        uploaded_video = st.file_uploader(
            "Upload CCTV Traffic Video (.mp4, .avi, .mov, .mkv)",
            type=["mp4", "avi", "mov", "mkv"],
        )
    with col_u2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_demo_vid = st.button("🚦 Run Built-In Coimbatore CCTV Video Demo", use_container_width=True, type="primary")

    if uploaded_video is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_video.name}") as tmp_f:
            tmp_f.write(uploaded_video.read())
            tmp_video_path = tmp_f.name

        with st.spinner("Running YOLOv8 + OpenCV vehicle detection, counting & movement tracking..."):
            analyzer = YOLOVehicleAnalyzer(
                conf_threshold=conf_thresh,
                enable_auto_heuristic=enable_auto_hsv,
            )
            res = analyzer.analyze_video(
                tmp_video_path,
                engine=engine_choice,
                max_frames=max_frames,
                frame_stride=frame_stride,
                counting_line_ratio=tripwire_ratio,
            )
        _render_video_results(res)

    elif run_demo_vid:
        with tempfile.TemporaryDirectory() as tmp_dir:
            demo_path = str(Path(tmp_dir) / "coimbatore_avinashi_cctv.mp4")
            generate_coimbatore_cctv_video(demo_path, num_frames=90)
            with st.spinner("Analyzing Coimbatore 4-lane CCTV video with OpenCV + Tracker..."):
                analyzer = YOLOVehicleAnalyzer(
                    conf_threshold=conf_thresh,
                    enable_auto_heuristic=enable_auto_hsv,
                )
                res = analyzer.analyze_video(
                    demo_path,
                    engine=engine_choice,
                    max_frames=max_frames,
                    frame_stride=frame_stride,
                    counting_line_ratio=tripwire_ratio,
                )
        _render_video_results(res)
    else:
        st.info("Upload any traffic CCTV video above or click **Run Built-In Coimbatore CCTV Video Demo** to count vehicles, estimate density, and track movement.")


# ───────────────────────────────────────────────────────────────────
# TAB 2: CCTV PHOTO / FRAME YOLOV8 DETECTION
# ───────────────────────────────────────────────────────────────────
with tab_image:
    st.markdown("### 🖼️ Instant Frame Detection (YOLOv8 Deep Learning)")
    col_i1, col_i2 = st.columns([2, 1])
    with col_i1:
        uploaded_img = st.file_uploader("Upload Traffic CCTV Frame / Photo (.jpg, .png)", type=["jpg", "jpeg", "png"])
    with col_i2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_yolo_sample = st.button("🤖 Test YOLOv8n on Street Sample Photo", use_container_width=True, type="primary")

    target_bgr = None
    if uploaded_img is not None:
        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
        target_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif run_yolo_sample:
        try:
            import ultralytics
            sample_img = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            if sample_img.exists():
                target_bgr = cv2.imread(str(sample_img))
        except Exception as e:
            st.error(f"Could not load sample image: {e}")

    if target_bgr is not None:
        with st.spinner("Running YOLOv8 vehicle detection & spatial density estimation..."):
            analyzer = YOLOVehicleAnalyzer(
                conf_threshold=conf_thresh,
                enable_auto_heuristic=enable_auto_hsv,
            )
            annotated_bgr, metrics = analyzer.analyze_frame(
                target_bgr,
                engine="yolo" if engine_choice == "auto" else engine_choice,
                counting_line_ratio=tripwire_ratio,
                draw_trails=False,
            )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        c_img, c_met = st.columns([3, 2])
        with c_img:
            st.image(annotated_rgb, caption=f"Detected Vehicles ({metrics['engine_used']})", use_container_width=True)
        with c_met:
            st.metric("🚘 Vehicles Detected", metrics["in_frame_total"])
            st.metric("📊 Spatial Density Score", f"{metrics['density_score']}%", metrics["density_level"])
            st.metric("📐 Road Occupancy", f"{metrics['road_occupancy_pct']}%", f"PCU: {metrics['pcu_equivalent']}")
            _render_class_metrics(metrics["class_counts"])


# ───────────────────────────────────────────────────────────────────
# TAB 3: LIVE 5-SECOND COIMBATORE CCTV STREAM SIMULATOR
# ───────────────────────────────────────────────────────────────────
with tab_live_cam:
    st.markdown("### 📡 Live Coimbatore CCTV Analytics Stream (Auto-Updating Every 5 Seconds)")
    live_cctv_on = st.toggle("🔴 Enable 5-Second Live CCTV CV Stream", value=True, key="p9_live_cctv")
    if "p9_cctv_step" not in st.session_state:
        st.session_state.p9_cctv_step = 0

    interval_arg = 5 if live_cctv_on else None

    @st.fragment(run_every=interval_arg)
    def render_live_cv_stream():
        if live_cctv_on:
            st.session_state.p9_cctv_step += 1

        step = st.session_state.p9_cctv_step
        with tempfile.TemporaryDirectory() as tmp_d:
            clip = str(Path(tmp_d) / "live_tick.mp4")
            generate_coimbatore_cctv_video(clip, num_frames=32)
            analyzer = YOLOVehicleAnalyzer(conf_threshold=conf_thresh, enable_auto_heuristic=True)
            res = analyzer.analyze_video(clip, engine="opencv_mog2", max_frames=30, frame_stride=1)

        latest = res["latest_metrics"]
        st.caption(f"Live CV Tick #{step} • Engine: {res['engine_used']} • Coimbatore Avinashi Rd CAM-01")
        lk1, lk2, lk3, lk4 = st.columns(4)
        lk1.metric("🚗 In-Frame Vehicles", latest.get("in_frame_total", 0))
        lk2.metric("🔢 Crossed Line", res["unique_total_counted"])
        lk3.metric("📊 Density Score", f"{latest.get('density_score', 0)}%", latest.get("density_level", "Low"))
        lk4.metric("⚡ Avg Tracked Speed", f"{res['avg_speed_kmh']} km/h")

        if res["preview_frames_rgb"]:
            st.image(res["preview_frames_rgb"][-1], caption="Live Tracked CCTV Frame (OpenCV Centroid + Bounding Boxes)", use_container_width=True)

    render_live_cv_stream()

st.divider()
st.caption("Coimbatore Smart City ICCC • Real-Time Vehicle Detection & Movement Tracking (YOLOv8 + OpenCV)")
