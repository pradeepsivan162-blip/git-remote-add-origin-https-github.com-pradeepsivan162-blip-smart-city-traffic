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
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.vehicle_detection import (
    TARGET_CLASSES,
    YOLOVehicleAnalyzer,
    cv2,
    generate_coimbatore_cctv_video,
)
from src.helmet_anpr import (
    VIOLATIONS_CSV_PATH,
    analyze_helmet_violations_frame,
    generate_helmet_violation_demo_frame,
    save_challans_to_ledger,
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
tab_video, tab_image, tab_live_cam, tab_helmet = st.tabs([
    "🎬 CCTV Video Detection & Counting",
    "🖼️ CCTV Frame / Photo Detection (YOLOv8)",
    "📡 Live Coimbatore CCTV Stream Simulator",
    "🪖 No-Helmet Violation, ANPR Plate & E-Challan Fine",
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
    k1.metric(
        "🔢 Crossed Tripwire",
        f"{res['unique_total_counted']:,}",
        f"{res.get('unique_tracks_total', res['unique_total_counted']):,} Unique Tracked",
    )
    k2.metric("📊 Avg Vehicle Density", f"{res['avg_density_score']}%", latest.get("density_level", "Moderate"))
    k3.metric("🔥 Peak Density", f"{res['peak_density_score']}%")
    k4.metric("⚡ Avg Tracked Speed", f"{res['avg_speed_kmh']} km/h")
    dirs = res.get("direction_counts", {})
    k5.metric("↕️ Flow Split", f"{dirs.get('Inbound', 0)} In / {dirs.get('Outbound', 0)} Out")

    st.markdown("#### 🚘 Vehicle Class Counts (Unique CCTV Line Crossings)")
    _render_class_metrics(res["unique_counts_by_class"])
    with st.expander("📋 Total Unique Confirmed Tracks Seen Across All Lanes"):
        _render_class_metrics(res.get("unique_tracks_by_class", res["unique_counts_by_class"]), title_prefix="Tracked ")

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
            generate_coimbatore_cctv_video(clip, num_frames=85)
            analyzer = YOLOVehicleAnalyzer(conf_threshold=conf_thresh, enable_auto_heuristic=True)
            res = analyzer.analyze_video(clip, engine="opencv_mog2", max_frames=85, frame_stride=1)

        latest = res["latest_metrics"]
        st.caption(f"Live CV Tick #{step} • Engine: {res['engine_used']} • Coimbatore Avinashi Rd CAM-01")
        lk1, lk2, lk3, lk4 = st.columns(4)
        lk1.metric("🚗 In-Frame Vehicles", latest.get("in_frame_total", 0))
        lk2.metric("🔢 Crossed Line", res["unique_total_counted"], f"{res.get('unique_tracks_total', 0)} Tracked")
        lk3.metric("📊 Density Score", f"{latest.get('density_score', 0)}%", latest.get("density_level", "Low"))
        lk4.metric("⚡ Avg Tracked Speed", f"{res['avg_speed_kmh']} km/h")

        if res["preview_frames_rgb"]:
            st.image(res["preview_frames_rgb"][-1], caption="Live Tracked CCTV Frame (OpenCV Centroid + Bounding Boxes)", use_container_width=True)

    render_live_cv_stream()


# ───────────────────────────────────────────────────────────────────
# TAB 4: NO-HELMET DETECTION, NUMBER PLATE CAPTURE & E-CHALLAN FINE
# ───────────────────────────────────────────────────────────────────
with tab_helmet:
    st.markdown("### 🪖 No-Helmet Rider Detection, ANPR Number Plate Capture & Automated Fine")
    st.markdown(
        "*Detects two-wheeler riders without helmets, crops the offender & license plate (`TN 38 ...`), "
        "and automatically generates **Coimbatore City Traffic Police E-Challan Fines (MV Act Sec. 129 / 194D)**.*"
    )

    if "echallan_ledger" not in st.session_state:
        st.session_state.echallan_ledger = []
    if "helmet_demo_tick" not in st.session_state:
        st.session_state.helmet_demo_tick = 0

    h_c1, h_c2, h_c3 = st.columns([2, 1.4, 1.2])
    with h_c1:
        helmet_img_upload = st.file_uploader(
            "Upload Two-Wheeler CCTV Photo (.jpg, .png)",
            type=["jpg", "jpeg", "png"],
            key="helmet_img_uploader",
        )
    with h_c2:
        cam_loc = st.selectbox(
            "CCTV Camera Junction",
            [
                "CAM-01 Gandhipuram Flyover",
                "CAM-02 Hope College / CIT",
                "CAM-03 Ukkadam Flyover Jn",
                "CAM-04 Saravanampatti IT Hub",
            ],
            key="helmet_cam_loc",
        )
    with h_c3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run_helmet_demo = st.button(
            "🚨 Scan & Fine Violators (Demo)",
            use_container_width=True,
            type="primary",
            key="btn_helmet_demo",
        )

    existing_plates = [r["plate_number"] for r in st.session_state.echallan_ledger]
    target_h_bgr = None
    plate_hints = None
    run_sig = None

    if helmet_img_upload is not None:
        up_sig = f"upload:{helmet_img_upload.name}:{helmet_img_upload.size}:{cam_loc}"
        if st.session_state.get("last_helmet_run_sig") != up_sig:
            raw_bytes = np.asarray(bytearray(helmet_img_upload.read()), dtype=np.uint8)
            target_h_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            run_sig = up_sig
    elif run_helmet_demo or "last_helmet_result" not in st.session_state:
        st.session_state.helmet_demo_tick += 1
        target_h_bgr, plate_hints = generate_helmet_violation_demo_frame(
            variant=st.session_state.helmet_demo_tick
        )
        run_sig = f"demo:{st.session_state.helmet_demo_tick}"

    if target_h_bgr is not None:
        with st.spinner("Running YOLOv8 + OpenCV Head-ROI Helmet & ANPR Plate Capture..."):
            ann_bgr, h_res = analyze_helmet_violations_frame(
                target_h_bgr,
                camera_location=cam_loc,
                conf_threshold=conf_thresh,
                engine="auto",
                existing_plates=existing_plates,
                plate_hints=plate_hints,
            )
            st.session_state.last_helmet_run_sig = run_sig
            st.session_state.last_helmet_result = {
                "ann_rgb": cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB),
                "metrics": h_res,
            }
            if h_res["violations"]:
                save_challans_to_ledger(h_res["violations"])
                for v in h_res["violations"]:
                    st.session_state.echallan_ledger.insert(0, {
                        "challan_id": v["challan_id"],
                        "timestamp": v["timestamp"],
                        "camera_location": v["camera_location"],
                        "plate_number": v["plate_number"],
                        "violation": v["violation"],
                        "fine_inr": v["fine_inr"],
                        "repeat_offender": v["repeat_offender"],
                        "status": v["status"],
                    })
                st.session_state.echallan_ledger = st.session_state.echallan_ledger[:50]

    last_hr = st.session_state.get("last_helmet_result")
    if last_hr:
        hm = last_hr["metrics"]
        hk1, hk2, hk3, hk4 = st.columns(4)
        hk1.metric("🏍️ Riders Detected", hm["riders_detected"])
        hk2.metric("✅ Helmet Worn", hm["helmet_compliant"])
        hk3.metric("🚨 No-Helmet Violations", hm["violations_count"])
        hk4.metric("💸 Fines Issued Now", f"₹{hm['total_fines_inr']:,}")

        if hm["riders_detected"] > 0 and hm["violations_count"] == 0:
            st.success(
                f"✅ All **{hm['helmet_compliant']}** detected rider(s) are wearing protective helmets. "
                "No helmet violations or E-Challan fines issued."
            )
        elif hm["riders_detected"] == 0:
            st.warning("ℹ️ No motorcycle + rider pairs detected in this frame. Try a clearer two-wheeler CCTV image or lower the YOLO confidence slider.")

        st.image(
            last_hr["ann_rgb"],
            caption=f"Helmet & ANPR Enforcement View • {hm['engine_used']}",
            use_container_width=True,
        )

        # Captured Violator + Number Plate Crops
        if hm["violations"]:
            st.markdown("#### 📸 Captured Violators, Number Plates & Issued E-Challans")
            v_cols = st.columns(min(2, len(hm["violations"])))
            for idx, viol in enumerate(hm["violations"]):
                with v_cols[idx % 2]:
                    repeat_badge = "REPEAT OFFENDER (₹2,000)" if viol["repeat_offender"] else "FIRST OFFENCE (₹1,000)"
                    st.markdown(
                        f"""
                        <div style='background:#180B14; border:1px solid #EF4444; border-left:5px solid #EF4444;
                                    border-radius:8px; padding:0.75rem 1rem; margin-bottom:0.5rem;'>
                            <div style='display:flex; justify-content:space-between; align-items:center;'>
                                <span style='font-weight:800; color:#F8FAFC;'>🚨 {viol['challan_id']}</span>
                                <span style='background:#EF444433; color:#FCA5A5; border:1px solid #EF4444;
                                             border-radius:4px; padding:2px 6px; font-size:0.7rem; font-weight:800;'>
                                    {repeat_badge}
                                </span>
                            </div>
                            <div style='font-size:0.85rem; color:#FACC15; font-weight:800; margin-top:0.25rem;'>
                                Plate Captured: {viol['plate_number']} &bull; Fine: ₹{viol['fine_inr']:,}
                            </div>
                            <div style='font-size:0.74rem; color:#CBD5E1; margin-top:0.15rem;'>
                                {viol['camera_location']} &bull; {viol['violation']} ({viol.get('ocr_engine', 'ANPR')})
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    ic1, ic2 = st.columns(2)
                    if viol.get("rider_rgb") is not None:
                        ic1.image(viol["rider_rgb"], caption="Captured Offender (No Helmet)", use_container_width=True)
                    if viol.get("plate_rgb") is not None:
                        ic2.image(viol["plate_rgb"], caption=f"Captured Plate: {viol['plate_number']}", use_container_width=True)

    # Persistent E-Challan Fine Ledger
    st.divider()
    st.markdown("#### 🧾 Coimbatore Traffic Police E-Challan Fine Ledger")
    if st.session_state.echallan_ledger:
        ledger_df = pd.DataFrame(st.session_state.echallan_ledger)
        total_revenue = int(ledger_df["fine_inr"].sum())
        st.caption(f"Total E-Challans Issued: **{len(ledger_df)}** • Total Fine Assessed: **₹{total_revenue:,}**")
        st.dataframe(
            ledger_df.rename(columns={
                "challan_id": "Challan ID",
                "timestamp": "Timestamp",
                "camera_location": "CCTV Location",
                "plate_number": "Number Plate",
                "violation": "Violation",
                "fine_inr": "Fine (₹)",
                "repeat_offender": "Repeat",
                "status": "Status",
            }),
            use_container_width=True,
            hide_index=True,
        )
        dl_c1, dl_c2 = st.columns([1, 4])
        with dl_c1:
            st.download_button(
                "📥 Download E-Challans CSV",
                ledger_df.to_csv(index=False),
                "coimbatore_echallan_fines.csv",
                "text/csv",
                use_container_width=True,
            )
        with dl_c2:
            if st.button("🗑️ Clear Session Ledger", key="clear_challan_ledger"):
                st.session_state.echallan_ledger = []
                if VIOLATIONS_CSV_PATH.exists():
                    VIOLATIONS_CSV_PATH.unlink()
                st.rerun()
    else:
        st.info("No violations logged yet in this session. Upload a two-wheeler CCTV image or click **Scan & Fine Violators (Demo)** above.")

st.divider()
st.caption("Coimbatore Smart City ICCC • Real-Time Vehicle Detection & Movement Tracking (YOLOv8 + OpenCV)")
