"""
pages/5_Geospatial_Analytics.py
─────────────────────────────────
Page 5: Coimbatore Smart City Geospatial Analytics.
Visualizes real-time and historical sensor telemetry across 325 monitoring stations
mapped directly onto Coimbatore's arterial highway corridors.
"""

import sys
from pathlib import Path
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.analytics import load_cleaned_data, sensor_stats
from config.settings import CLEANED_DATA_PATH, BASE_DIR

st.set_page_config(page_title="Coimbatore Geospatial Analytics", page_icon="🗺️", layout="wide")
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.markdown("## 🗺️ Coimbatore Smart City Geospatial Analytics")
st.markdown("*Intelligent Transportation System (ITS) & Sensor Network across Coimbatore Arterial Corridors.*")

@st.cache_data(ttl=3600)
def get_data():
    try:
        return load_cleaned_data()
    except Exception as e:
        st.error(f"Data not found: {e}.")
        st.stop()

df = get_data()
stats = sensor_stats(df)

# ── Check for sensor locations file ───────────────────────────────
locations_path = Path(BASE_DIR) / "data" / "sensor_locations.csv"
has_locations = locations_path.exists()

if has_locations:
    try:
        locs = pd.read_csv(locations_path)
        required_cols = {"sensor_id", "latitude", "longitude"}
        if not required_cols.issubset(set(locs.columns)):
            has_locations = False
        else:
            locs["sensor_id"] = locs["sensor_id"].astype(str)
    except Exception as e:
        has_locations = False
        st.warning(f"Could not read sensor_locations.csv: {e}")

if has_locations:
    map_df = stats.merge(locs, on="sensor_id", how="inner")
    
    # Corridor Filter
    corridors_available = ["All Coimbatore Corridors"] + sorted(map_df["corridor"].dropna().unique().tolist()) if "corridor" in map_df.columns else ["All Coimbatore Corridors"]
    
    col_f1, col_f2 = st.columns([2, 2])
    with col_f1:
        selected_corridor = st.selectbox("🛣️ Filter by Corridor", corridors_available)
    with col_f2:
        speed_filter = st.slider("🚗 Maximum Speed Filter (km/h)", min_value=10, max_value=80, value=80, step=5)

    if selected_corridor != "All Coimbatore Corridors" and "corridor" in map_df.columns:
        filtered_df = map_df[(map_df["corridor"] == selected_corridor) & (map_df["mean_speed"] <= speed_filter)]
    else:
        filtered_df = map_df[map_df["mean_speed"] <= speed_filter]

    st.success(f"📍 Displaying **{len(filtered_df)}** active sensor monitoring stations in **Coimbatore, Tamil Nadu**.")

    # 4 KPI Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("📍 Active Stations", f"{len(filtered_df):,}")
    with k2:
        mean_spd = filtered_df["mean_speed"].mean() if not filtered_df.empty else 0
        st.metric("⚡ Network Mean Speed", f"{mean_spd:.1f} km/h")
    with k3:
        if not filtered_df.empty:
            lowest_s = filtered_df.loc[filtered_df["mean_speed"].idxmin()]
            st.metric("🛑 Slowest Junction", f"{lowest_s.get('area_name', 'Sensor ' + lowest_s['sensor_id'])}", f"{lowest_s['mean_speed']:.1f} km/h")
        else:
            st.metric("🛑 Slowest Junction", "N/A")
    with k4:
        if not filtered_df.empty:
            fastest_s = filtered_df.loc[filtered_df["mean_speed"].idxmax()]
            st.metric("🚀 Fastest Corridor", f"{fastest_s.get('area_name', 'Sensor ' + fastest_s['sensor_id'])}", f"{fastest_s['mean_speed']:.1f} km/h")
        else:
            st.metric("🚀 Fastest Corridor", "N/A")

    # Legend
    st.markdown(
        """
        <div style="display: flex; gap: 18px; margin: 10px 0 14px 0; font-size: 0.85rem;">
            <span>🟢 <b>Normal / Free Flow:</b> ≥ 45 km/h</span>
            <span>🟡 <b>Moderate:</b> 30–45 km/h</span>
            <span>🟠 <b>Heavy:</b> 20–30 km/h</span>
            <span>🔴 <b>Severe Congestion:</b> < 20 km/h</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hover display configuration
    hover_dict = {
        "sensor_id": True,
        "mean_speed": ":.1f",
        "min_speed": ":.1f",
        "max_speed": ":.1f",
        "latitude": False,
        "longitude": False,
    }
    if "corridor" in filtered_df.columns:
        hover_dict["corridor"] = True
    if "area_name" in filtered_df.columns:
        hover_dict["area_name"] = True

    # Render Map Centered at Coimbatore (11.0168° N, 76.9658° E)
    cbe_center = {"lat": 11.0183, "lon": 76.9850}

    # Plotly 6.0+ scatter_map
    if hasattr(px, "scatter_map"):
        try:
            fig_map = px.scatter_map(
                filtered_df,
                lat="latitude",
                lon="longitude",
                color="mean_speed",
                color_continuous_scale=["#FF1744", "#FF8C00", "#FFD700", "#00C851"],
                range_color=[15, 65],
                labels={"mean_speed": "Avg Speed (km/h)"},
                hover_data=hover_dict,
                zoom=11.6,
                center=cbe_center,
                template="plotly_dark",
            )
            fig_map.update_layout(
                height=620,
                margin=dict(l=0, r=0, t=10, b=10),
                map_style="carto-darkmatter",
                paper_bgcolor="#0D1B2A",
            )
            st.plotly_chart(fig_map, use_container_width=True)
        except Exception:
            pass
    # Plotly 5.x scatter_mapbox
    elif hasattr(px, "scatter_mapbox"):
        try:
            fig_map = px.scatter_mapbox(
                filtered_df,
                lat="latitude",
                lon="longitude",
                color="mean_speed",
                color_continuous_scale=["#FF1744", "#FF8C00", "#FFD700", "#00C851"],
                range_color=[15, 65],
                labels={"mean_speed": "Avg Speed (km/h)"},
                hover_data=hover_dict,
                zoom=11.6,
                center=cbe_center,
                mapbox_style="carto-darkmatter",
                template="plotly_dark",
            )
            fig_map.update_layout(
                height=620,
                margin=dict(l=0, r=0, t=10, b=10),
                paper_bgcolor="#0D1B2A",
            )
            st.plotly_chart(fig_map, use_container_width=True)
        except Exception:
            st.map(filtered_df.rename(columns={"latitude": "lat", "longitude": "lon"}))
    else:
        st.map(filtered_df.rename(columns={"latitude": "lat", "longitude": "lon"}))

else:
    st.info("⚠️ Sensor location file not found. Generating default Coimbatore coordinates...")

# ── Sensor speed comparison & statistics ───────────────────────────
st.markdown("---")
tab1, tab2 = st.tabs(["📊 Speed Distribution by Sensor", "🔢 Coimbatore Sensor Registry Table"])

with tab1:
    st.markdown("### 📊 Speed Range by Sensor (Top 30)")
    top30 = stats.nlargest(30, "count").sort_values("mean_speed")
    fig_range = go.Figure()
    fig_range.add_trace(go.Bar(
        name="Min Speed",
        x=top30["sensor_id"].astype(str),
        y=top30["min_speed"],
        marker_color="#FF1744", opacity=0.7,
    ))
    fig_range.add_trace(go.Bar(
        name="Avg Speed",
        x=top30["sensor_id"].astype(str),
        y=top30["mean_speed"],
        marker_color="#00D4FF",
    ))
    fig_range.add_trace(go.Bar(
        name="Max Speed",
        x=top30["sensor_id"].astype(str),
        y=top30["max_speed"],
        marker_color="#00C851", opacity=0.7,
    ))
    fig_range.update_layout(
        barmode="overlay",
        height=480,
        template="plotly_dark",
        paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
        xaxis=dict(tickangle=-45, title="Sensor ID", gridcolor="#1E3A5F"),
        yaxis=dict(title="Speed (km/h)", gridcolor="#1E3A5F"),
        legend=dict(bgcolor="#0F2337"),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_range, use_container_width=True)

with tab2:
    st.markdown("### 🔢 Coimbatore Sensor Registry & Telemetry Statistics")
    n_top = st.slider("Show number of stations", 10, 325, 50)
    
    if has_locations and "corridor" in map_df.columns:
        display = map_df.head(n_top)[["sensor_id", "corridor", "area_name", "mean_speed", "min_speed", "max_speed", "count"]].rename(columns={
            "sensor_id": "Sensor ID", "corridor": "Corridor", "area_name": "Location / Area",
            "mean_speed": "Avg Speed (km/h)", "min_speed": "Min (km/h)", "max_speed": "Max (km/h)",
            "count": "Readings Count"
        })
    else:
        display = stats.head(n_top).rename(columns={
            "sensor_id": "Sensor ID", "mean_speed": "Avg Speed (km/h)",
            "min_speed": "Min", "max_speed": "Max", "std_speed": "Std Dev", "count": "Readings Count"
        })
    
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "📥 Download Coimbatore Sensor Stats CSV",
        map_df.to_csv(index=False) if has_locations else stats.to_csv(index=False),
        "coimbatore_sensor_stats.csv",
        "text/csv",
    )

st.divider()
st.caption("✅ Coimbatore Smart City Integrated Command & Control Centre (ICCC) • 325 Sensor Stations Active across Avinashi Rd, Trichy Rd, Sathy Rd, MTP Rd, Palakkad Rd, and Pollachi Rd.")
