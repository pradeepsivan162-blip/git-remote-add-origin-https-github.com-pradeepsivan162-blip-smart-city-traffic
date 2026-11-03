"""
pages/5_Geospatial_Analytics.py
─────────────────────────────────
Page 5: Geospatial Analytics.

PEMS-BAY CSV does NOT include verified GPS coordinates.
This page checks for an optional `data/sensor_locations.csv` file.
If found: renders an interactive Folium/PyDeck map.
If not found: shows a sensor comparison chart with a clear explanation.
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

st.set_page_config(page_title="Geospatial Analytics", page_icon="🗺️", layout="wide")
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.markdown("## 🗺️ Geospatial Analytics")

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
            st.warning(
                f"`sensor_locations.csv` must have columns: {required_cols}. "
                "Falling back to comparison chart."
            )
        else:
            locs["sensor_id"] = locs["sensor_id"].astype(str)
    except Exception as e:
        has_locations = False
        st.warning(f"Could not read sensor_locations.csv: {e}")

if has_locations:
    # ── MAP MODE ──────────────────────────────────────────────────
    map_df = stats.merge(locs, on="sensor_id", how="inner")
    map_df["congestion_color"] = map_df["mean_speed"].apply(
        lambda s: [0, 200, 81, 200] if s >= 60 else ([255, 215, 0, 200] if s >= 45 else ([255, 140, 0, 200] if s >= 30 else [255, 23, 68, 200]))
    )

    st.success(f"✅ Sensor location file detected — displaying interactive map with {len(map_df)} verified sensor stations.")

    # KPI summary cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("📍 Mapped Sensors", f"{len(map_df):,}")
    with k2:
        st.metric("⚡ Network Mean Speed", f"{map_df['mean_speed'].mean():.1f} mph")
    with k3:
        lowest_s = map_df.loc[map_df["mean_speed"].idxmin()]
        st.metric("🛑 Slowest Sensor", f"ID {lowest_s['sensor_id']}", f"{lowest_s['mean_speed']:.1f} mph")
    with k4:
        fastest_s = map_df.loc[map_df["mean_speed"].idxmax()]
        st.metric("🚀 Fastest Sensor", f"ID {fastest_s['sensor_id']}", f"{fastest_s['mean_speed']:.1f} mph")

    st.markdown(
        """
        <div style="display: flex; gap: 15px; margin-bottom: 12px; font-size: 0.85rem;">
            <span>🟢 <b>Normal:</b> ≥ 60 mph</span>
            <span>🟡 <b>Moderate:</b> 45–60 mph</span>
            <span>🟠 <b>Heavy:</b> 30–45 mph</span>
            <span>🔴 <b>Severe Congestion:</b> < 30 mph</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive Map with Plotly MapLibre (reliable, fast, no external DeckGL chunk issues)
    try:
        fig_map = px.scatter_map(
            map_df,
            lat="latitude",
            lon="longitude",
            color="mean_speed",
            color_continuous_scale=["#FF1744", "#FF8C00", "#FFD700", "#00C851"],
            range_color=[25, 70],
            labels={"mean_speed": "Avg Speed (mph)"},
            hover_data={
                "sensor_id": True,
                "mean_speed": ":.1f",
                "min_speed": ":.1f",
                "max_speed": ":.1f",
                "latitude": False,
                "longitude": False,
            },
            zoom=9.5,
            center={"lat": float(map_df["latitude"].mean()), "lon": float(map_df["longitude"].mean())},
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
        try:
            fig_map = px.scatter_mapbox(
                map_df,
                lat="latitude",
                lon="longitude",
                color="mean_speed",
                color_continuous_scale=["#FF1744", "#FF8C00", "#FFD700", "#00C851"],
                range_color=[25, 70],
                labels={"mean_speed": "Avg Speed (mph)"},
                hover_data={
                    "sensor_id": True,
                    "mean_speed": ":.1f",
                    "min_speed": ":.1f",
                    "max_speed": ":.1f",
                    "latitude": False,
                    "longitude": False,
                },
                zoom=9.5,
                center={"lat": float(map_df["latitude"].mean()), "lon": float(map_df["longitude"].mean())},
                template="plotly_dark",
            )
            fig_map.update_layout(
                height=620,
                margin=dict(l=0, r=0, t=10, b=10),
                mapbox_style="carto-darkmatter",
                paper_bgcolor="#0D1B2A",
            )
            st.plotly_chart(fig_map, use_container_width=True)
        except Exception:
            st.map(map_df.rename(columns={"latitude": "lat", "longitude": "lon"}))
else:
    # ── NO-MAP MODE ──────────────────────────────────────────────
    st.info(
        """
        ⚠️ **No verified GPS coordinates available for PEMS-BAY sensors.**

        The raw `PEMS-BAY.csv` (compressed_data.csv) does not include latitude/longitude data.
        To enable the interactive map:
        1. Obtain verified sensor coordinates (e.g., from the Caltrans PeMS portal).
        2. Create `data/sensor_locations.csv` with columns: `sensor_id`, `latitude`, `longitude`.
        3. Refresh this page.

        Showing a **sensor comparison chart** instead.
        """
    )

# ── Sensor speed comparison & statistics (available in both modes) ──
st.markdown("---")
tab1, tab2 = st.tabs(["📊 Speed Distribution by Sensor", "🔢 Sensor Statistics Table"])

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
        height=500,
        template="plotly_dark",
        paper_bgcolor="#0D1B2A", plot_bgcolor="#0F2337",
        xaxis=dict(tickangle=-45, title="Sensor ID", gridcolor="#1E3A5F"),
        yaxis=dict(title="Speed (mph)", gridcolor="#1E3A5F"),
        legend=dict(bgcolor="#0F2337"),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_range, use_container_width=True)

with tab2:
    st.markdown("### 🔢 All Sensor Statistics")
    n_top = st.slider("Show top N sensors by observation count", 10, 325, 50)
    display = stats.nlargest(n_top, "count").rename(columns={
        "sensor_id": "Sensor", "mean_speed": "Avg Speed",
        "min_speed": "Min", "max_speed": "Max",
        "std_speed": "Std Dev", "count": "Observations",
    })
    st.dataframe(display.set_index("Sensor"), use_container_width=True)
    st.download_button(
        "📥 Download Sensor Stats CSV",
        stats.to_csv(index=False),
        "sensor_stats.csv",
        "text/csv",
    )

st.divider()
if has_locations:
    st.caption(f"✅ Verified Caltrans PeMS sensor network: {len(map_df)} stations mapped across the Bay Area.")
else:
    st.caption(
        "Geospatial data limitation: PEMS-BAY CSV does not include verified GPS coordinates. "
        "Supply `data/sensor_locations.csv` to enable the interactive map."
    )
