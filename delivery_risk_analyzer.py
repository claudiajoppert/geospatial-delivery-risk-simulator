import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- PAGE SETUP ---
st.set_page_config(
    page_title="Geospatial Delivery Risk Analyzer",
    page_icon="🚚",
    layout="wide"
)

# --- DESIGN TOKENS ---
# Status colors + chip/meter styling. Light values are the default; the
# @media block swaps in dark-surface-safe steps for OS dark mode. Cards,
# columns, sliders, etc. stay native Streamlit so they theme automatically.
st.markdown("""
<style>
:root {
    --good: #0ca30c;
    --warning: #fab219;
    --warning-text: #8a5a00;
    --critical: #d03b3b;
    --border: rgba(11,11,11,0.10);
}
@media (prefers-color-scheme: dark) {
    :root { --warning-text: #fab219; --border: rgba(255,255,255,0.12); }
}

.hero { display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin-bottom:0.5rem; flex-wrap:wrap; }
.hero-title { font-size:2rem; font-weight:750; letter-spacing:-0.02em; margin:0; }
.hero-sub { opacity:0.65; font-size:0.95rem; margin-top:0.3rem; max-width:640px; }
.badge-live { display:inline-flex; align-items:center; gap:7px; border:1px solid var(--border); font-size:0.78rem; font-weight:600; padding:6px 12px; border-radius:999px; opacity:0.85; white-space:nowrap; }
.badge-live .dot { width:7px; height:7px; border-radius:50%; background:var(--good); box-shadow:0 0 0 3px rgba(12,163,12,0.18); }

.kpi-label { font-size:0.76rem; font-weight:650; text-transform:uppercase; letter-spacing:0.05em; opacity:0.6; margin-bottom:4px; }
.kpi-value { font-size:1.55rem; font-weight:700; line-height:1.15; margin-bottom:2px; }

.chip { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; margin-top:4px; }
.chip-good { background:rgba(12,163,12,0.14); color:var(--good); }
.chip-warning { background:rgba(250,178,25,0.18); color:var(--warning-text); }
.chip-critical { background:rgba(208,59,59,0.14); color:var(--critical); }

.meter-track { position:relative; height:10px; border-radius:999px; background:rgba(128,128,128,0.18); overflow:hidden; margin-top:10px; }
.meter-fill { height:100%; border-radius:999px; }
.meter-ticks { display:flex; justify-content:space-between; font-size:0.72rem; opacity:0.55; margin-top:5px; }

.section-title { font-size:1.02rem; font-weight:700; margin-bottom:2px; }
.section-sub { font-size:0.82rem; opacity:0.6; margin-bottom:12px; }

.legend-row { display:flex; gap:18px; margin-top:12px; flex-wrap:wrap; }
.legend-item { display:flex; align-items:center; gap:7px; font-size:0.8rem; opacity:0.75; }
.legend-swatch { width:10px; height:10px; border-radius:3px; flex-shrink:0; }

.app-footer { text-align:center; opacity:0.55; font-size:0.78rem; margin-top:2rem; padding-top:1rem; border-top:1px solid var(--border); }

div.block-container { padding-top:2rem; max-width:1200px; }
</style>
""", unsafe_allow_html=True)

STATUS_HEX = {"good": "#0ca30c", "warning": "#fab219", "critical": "#d03b3b"}


def hex_to_rgba(hex_color, alpha=210):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return [r, g, b, alpha]


def interpolate_stops(path, n):
    """Evenly space n drop-off points along the route polyline (excluding the endpoints)."""
    path = np.array(path, dtype=float)
    fractions = np.linspace(1, n, n) / (n + 1)
    coords = []
    for frac in fractions:
        pos = frac * (len(path) - 1)
        i0 = int(np.floor(pos))
        i1 = min(i0 + 1, len(path) - 1)
        t = pos - i0
        coords.append(path[i0] * (1 - t) + path[i1] * t)
    return np.array(coords), fractions


# --- HERO HEADER ---
st.markdown("""
<div class="hero">
  <div>
    <p class="hero-title">🚚 Delivery Latency &amp; Route Risk Analyzer</p>
    <p class="hero-sub">Simulated risk modeling for stacked deliveries across San Diego routes — assess how batching and traffic drive delay risk.</p>
  </div>
  <div class="badge-live"><span class="dot"></span>Live simulation</div>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("### 🕹️ Route &amp; Batching Controls")
    st.caption("Tune the scenario — metrics update instantly.")

    stacked_orders = st.slider(
        "Number of Stacked Orders per Driver",
        min_value=1,
        max_value=5,
        value=2,
        help="Simulates an Uber Eats / DoorDash driver taking multiple orders simultaneously."
    )

    traffic_level = st.select_slider(
        "Traffic Congestion Multiplier",
        options=["Low", "Moderate", "Heavy", "Severe"],
        value="Moderate"
    )

    traffic_weights = {"Low": 1.0, "Moderate": 1.25, "Heavy": 1.6, "Severe": 2.1}

    # --- MOCK ROUTE DATA (San Diego) ---
    ROUTES = {
        "Route A (Urban Core - Highway 163)": {
            "short": "Route A",
            "area": "Urban Core · Hwy 163",
            "waypoints": [
                [-117.1611, 32.7157],
                [-117.1550, 32.7300],
                [-117.1500, 32.7500],
                [-117.1450, 32.7700],
            ],
            "base_mins": 15,
            "base_risk": 0.15,
        },
        "Route B (Coastal Corridor - I-5 N)": {
            "short": "Route B",
            "area": "Coastal Corridor · I-5 N",
            "waypoints": [
                [-117.1611, 32.7157],
                [-117.1800, 32.7500],
                [-117.2200, 32.8000],
                [-117.2500, 32.8400],
            ],
            "base_mins": 22,
            "base_risk": 0.25,
        },
        "Route C (Inland Arterial - I-8 E)": {
            "short": "Route C",
            "area": "Inland Arterial · I-8 E",
            "waypoints": [
                [-117.1611, 32.7157],
                [-117.1200, 32.7700],
                [-117.0500, 32.7750],
                [-117.0200, 32.7800],
            ],
            "base_mins": 28,
            "base_risk": 0.35,
        },
    }

    selected_route_key = st.selectbox("Select Primary Delivery Route", list(ROUTES.keys()))
    route_data = ROUTES[selected_route_key]

    st.divider()
    st.caption("📍 San Diego metro · synthetic coordinates\n\nHeuristic risk model — for portfolio demonstration only.")

# --- RISK CALCULATION ENGINE ---
batch_penalty_mins = (stacked_orders - 1) * 8.5
traffic_mult = traffic_weights[traffic_level]

estimated_time = (route_data["base_mins"] + batch_penalty_mins) * traffic_mult
traffic_added_mins = estimated_time - (route_data["base_mins"] + batch_penalty_mins)

raw_risk_score = (route_data["base_risk"] * traffic_mult) + ((stacked_orders - 1) * 0.18)
risk_percentage = min(max(int(raw_risk_score * 100), 5), 98)

if risk_percentage < 30:
    status, risk_label, risk_icon = "good", "Low risk", "🟢"
elif risk_percentage < 60:
    status, risk_label, risk_icon = "warning", "Moderate risk", "🟡"
else:
    status, risk_label, risk_icon = "critical", "High risk", "🔴"

path_color = hex_to_rgba(STATUS_HEX[status])

# --- KPI CARDS ---
kpi_cols = st.columns(4, gap="medium")

with kpi_cols[0]:
    with st.container(border=True):
        st.markdown('<div class="kpi-label">🚚 Selected route</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="kpi-value">{route_data["short"]}</div>', unsafe_allow_html=True)
        st.caption(route_data["area"])

with kpi_cols[1]:
    with st.container(border=True):
        st.markdown('<div class="kpi-label">📦 Batch stack</div>', unsafe_allow_html=True)
        order_word = "order" if stacked_orders == 1 else "orders"
        st.markdown(f'<div class="kpi-value">{stacked_orders} {order_word}</div>', unsafe_allow_html=True)
        st.caption(f"+{batch_penalty_mins:.1f} min batching penalty")

with kpi_cols[2]:
    with st.container(border=True):
        st.markdown('<div class="kpi-label">⏱️ Est. delivery time</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="kpi-value">{estimated_time:.0f} min</div>', unsafe_allow_html=True)
        st.caption(f"{traffic_mult}x traffic multiplier")

with kpi_cols[3]:
    with st.container(border=True):
        st.markdown('<div class="kpi-label">⚠️ Delay risk</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="kpi-value">{risk_percentage}%</div>', unsafe_allow_html=True)
        st.markdown(f'<span class="chip chip-{status}">{risk_icon} {risk_label}</span>', unsafe_allow_html=True)

# --- RISK METER ---
with st.container(border=True):
    st.markdown('<div class="section-title">Delay risk score</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Combines route base risk, traffic multiplier, and batching penalty into a single 0–100 score.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"""
    <div class="meter-track">
        <div class="meter-fill" style="width:{risk_percentage}%; background:{STATUS_HEX[status]};"></div>
    </div>
    <div class="meter-ticks"><span>0</span><span>30 · moderate</span><span>60 · high</span><span>100</span></div>
    """, unsafe_allow_html=True)

# --- GEOSPATIAL PYDECK MAP ---
dropoff_coords, stop_fractions = interpolate_stops(route_data["waypoints"], stacked_orders)
now = datetime.now()

df_dropoffs = pd.DataFrame(dropoff_coords, columns=["lng", "lat"])
df_dropoffs["order_num"] = [f"Stop #{i + 1}" for i in range(stacked_orders)]
df_dropoffs["eta"] = [
    (now + timedelta(minutes=float(frac * estimated_time))).strftime("%I:%M %p").lstrip("0")
    for frac in stop_fractions
]

df_path = pd.DataFrame({
    "path": [route_data["waypoints"]],
    "color": [path_color],
})

view_state = pdk.ViewState(latitude=32.75, longitude=-117.15, zoom=11, pitch=45)

layer_route = pdk.Layer(
    "PathLayer",
    df_path,
    get_path="path",
    get_color="color",
    width_scale=20,
    width_min_pixels=5,
    pickable=True,
)

layer_stops = pdk.Layer(
    "ScatterplotLayer",
    df_dropoffs,
    get_position=["lng", "lat"],
    get_fill_color=[255, 255, 255, 255],
    get_line_color=[20, 20, 20, 200],
    line_width_min_pixels=2,
    stroked=True,
    get_radius=300,
    pickable=True,
)

deck = pdk.Deck(
    layers=[layer_route, layer_stops],
    initial_view_state=view_state,
    map_style="dark",
    tooltip={
        "html": "<b>{order_num}</b><br/>ETA {eta}",
        "style": {"backgroundColor": "#1a1a19", "color": "white", "borderRadius": "8px", "padding": "8px 10px"},
    },
)

with st.container(border=True):
    st.markdown('<div class="section-title">🗺️ Spatial route &amp; delay heatmap</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-sub">{route_data["area"]} · {stacked_orders} stop(s) plotted along the route</div>',
        unsafe_allow_html=True,
    )
    st.pydeck_chart(deck)
    st.markdown("""
    <div class="legend-row">
        <div class="legend-item"><span class="legend-swatch" style="background:#0ca30c;"></span>Low risk (&lt;30%)</div>
        <div class="legend-item"><span class="legend-swatch" style="background:#fab219;"></span>Moderate risk (30–59%)</div>
        <div class="legend-item"><span class="legend-swatch" style="background:#d03b3b;"></span>High risk (&ge;60%)</div>
    </div>
    """, unsafe_allow_html=True)

# --- LATENCY BREAKDOWN + STOP SCHEDULE ---
col_chart, col_table = st.columns([1.3, 1], gap="medium")

with col_chart:
    with st.container(border=True):
        st.markdown('<div class="section-title">🔍 Latency driver breakdown</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-sub">Where the {estimated_time:.0f}-minute estimate comes from</div>',
            unsafe_allow_html=True,
        )

        driver_labels = ["Base route", "Batching penalty", "Traffic delay"]
        driver_values = [route_data["base_mins"], batch_penalty_mins, traffic_added_mins]

        fig = go.Figure(go.Bar(
            x=driver_values,
            y=driver_labels,
            orientation="h",
            marker=dict(color="#2a78d6"),
            text=[f"{v:.1f} min" for v in driver_values],
            textposition="outside",
            cliponaxis=False,
            width=0.55,
        ))
        fig.update_layout(
            height=230,
            margin=dict(l=10, r=40, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[0, max(driver_values + [1]) * 1.3]),
            yaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=13)),
            font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

with col_table:
    with st.container(border=True):
        st.markdown('<div class="section-title">📋 Stop-by-stop schedule</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Projected arrival for each stacked order</div>', unsafe_allow_html=True)

        schedule_df = pd.DataFrame({
            "Stop": [f"#{i + 1}" for i in range(stacked_orders)],
            "Elapsed": [f"{frac * estimated_time:.0f} min" for frac in stop_fractions],
            "ETA": df_dropoffs["eta"],
        })
        st.dataframe(schedule_df, hide_index=True, use_container_width=True)

# --- FOOTER ---
st.markdown(
    '<div class="app-footer">Built with Streamlit · PyDeck · Plotly &nbsp;|&nbsp; '
    'Synthetic San Diego delivery data &nbsp;|&nbsp; Heuristic risk model for portfolio demonstration</div>',
    unsafe_allow_html=True,
)
