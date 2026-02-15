"""
F1 Race Predictor — Streamlit Dashboard
Talks to the FastAPI backend running on localhost:8000
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

API = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;600&family=DM+Mono&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .stApp { background: #0a0a0a; color: #e5e5e5; }

    .main-title {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 3.5rem;
        letter-spacing: 0.05em;
        background: linear-gradient(90deg, #DC0000, #FF8000);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .subtitle {
        font-family: 'DM Mono', monospace;
        color: #555;
        font-size: 0.85rem;
        margin-top: -8px;
    }

    .metric-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid #222;
        border-top: 2px solid #DC0000;
        border-radius: 10px;
        padding: 16px 20px;
    }

    .podium-card {
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #222;
    }

    .driver-table th {
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        color: #555;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    div[data-testid="stSidebar"] { background: #0f0f0f; border-right: 1px solid #1f1f1f; }
    div[data-testid="metric-container"] { background: rgba(255,255,255,0.03); border: 1px solid #222; border-radius: 8px; padding: 12px; }

    .stTabs [data-baseweb="tab-list"] { background: transparent; gap: 4px; }
    .stTabs [data-baseweb="tab"] { background: rgba(255,255,255,0.03); border-radius: 8px; color: #888; }
    .stTabs [aria-selected="true"] { background: rgba(220,0,0,0.15); color: #fff; border-bottom: 2px solid #DC0000; }

    .stSelectbox label, .stSlider label { color: #888; font-size: 0.85rem; }
    .stButton button {
        background: linear-gradient(135deg, #DC0000, #a00000);
        color: white;
        border: none;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

TEAM_COLORS = {
    "Red Bull Racing": "#1E40FF",
    "McLaren": "#FF8000",
    "Ferrari": "#DC0000",
    "Mercedes": "#00D2BE",
    "Aston Martin": "#006F62",
    "Alpine": "#0090FF",
    "Williams": "#005AFF",
    "RB": "#6692FF",
    "Haas F1 Team": "#FFFFFF",
    "Kick Sauber": "#00E701",
}


def team_color(team: str) -> str:
    for k, v in TEAM_COLORS.items():
        if k.lower() in team.lower():
            return v
    return "#888888"


def api_get(path: str) -> dict | None:
    try:
        r = requests.get(f"{API}{path}", timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to FastAPI backend. Is it running? → `uvicorn backend.main:app --reload`")
        return None
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def api_post(path: str, data: dict) -> dict | None:
    try:
        r = requests.post(f"{API}{path}", json=data, timeout=120)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="main-title">F1</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">RACE PREDICTOR v1.0</p>', unsafe_allow_html=True)
    st.divider()

    year = st.selectbox("Season", options=list(range(2024, 2019, -1)), index=0)

    schedule_data = api_get(f"/schedule/{year}")
    round_options = {}
    if schedule_data:
        for r in schedule_data["races"]:
            round_options[f"R{r['round']} — {r['name']}"] = r["round"]

    selected_label = st.selectbox("Race", options=list(round_options.keys()) if round_options else ["Loading..."])
    round_number = round_options.get(selected_label, 1)

    st.divider()

    # Model training
    st.markdown("#### 🧠 ML Model")
    train_start = st.number_input("Train from year", value=2021, min_value=2018, max_value=2024)
    train_end = st.number_input("Train to year", value=2023, min_value=2018, max_value=2024)

    if st.button("🚀 Train Model", use_container_width=True):
        with st.spinner("Training on historical data... (this takes a few minutes)"):
            result = api_post("/ml/train", {"start_year": int(train_start), "end_year": int(train_end)})
            if result:
                st.success(result.get("message", "Training started!"))

    health = api_get("/health")
    if health:
        if health.get("model_trained"):
            st.success("✅ Model trained & ready")
        else:
            st.warning("⚠️ Model not trained yet")

    st.divider()
    st.markdown('<p style="color:#333;font-size:0.75rem;font-family:monospace">FastF1 + FastAPI + XGBoost</p>', unsafe_allow_html=True)


# ── Main Header ───────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-title">F1 RACE PREDICTOR</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="subtitle">Season {year} · {selected_label} · Powered by FastF1 + XGBoost</p>', unsafe_allow_html=True)
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_pred, tab_results, tab_qual, tab_laps, tab_telemetry, tab_strategy, tab_ml = st.tabs([
    "🏁 Predictions",
    "📋 Race Results",
    "⏱️ Qualifying",
    "📈 Lap Times",
    "📡 Telemetry",
    "🛞 Tyre Strategy",
    "🤖 ML Insights",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
with tab_pred:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown("### Podium Probability Predictions")
    with col2:
        model_choice = st.selectbox("Model", ["xgboost", "random_forest", "logistic"], label_visibility="collapsed")

    if st.button("🔮 Run Predictions", use_container_width=False):
        with st.spinner("Building features & predicting..."):
            result = api_post("/ml/predict", {
                "year": year,
                "round_number": round_number,
                "model": model_choice,
            })

        if result:
            preds = result["predictions"]
            df_pred = pd.DataFrame(preds)

            # Podium cards
            medals = ["🥇", "🥈", "🥉"]
            top3 = df_pred.head(3)
            cols = st.columns(3)
            for i, (_, row) in enumerate(top3.iterrows()):
                with cols[i]:
                    color = team_color(row["team"])
                    prob_pct = round(row["podium_probability"] * 100, 1)
                    st.markdown(f"""
                    <div style="
                        background: rgba(255,255,255,0.03);
                        border: 1px solid #222;
                        border-top: 3px solid {color};
                        border-radius: 12px;
                        padding: 20px;
                        text-align: center;
                    ">
                        <div style="font-size: 2rem">{medals[i]}</div>
                        <div style="font-size: 1.3rem; font-weight: 600; margin: 8px 0">{row['driver']}</div>
                        <div style="color: #888; font-size: 0.85rem; margin-bottom: 12px">{row['team']}</div>
                        <div style="font-size: 2rem; font-weight: 700; color: {color}">{prob_pct}%</div>
                        <div style="color: #555; font-size: 0.75rem; font-family: monospace">podium probability</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("---")

            # Full probability chart
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_pred["driver"],
                y=df_pred["podium_probability"] * 100,
                marker_color=[team_color(t) for t in df_pred["team"]],
                text=[f"{v*100:.1f}%" for v in df_pred["podium_probability"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Podium Prob: %{y:.1f}%<extra></extra>",
            ))
            fig.update_layout(
                title="Podium Probability by Driver",
                xaxis_title="Driver",
                yaxis_title="Probability (%)",
                plot_bgcolor="#0f0f0f",
                paper_bgcolor="#0a0a0a",
                font=dict(color="#e5e5e5", family="DM Sans"),
                yaxis=dict(gridcolor="#1f1f1f", range=[0, 100]),
                xaxis=dict(gridcolor="#1f1f1f"),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Data table
            st.dataframe(
                df_pred.rename(columns={
                    "driver": "Driver", "team": "Team",
                    "grid_position": "Grid", "podium_probability": "Podium %",
                    "predicted_position": "Predicted Pos",
                }).assign(**{"Podium %": (df_pred["podium_probability"] * 100).round(1)}),
                hide_index=True,
                use_container_width=True,
            )
    else:
        st.info("👈 Configure year & race in the sidebar, then click **Run Predictions**")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — RACE RESULTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_results:
    st.markdown("### Race Classification")
    if st.button("Load Results", key="btn_results"):
        with st.spinner("Fetching race results..."):
            data = api_get(f"/results/{year}/{round_number}")

        if data:
            st.markdown(f"**{data['event']}** · {data['circuit']}")
            df = pd.DataFrame(data["results"])

            # Position delta
            df["delta"] = df["grid_position"] - df["position"]
            df["delta_str"] = df["delta"].apply(
                lambda x: f"▲{x}" if x > 0 else (f"▼{abs(x)}" if x < 0 else "—")
            )

            fig = go.Figure()
            for _, row in df.iterrows():
                if pd.notna(row["position"]):
                    fig.add_trace(go.Bar(
                        name=row["driver_code"],
                        x=[row["driver_code"]],
                        y=[row["points"]],
                        marker_color=team_color(row["team"]),
                        hovertemplate=f"<b>{row['full_name']}</b><br>P{int(row['position'])} · {row['points']} pts<br>{row['team']}<extra></extra>",
                    ))

            fig.update_layout(
                title="Points Scored",
                plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                font=dict(color="#e5e5e5"), showlegend=False,
                yaxis=dict(gridcolor="#1f1f1f"),
                xaxis=dict(gridcolor="#1f1f1f"),
            )
            st.plotly_chart(fig, use_container_width=True)

            display_cols = ["position", "driver_code", "full_name", "team", "grid_position", "delta_str", "points", "status"]
            st.dataframe(
                df[display_cols].rename(columns={
                    "position": "Pos", "driver_code": "Code", "full_name": "Driver",
                    "team": "Team", "grid_position": "Grid", "delta_str": "Δ", "points": "Pts", "status": "Status"
                }),
                hide_index=True, use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — QUALIFYING
# ─────────────────────────────────────────────────────────────────────────────
with tab_qual:
    st.markdown("### Qualifying Classification")
    if st.button("Load Qualifying", key="btn_qual"):
        with st.spinner("Fetching qualifying data..."):
            data = api_get(f"/qualifying/{year}/{round_number}")
        if data:
            df = pd.DataFrame(data["qualifying"])
            st.markdown(f"**{data['event']}**")
            st.dataframe(
                df.rename(columns={
                    "position": "Pos", "driver_code": "Code", "full_name": "Driver",
                    "team": "Team", "q1": "Q1", "q2": "Q2", "q3": "Q3"
                }),
                hide_index=True, use_container_width=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — LAP TIMES
# ─────────────────────────────────────────────────────────────────────────────
with tab_laps:
    st.markdown("### Lap Time Analysis")
    col1, col2, col3 = st.columns(3)
    with col1:
        session_type_laps = st.selectbox("Session", ["R", "Q", "FP1", "FP2", "FP3"], key="lap_session")
    with col2:
        driver_filter = st.text_input("Driver Code (optional)", placeholder="VER, LEC, NOR...", key="lap_driver")
    with col3:
        st.markdown("&nbsp;")
        load_laps = st.button("Load Laps", key="btn_laps")

    if load_laps:
        path = f"/laps/{year}/{round_number}?session_type={session_type_laps}"
        if driver_filter.strip():
            path += f"&driver={driver_filter.strip().upper()}"
        with st.spinner("Loading lap data..."):
            data = api_get(path)

        if data and data.get("laps"):
            df = pd.DataFrame(data["laps"])
            df = df.dropna(subset=["lap_time_s"])

            # Lap time trend
            fig = px.line(
                df, x="lap_number", y="lap_time_s",
                color="driver",
                color_discrete_map={d: team_color(t) for d, t in zip(df["driver"].unique(), df["team"].unique())},
                title=f"Lap Times — {data['session']}",
                labels={"lap_time_s": "Lap Time (s)", "lap_number": "Lap"},
            )
            fig.update_layout(
                plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                font=dict(color="#e5e5e5"),
                yaxis=dict(gridcolor="#1f1f1f"),
                xaxis=dict(gridcolor="#1f1f1f"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Sector breakdown
            if all(c in df.columns for c in ["sector1_s", "sector2_s", "sector3_s"]):
                fig2 = go.Figure()
                for sector, color in [("sector1_s", "#DC0000"), ("sector2_s", "#FF8000"), ("sector3_s", "#00D2BE")]:
                    fig2.add_trace(go.Box(
                        y=df[sector].dropna(),
                        name=sector.replace("_s", "").replace("sector", "S"),
                        marker_color=color,
                        boxmean=True,
                    ))
                fig2.update_layout(
                    title="Sector Time Distribution",
                    plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                    font=dict(color="#e5e5e5"),
                    yaxis=dict(gridcolor="#1f1f1f", title="Time (s)"),
                )
                st.plotly_chart(fig2, use_container_width=True)

            st.dataframe(df, hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — TELEMETRY
# ─────────────────────────────────────────────────────────────────────────────
with tab_telemetry:
    st.markdown("### Driver Telemetry")
    col1, col2, col3 = st.columns(3)
    with col1:
        tel_driver = st.text_input("Driver Code", placeholder="VER", key="tel_driver")
    with col2:
        tel_lap = st.number_input("Lap Number", min_value=1, value=10, key="tel_lap")
    with col3:
        tel_session = st.selectbox("Session", ["R", "Q"], key="tel_session")

    if st.button("Load Telemetry", key="btn_tel") and tel_driver:
        path = f"/telemetry/{year}/{round_number}/{tel_driver.upper()}?lap_number={tel_lap}&session_type={tel_session}"
        with st.spinner(f"Fetching telemetry for {tel_driver.upper()} lap {tel_lap}..."):
            data = api_get(path)

        if data and data.get("telemetry"):
            df = pd.DataFrame(data["telemetry"])

            fig = make_subplots(
                rows=4, cols=1,
                shared_xaxes=True,
                subplot_titles=["Speed (km/h)", "Throttle (%)", "Brake", "Gear"],
                vertical_spacing=0.06,
            )

            color = team_color(tel_driver)

            fig.add_trace(go.Scatter(x=df["distance"], y=df["speed"], line=dict(color=color, width=2), name="Speed"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df["distance"], y=df["throttle"], line=dict(color="#4ade80", width=1.5), name="Throttle"), row=2, col=1)
            fig.add_trace(go.Scatter(x=df["distance"], y=df["brake"].astype(int), fill="tozeroy",
                                     line=dict(color="#f87171"), name="Brake"), row=3, col=1)
            fig.add_trace(go.Scatter(x=df["distance"], y=df["gear"], line=dict(color="#60a5fa", width=1.5), name="Gear"), row=4, col=1)

            fig.update_layout(
                height=700,
                title=f"{tel_driver.upper()} — Lap {tel_lap} Telemetry",
                plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                font=dict(color="#e5e5e5"),
                showlegend=False,
            )
            fig.update_xaxes(gridcolor="#1f1f1f", title_text="Distance (m)", row=4, col=1)
            for r in range(1, 5):
                fig.update_yaxes(gridcolor="#1f1f1f", row=r, col=1)

            st.plotly_chart(fig, use_container_width=True)

            # Stats
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Max Speed", f"{df['speed'].max():.0f} km/h")
            c2.metric("Avg Speed", f"{df['speed'].mean():.0f} km/h")
            c3.metric("Full Throttle", f"{(df['throttle'] > 95).mean()*100:.0f}%")
            c4.metric("Braking Zones", f"{int(df['brake'].astype(int).diff().clip(0).sum())}")

    else:
        st.info("Enter a driver code (e.g. VER, LEC, NOR) and lap number, then click Load Telemetry")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — TYRE STRATEGY
# ─────────────────────────────────────────────────────────────────────────────
with tab_strategy:
    st.markdown("### Tyre & Pit Strategy")
    if st.button("Load Strategy", key="btn_strat"):
        with st.spinner("Analysing pit stops & stints..."):
            data = api_get(f"/strategy/{year}/{round_number}")

        if data:
            strategy = data["strategy"]

            COMPOUND_COLORS = {
                "SOFT": "#DC0000",
                "MEDIUM": "#FFD700",
                "HARD": "#e5e5e5",
                "INTERMEDIATE": "#4ade80",
                "WET": "#60a5fa",
                "UNKNOWN": "#888",
            }

            fig = go.Figure()
            drivers_sorted = sorted(strategy.keys())

            for i, drv in enumerate(drivers_sorted):
                info = strategy[drv]
                for stint in info["stints"]:
                    fig.add_trace(go.Bar(
                        name=stint["compound"],
                        x=[stint["laps"]],
                        y=[drv],
                        orientation="h",
                        marker_color=COMPOUND_COLORS.get(stint.get("compound", "UNKNOWN"), "#888"),
                        text=f"{stint.get('compound', '?')[:1]} ({stint['laps']})",
                        textposition="inside",
                        hovertemplate=f"<b>{drv}</b><br>{stint.get('compound','?')}<br>Laps {stint['start_lap']}–{stint['end_lap']}<br>{stint['laps']} laps<extra></extra>",
                        showlegend=(i == 0),
                    ))

            fig.update_layout(
                barmode="stack",
                title="Tyre Stint Strategy",
                xaxis_title="Lap Number",
                height=500,
                plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                font=dict(color="#e5e5e5"),
                xaxis=dict(gridcolor="#1f1f1f"),
                yaxis=dict(gridcolor="#1f1f1f"),
                legend=dict(bgcolor="rgba(0,0,0,0.5)"),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Pit count summary
            pit_df = pd.DataFrame([
                {"Driver": drv, "Pit Stops": info["pit_count"], "Compounds": ", ".join(info["compounds_used"])}
                for drv, info in strategy.items()
            ]).sort_values("Driver")
            st.dataframe(pit_df, hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 7 — ML INSIGHTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_ml:
    st.markdown("### ML Model Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Model Performance")
        if st.button("Load Metrics", key="btn_metrics"):
            metrics = api_get("/ml/metrics")
            if metrics:
                model_names = list(metrics.keys())
                accs = [metrics[m]["accuracy"] for m in model_names]
                f1s = [metrics[m]["f1_score"] for m in model_names]

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Accuracy", x=model_names, y=accs,
                                     marker_color=["#6366f1", "#f59e0b", "#DC0000"],
                                     text=[f"{v}%" for v in accs], textposition="outside"))
                fig.add_trace(go.Bar(name="F1 Score", x=model_names, y=f1s,
                                     marker_color=["#6366f1", "#f59e0b", "#DC0000"],
                                     opacity=0.6,
                                     text=[f"{v}" for v in f1s], textposition="outside"))
                fig.update_layout(
                    barmode="group", title="Model Comparison",
                    plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                    font=dict(color="#e5e5e5"),
                    yaxis=dict(gridcolor="#1f1f1f", range=[0, 100]),
                    xaxis=dict(gridcolor="#1f1f1f"),
                )
                st.plotly_chart(fig, use_container_width=True)

                for m in model_names:
                    st.metric(label=m.replace("_", " ").title(),
                              value=f"{metrics[m]['accuracy']}%",
                              delta=f"F1: {metrics[m]['f1_score']}")

    with col2:
        st.markdown("#### Feature Importance")
        fi_model = st.selectbox("Model for importance", ["xgboost", "random_forest", "logistic"], key="fi_model")
        if st.button("Load Feature Importance", key="btn_fi"):
            fi_data = api_get(f"/ml/feature-importance?model={fi_model}")
            if fi_data:
                df_fi = pd.DataFrame(fi_data["features"])
                fig = px.bar(
                    df_fi, x="importance", y="feature",
                    orientation="h",
                    color="importance",
                    color_continuous_scale=["#1f1f1f", "#DC0000"],
                    title=f"Feature Importance — {fi_model}",
                    labels={"importance": "Importance", "feature": "Feature"},
                )
                fig.update_layout(
                    plot_bgcolor="#0f0f0f", paper_bgcolor="#0a0a0a",
                    font=dict(color="#e5e5e5"),
                    yaxis=dict(gridcolor="#1f1f1f", categoryorder="total ascending"),
                    xaxis=dict(gridcolor="#1f1f1f"),
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("#### 🧠 Engineered Features")
    features_info = [
        ("grid_position", "Qualifying/grid position at race start", "High"),
        ("qual_position", "Official qualifying classification", "High"),
        ("rolling_avg_pts", "Average points over last 5 races", "High"),
        ("rolling_avg_finish", "Average finish position over last 5 races", "High"),
        ("rolling_podiums_last5", "Number of podiums in last 5 races", "Medium"),
        ("qual_race_delta", "Avg grid minus finish pos (race gainer metric)", "Medium"),
        ("track_avg_finish", "Historical avg finish at this specific circuit", "Medium"),
        ("track_podium_rate", "% of podiums at this circuit historically", "Medium"),
        ("pit_count", "Number of pit stops in the race", "Low"),
        ("primary_compound", "Most-used tyre compound (encoded)", "Low"),
        ("avg_tyre_life", "Average tyre age per stint", "Low"),
        ("fastest_lap_rank", "Whether driver set personal best laps", "Low"),
        ("is_wet", "Rain/wet race flag (binary)", "Medium"),
    ]
    df_features = pd.DataFrame(features_info, columns=["Feature", "Description", "Importance"])
    st.dataframe(df_features, hide_index=True, use_container_width=True)
