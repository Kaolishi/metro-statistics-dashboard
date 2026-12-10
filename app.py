from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="NYC Subway Operations & Ridership Dashboard",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colour-blind safe palette with deliberate emphasis colours
NAVY = "#1E3A8A"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#94A3B8"
INK = "#0F172A"
GRID = "#E8EDF3"
FONT = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], .stMarkdown, .stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1500px; }

    /* Hero banner */
    .hero {
        background: linear-gradient(120deg, #1E3A8A 0%, #1D4ED8 55%, #0D9488 100%);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 18px;
        color: #FFFFFF;
        box-shadow: 0 6px 18px rgba(30, 58, 138, 0.22);
    }
    .hero h1 { font-size: 1.75rem; font-weight: 800; margin: 0 0 4px 0; color: #FFFFFF; padding: 0; }
    .hero p  { font-size: 0.95rem; margin: 0; color: #DBEAFE; }

    /* Key-insight callout */
    .insight {
        background: #EFF6FF;
        border-left: 5px solid #1E3A8A;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 4px 0 18px 0;
        font-size: 1.02rem;
        font-weight: 600;
        color: #1E293B;
        line-height: 1.4;
    }
    .insight span { display: block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
                    text-transform: uppercase; color: #1E3A8A; margin-bottom: 3px; }

    /* KPI cards */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        transition: box-shadow 0.15s ease, transform 0.15s ease;
        height: 100%;
    }
    .kpi-card:hover { box-shadow: 0 6px 16px rgba(15, 23, 42, 0.12); transform: translateY(-2px); }
    .kpi-label { font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase;
                 letter-spacing: 0.06em; margin-bottom: 4px; }
    .kpi-value { font-size: 1.85rem; font-weight: 800; color: #0F172A; line-height: 1.15; }
    .kpi-sub   { font-size: 0.80rem; color: #475569; margin-top: 5px; }

    /* Chart headings */
    .chart-title { font-size: 1.05rem; font-weight: 700; color: #0F172A; margin: 2px 0 0 0; }
    .chart-sub   { font-size: 0.83rem; color: #64748B; margin: 2px 0 8px 0; }

    /* Chart cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF; border-radius: 12px; border-color: #E2E8F0 !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #E2E8F0; }
    .stTabs [data-baseweb="tab"] { height: 46px; padding: 0 18px; border-radius: 10px 10px 0 0;
                                   font-weight: 600; color: #64748B; }
    .stTabs [aria-selected="true"] { color: #1E3A8A !important; background: #FFFFFF; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E2E8F0; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# UI helpers
# ---------------------------------------------------------
def kpi_card(label: str, value: str, subtitle: str, accent: str = NAVY):
    """Render a KPI card with a coloured left accent bar."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 6px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_header(title: str, subtitle: str = ""):
    st.markdown(
        f'<div class="chart-title">{title}</div><div class="chart-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def insight(text: str):
    st.markdown(f'<div class="insight"><span>Key insight</span>{text}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int, legend: str = "top") -> go.Figure:
    """Apply a consistent, clean look to every chart."""
    legend_cfg = {
        "top": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        "bottom": dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    }[legend]
    fig.update_layout(
        height=height,
        font=dict(family=FONT, size=13, color="#334155"),
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(title_text="", bgcolor="rgba(0,0,0,0)", font=dict(size=12), **legend_cfg),
        hoverlabel=dict(bgcolor="white", bordercolor="#CBD5E1", font=dict(family=FONT, size=12, color=INK)),
        margin=dict(l=10, r=20, t=40 if legend == "top" else 15, b=60 if legend == "bottom" else 30),
    )
    fig.update_xaxes(showline=True, linecolor="#CBD5E1", gridcolor=GRID, zeroline=False,
                     title_font=dict(size=12, color="#64748B"), tickfont=dict(size=12))
    fig.update_yaxes(showline=False, gridcolor=GRID, zeroline=False,
                     title_font=dict(size=12, color="#64748B"), tickfont=dict(size=12))
    return fig


# ---------------------------------------------------------
# Data Loading & K-Means Line Segmentation
# ---------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned MTA Subway dataset...")
def load_clean_data():
    base_dir = Path(__file__).parent
    candidates = [
        base_dir / "data" / "mta_cleaned_filtered.csv",
        base_dir / "mta_cleaned_filtered.csv",
    ]
    local_file = next((p for p in candidates if p.exists()), None)

    if local_file is not None:
        df = pd.read_csv(local_file)
        df["month"] = pd.to_datetime(df["month"])
        source_label = f"Local CSV ({local_file.name})"
    else:
        # Fallback: fetch live CSV and apply the Section 3 cleaning & filtering steps
        url = "https://data.ny.gov/api/views/r7qk-6tcy/rows.csv?accessType=DOWNLOAD"
        df = pd.read_csv(url)
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
        for col in ["division", "line", "period"]:
            df[col] = df[col].astype(str).str.strip()
        df["month"] = pd.to_datetime(df["month"])
        df = df.drop_duplicates().sort_values(["month", "division", "line", "period"]).reset_index(drop=True)
        df = df.drop(columns=["over_five_mins", "over_five_mins_perc"], errors="ignore").reset_index(drop=True)
        source_label = "NY Open Data (Live Fallback)"

    # Enforce dual-division period (Mar 2017+) and valid non-negative platform wait times
    df = df[(df["month"] >= "2017-03-01") & (df["additional_platform_time"] >= 0)].copy().reset_index(drop=True)

    # Ensure required display/derived columns exist
    if "year" not in df.columns:
        df["year"] = df["month"].dt.year
    if "month_num" not in df.columns:
        df["month_num"] = df["month"].dt.month
    if "total_additional_time" not in df.columns:
        df["total_additional_time"] = df["additional_platform_time"] + df["additional_train_time"]
    df["cjtp_pct"] = df["customer_journey_time_performance"] * 100.0

    # K-Means operational line segmentation (k = 3)
    line_prof = df.pivot_table(
        index="line",
        columns="period",
        values=[
            "num_passengers",
            "additional_platform_time",
            "additional_train_time",
            "customer_journey_time_performance",
        ],
        aggfunc="mean",
    ).fillna(0)
    line_prof.columns = [f"{m}_{p}" for m, p in line_prof.columns]

    X_line = StandardScaler().fit_transform(line_prof)
    km = KMeans(n_clusters=3, n_init=20, random_state=42)
    line_prof["cluster_raw"] = km.fit_predict(X_line)

    # Order cluster labels consistently by mean peak reliability
    cluster_order = (
        line_prof.groupby("cluster_raw")["customer_journey_time_performance_peak"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    cluster_names = {
        cluster_order[0]: "High-Delay B-Div Lines",
        cluster_order[1]: "High-Volume Reliable Core",
        cluster_order[2]: "Low-Volume Shuttles",
    }
    df["cluster_profile"] = df["line"].map(line_prof["cluster_raw"].map(cluster_names).to_dict())

    return df, source_label


# ---------------------------------------------------------
# Forecasting Pipeline (Holt-Winters vs. Seasonal Naive)
# ---------------------------------------------------------
@st.cache_data(show_spinner="Running Holt-Winters projection model...")
def run_projection_model(df: pd.DataFrame, start_date: str = "2017-03-01", forecast_horizon: int = 6):
    # Aggregate system-wide monthly ridership on a strict monthly frequency
    monthly = (
        df[df["month"] >= start_date]
        .groupby("month", as_index=True)["num_passengers"]
        .sum()
        .asfreq("MS")
    )

    # Hold out the final 20% of months as the validation/test set
    n_test = max(12, int(round(len(monthly) * 0.20)))
    train = monthly.iloc[:-n_test]
    test = monthly.iloc[-n_test:]

    # Baseline: Seasonal Naive (same month one year earlier)
    naive_pred = monthly.shift(12).loc[test.index]

    # Holt-Winters Exponential Smoothing (additive trend + 12-month seasonality)
    hw_test_fit = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    hw_test_pred = hw_test_fit.forecast(len(test))

    def calc_metrics(y_true, y_hat):
        mae = float(np.mean(np.abs(y_true - y_hat)))
        mape = float(np.mean(np.abs((y_true - y_hat) / y_true)) * 100.0)
        return mae, mape

    naive_mae, naive_mape = calc_metrics(test, naive_pred)
    hw_mae, hw_mape = calc_metrics(test, hw_test_pred)

    # Refit on the full selected window to forecast future months with a 95% band
    hw_full_fit = ExponentialSmoothing(
        monthly, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    future_forecast = hw_full_fit.forecast(forecast_horizon)
    resid_std = float(np.std(hw_full_fit.resid, ddof=1))
    steps = np.arange(1, forecast_horizon + 1)
    margin_95 = 1.96 * resid_std * np.sqrt(steps)

    forecast_df = pd.DataFrame(
        {
            "month": future_forecast.index,
            "projected": future_forecast.values,
            "lower_95": np.maximum(0, future_forecast.values - margin_95),
            "upper_95": future_forecast.values + margin_95,
        }
    )

    return {
        "monthly": monthly,
        "train": train,
        "test": test,
        "naive_pred": naive_pred,
        "hw_test_pred": hw_test_pred,
        "naive_mae": naive_mae,
        "naive_mape": naive_mape,
        "hw_mae": hw_mae,
        "hw_mape": hw_mape,
        "forecast_df": forecast_df,
    }


df, data_source = load_clean_data()

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
st.sidebar.title("🚇 MTA Operations Filters")
st.sidebar.caption("Stakeholder: Director of Subway Planning & Operations, MTA NYCT")

all_divisions = sorted(df["division"].unique())
selected_divisions = st.sidebar.multiselect(
    "Subway Division",
    options=all_divisions,
    default=all_divisions,
)

all_periods = sorted(df["period"].unique())
selected_periods = st.sidebar.multiselect(
    "Service Period",
    options=all_periods,
    default=all_periods,
)

available_lines = sorted(df[df["division"].isin(selected_divisions)]["line"].unique())
selected_lines = st.sidebar.multiselect(
    "Subway Line(s) (leave all selected for network view)",
    options=available_lines,
    default=available_lines,
)

min_yr, max_yr = int(df["year"].min()), int(df["year"].max())
year_range = st.sidebar.slider(
    "Reporting Year Range",
    min_value=min_yr,
    max_value=max_yr,
    value=(min_yr, max_yr),
)

# Apply sidebar selections to the descriptive view
filtered_df = df[
    (df["division"].isin(selected_divisions))
    & (df["period"].isin(selected_periods))
    & (df["line"].isin(selected_lines))
    & (df["year"].between(year_range[0], year_range[1]))
].copy()

st.sidebar.divider()
st.sidebar.caption(
    f"Showing **{len(filtered_df):,}** of **{len(df):,}** cleaned records "
    f"({year_range[0]}–{year_range[1]}).\n\nData source: `{data_source}`"
)

# ---------------------------------------------------------
# Hero banner & Two-Page Layout
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🚇 NYC Subway Operations &amp; Ridership Dashboard</h1>
        <p>Customer journey reliability, line segmentation (K-Means) and ridership forecasting (Holt-Winters) · MTA New York City Transit</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_desc, tab_pred = st.tabs(
    ["📊 Page 1: Descriptive Operations View", "📈 Page 2: Predictive Ridership Projection"]
)

# =========================================================
# PAGE 1: DESCRIPTIVE OPERATIONS VIEW
# =========================================================
with tab_desc:
    insight(
        "B-Division routes drive subway delays, while peak service outperforms off-peak reliability by 2.0 points."
    )

    if filtered_df.empty:
        st.warning("No records match your current sidebar filters. Please widen your selection.")
    else:
        n_months = filtered_df["month"].nunique()
        avg_monthly_ridership = filtered_df["num_passengers"].sum() / max(n_months, 1)
        mean_cjtp = filtered_df["cjtp_pct"].mean()
        mean_total_delay = filtered_df["total_additional_time"].mean()
        mean_apt = filtered_df["additional_platform_time"].mean()
        mean_att = filtered_df["additional_train_time"].mean()

        line_delays = (
            filtered_df.groupby(["line", "division"], as_index=False)
            .agg(
                avg_delay=("total_additional_time", "mean"),
                avg_apt=("additional_platform_time", "mean"),
                avg_att=("additional_train_time", "mean"),
                avg_cjtp=("cjtp_pct", "mean"),
                avg_riders=("num_passengers", "mean"),
            )
            .sort_values("avg_delay", ascending=False)
        )
        worst_row = line_delays.iloc[0]

        # Top KPI Row
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi_card(
                "Avg Monthly Ridership",
                f"{avg_monthly_ridership / 1e6:.1f}M",
                f"Across {n_months} active months",
                NAVY,
            )
        with k2:
            kpi_card(
                "Average On-Time (CJTP)",
                f"{mean_cjtp:.1f}%",
                "Journeys within 5 mins of schedule",
                TEAL,
            )
        with k3:
            kpi_card(
                "Mean Extra Delay / Trip",
                f"{mean_total_delay:.2f} min",
                f"{mean_apt:.2f}m platform + {mean_att:.2f}m train",
                AMBER,
            )
        with k4:
            kpi_card(
                "Highest-Delay Line",
                f"Line {worst_row['line']}",
                f"{worst_row['avg_delay']:.2f} min avg delay ({worst_row['avg_cjtp']:.1f}% CJTP)",
                CRIMSON,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 1: Delay ranking (left) + Reliability by division & cluster map (right)
        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            with st.container(border=True):
                chart_header(
                    "Which lines lose riders the most time?",
                    "Average extra minutes per trip (platform wait + in-train delay). Top 5 highlighted.",
                )
                top_5_lines = set(line_delays.head(5)["line"])
                line_delays["Highlight"] = line_delays["line"].apply(
                    lambda x: "Top 5 longest delays" if x in top_5_lines else "Other lines"
                )
                plot_bar = line_delays.sort_values("avg_delay", ascending=True)

                fig_bar = px.bar(
                    plot_bar,
                    x="avg_delay",
                    y="line",
                    orientation="h",
                    color="Highlight",
                    category_orders={"Highlight": ["Top 5 longest delays", "Other lines"]},
                    color_discrete_map={"Top 5 longest delays": CRIMSON, "Other lines": SLATE},
                    text=plot_bar["avg_delay"].map(lambda v: f"{v:.2f}"),
                    custom_data=["division", "avg_apt", "avg_att", "avg_cjtp"],
                )
                fig_bar.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11),
                    hovertemplate=(
                        "<b>Line %{y}</b> (%{customdata[0]})<br>"
                        "Total delay: <b>%{x:.2f} min</b><br>"
                        "Platform wait: %{customdata[1]:.2f} min<br>"
                        "In-train: %{customdata[2]:.2f} min<br>"
                        "On-time (CJTP): %{customdata[3]:.1f}%<extra></extra>"
                    ),
                )
                fig_bar.add_vline(
                    x=mean_total_delay,
                    line_dash="dot",
                    line_color=INK,
                    line_width=1.3,
                    annotation_text=f"Network avg {mean_total_delay:.2f}",
                    annotation_position="bottom right",
                    annotation_font=dict(size=11, color=INK),
                )
                style_fig(fig_bar, height=640)
                fig_bar.update_layout(
                    bargap=0.25,
                    xaxis=dict(range=[0, max(plot_bar["avg_delay"].max() * 1.15, 1.0)]),
                    xaxis_title="Average extra delay per trip (minutes)",
                    yaxis_title=None,
                    yaxis=dict(type="category", tickfont=dict(size=12)),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        with col_right:
            with st.container(border=True):
                chart_header(
                    "Peak vs. off-peak reliability",
                    "Average % of journeys completed within 5 minutes of schedule (CJTP).",
                )
                grp = filtered_df.groupby(["division", "period"], as_index=False)["cjtp_pct"].mean()
                grp["period"] = grp["period"].map({"peak": "Peak", "offpeak": "Off-peak"}).fillna(grp["period"])
                fig_grp = px.bar(
                    grp,
                    x="division",
                    y="cjtp_pct",
                    color="period",
                    barmode="group",
                    category_orders={"period": ["Peak", "Off-peak"]},
                    color_discrete_map={"Peak": NAVY, "Off-peak": AMBER},
                    text=grp["cjtp_pct"].map(lambda v: f"{v:.1f}%"),
                )
                fig_grp.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{x} · %{fullData.name}<br>CJTP: <b>%{y:.1f}%</b><extra></extra>",
                )
                style_fig(fig_grp, height=270)
                fig_grp.update_layout(
                    bargap=0.35,
                    bargroupgap=0.08,
                    xaxis_title=None,
                    yaxis_title="Average CJTP (%)",
                    yaxis=dict(range=[0, 105], dtick=25),
                )
                st.plotly_chart(fig_grp, use_container_width=True)

            with st.container(border=True):
                chart_header(
                    "Three operational line clusters (K-Means)",
                    "Each dot is one line: average ridership vs. average on-time performance.",
                )
                line_pts = filtered_df.groupby(["line", "cluster_profile"], as_index=False).agg(
                    riders=("num_passengers", "mean"),
                    cjtp=("cjtp_pct", "mean"),
                    delay=("total_additional_time", "mean"),
                )
                line_pts["riders_m"] = line_pts["riders"] / 1e6
                fig_scat = px.scatter(
                    line_pts,
                    x="riders_m",
                    y="cjtp",
                    color="cluster_profile",
                    text="line",
                    color_discrete_map={
                        "High-Delay B-Div Lines": CRIMSON,
                        "High-Volume Reliable Core": NAVY,
                        "Low-Volume Shuttles": TEAL,
                    },
                    custom_data=["line", "delay"],
                )
                fig_scat.update_traces(
                    marker=dict(size=15, line=dict(width=1.5, color="white"), opacity=0.92),
                    textposition="top center",
                    textfont=dict(size=11, color=INK),
                    hovertemplate=(
                        "<b>Line %{customdata[0]}</b><br>"
                        "Avg monthly riders: %{x:.2f}M<br>"
                        "On-time (CJTP): %{y:.1f}%<br>"
                        "Extra delay: %{customdata[1]:.2f} min<extra></extra>"
                    ),
                )
                style_fig(fig_scat, height=360, legend="bottom")
                fig_scat.update_layout(
                    xaxis_title="Average monthly passengers per line (millions)",
                    yaxis_title="On-time performance, CJTP (%)",
                )
                st.plotly_chart(fig_scat, use_container_width=True)

        # Row 2: Monthly Ridership Trajectory by Division
        with st.container(border=True):
            chart_header(
                "Ridership collapsed in April 2020 and has been recovering since",
                "Total monthly subway ridership by division (millions of passengers).",
            )
            monthly_div = filtered_df.groupby(["month", "division"], as_index=False).agg(
                total_riders=("num_passengers", "sum"),
                avg_cjtp=("cjtp_pct", "mean"),
            )
            monthly_div["riders_m"] = monthly_div["total_riders"] / 1e6
            fig_trend = px.line(
                monthly_div,
                x="month",
                y="riders_m",
                color="division",
                color_discrete_map={"A DIVISION": NAVY, "B DIVISION": AMBER},
            )
            fig_trend.update_traces(
                line=dict(width=2.6),
                hovertemplate="%{fullData.name}<br>%{y:.1f}M riders<extra></extra>",
            )
            # Draw April 2020 reference line only if 2020 is within the selected range
            if year_range[0] <= 2020 <= year_range[1]:
                fig_trend.add_shape(
                    type="line",
                    x0="2020-04-01",
                    x1="2020-04-01",
                    y0=0,
                    y1=1,
                    yref="paper",
                    line=dict(color=CRIMSON, width=1.5, dash="dash"),
                )
                fig_trend.add_annotation(
                    x="2020-04-01",
                    y=1.0,
                    yref="paper",
                    text="Apr 2020: COVID-19 shock",
                    showarrow=False,
                    font=dict(color=CRIMSON, size=11),
                    xanchor="left",
                    xshift=6,
                )
            style_fig(fig_trend, height=360)
            fig_trend.update_layout(
                hovermode="x unified",
                xaxis_title=None,
                yaxis_title="Monthly ridership (millions)",
                yaxis=dict(rangemode="tozero"),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        # Cluster membership reference
        with st.expander("🔎 Which lines belong to each cluster?"):
            members = (
                filtered_df.groupby("cluster_profile")["line"]
                .apply(lambda s: ", ".join(sorted(s.unique())))
                .reset_index()
                .rename(columns={"cluster_profile": "Cluster", "line": "Lines"})
            )
            st.dataframe(members, use_container_width=True, hide_index=True)

# =========================================================
# PAGE 2: PREDICTIVE RIDERSHIP PROJECTION VIEW
# =========================================================
with tab_pred:
    insight(
        "Holt-Winters projects 107.5M–148.7M monthly riders (Nov 2026–Apr 2027), "
        "while COVID-19 trend bias favours the Seasonal Naïve baseline."
    )

    # Interactive Model Controls
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1, 1])
        with ctrl1:
            regime_choice = st.radio(
                "Training Window",
                options=[
                    "Full Dual-Division History (Mar 2017 – Oct 2026) [Report Default]",
                    "Post-COVID Recovery Only (Jan 2022 – Oct 2026)",
                ],
                horizontal=False,
            )
        with ctrl2:
            horizon = st.slider("Projection Horizon (Months)", min_value=3, max_value=6, value=6)
        with ctrl3:
            show_naive = st.checkbox("Overlay Seasonal Naïve Baseline", value=True)
            show_ci = st.checkbox("Show 95% Prediction Interval", value=True)

    start_dt = "2017-03-01" if "2017" in regime_choice else "2022-01-01"
    res = run_projection_model(df, start_date=start_dt, forecast_horizon=horizon)
    fc_df = res["forecast_df"]

    st.markdown("<br>", unsafe_allow_html=True)

    # Model-Performance KPI Cards
    p1, p2, p3, p4 = st.columns(4)
    mape_diff = res["hw_mape"] - res["naive_mape"]
    diff_label = f"+{mape_diff:.2f} pp vs. Baseline" if mape_diff > 0 else f"{mape_diff:.2f} pp vs. Baseline"

    with p1:
        kpi_card(
            "Holt-Winters Test MAPE",
            f"{res['hw_mape']:.2f}%",
            diff_label,
            CRIMSON if mape_diff > 0 else TEAL,
        )
    with p2:
        kpi_card(
            "Seasonal Naïve MAPE (Baseline)",
            f"{res['naive_mape']:.2f}%",
            f"Test MAE: {res['naive_mae'] / 1e6:.2f}M riders",
            TEAL,
        )
    with p3:
        kpi_card(
            "Holt-Winters Test MAE",
            f"{res['hw_mae'] / 1e6:.2f}M",
            f"Held-out test: {len(res['test'])} months",
            AMBER,
        )
    with p4:
        kpi_card(
            f"{horizon}-Month Forecast Range",
            f"{fc_df['projected'].min() / 1e6:.1f}M – {fc_df['projected'].max() / 1e6:.1f}M",
            f"Peak in {fc_df.loc[fc_df['projected'].idxmax(), 'month'].strftime('%b %Y')}",
            NAVY,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Chart 5: Historical Trend + Held-Out Validation + Future Projection
    with st.container(border=True):
        chart_header(
            "System-wide monthly ridership: history, validation and projection",
            "Shaded band = held-out validation window (last 20% of months). Red line = future projection.",
        )
        fig_fc = go.Figure()

        # Shade the validation window
        fig_fc.add_vrect(
            x0=res["test"].index[0],
            x1=res["test"].index[-1],
            fillcolor="#F1F5F9",
            opacity=0.9,
            layer="below",
            line_width=0,
        )
        fig_fc.add_annotation(
            x=res["test"].index[0],
            y=1.0,
            yref="paper",
            text="Validation window",
            showarrow=False,
            xanchor="left",
            xshift=4,
            font=dict(size=11, color="#64748B"),
        )

        fig_fc.add_trace(
            go.Scatter(
                x=res["train"].index,
                y=res["train"].values / 1e6,
                mode="lines",
                name="Training history",
                line=dict(color=NAVY, width=2.4),
                hovertemplate="%{x|%b %Y}: <b>%{y:.1f}M</b><extra>Training</extra>",
            )
        )

        fig_fc.add_trace(
            go.Scatter(
                x=res["test"].index,
                y=res["test"].values / 1e6,
                mode="lines+markers",
                name="Actual (held-out)",
                line=dict(color=INK, width=2.6),
                marker=dict(size=5),
                hovertemplate="%{x|%b %Y}: <b>%{y:.1f}M</b><extra>Actual</extra>",
            )
        )

        if show_naive:
            fig_fc.add_trace(
                go.Scatter(
                    x=res["naive_pred"].index,
                    y=res["naive_pred"].values / 1e6,
                    mode="lines",
                    name=f"Seasonal Naïve (MAPE {res['naive_mape']:.2f}%)",
                    line=dict(color=TEAL, width=2.2, dash="dot"),
                    hovertemplate="%{x|%b %Y}: <b>%{y:.1f}M</b><extra>Seasonal Naïve</extra>",
                )
            )

        fig_fc.add_trace(
            go.Scatter(
                x=res["hw_test_pred"].index,
                y=res["hw_test_pred"].values / 1e6,
                mode="lines",
                name=f"Holt-Winters fit (MAPE {res['hw_mape']:.2f}%)",
                line=dict(color=AMBER, width=2.2, dash="dash"),
                hovertemplate="%{x|%b %Y}: <b>%{y:.1f}M</b><extra>Holt-Winters fit</extra>",
            )
        )

        if show_ci:
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([fc_df["month"], fc_df["month"].iloc[::-1]]),
                    y=pd.concat([fc_df["upper_95"] / 1e6, (fc_df["lower_95"] / 1e6).iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(220, 38, 38, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="95% prediction interval",
                )
            )

        fig_fc.add_trace(
            go.Scatter(
                x=fc_df["month"],
                y=fc_df["projected"] / 1e6,
                mode="lines+markers+text",
                text=[f"{v / 1e6:.0f}M" for v in fc_df["projected"]],
                textposition="top center",
                textfont=dict(size=11, color=CRIMSON),
                name=f"Holt-Winters {horizon}-month projection",
                line=dict(color=CRIMSON, width=3),
                marker=dict(size=8, line=dict(width=1.5, color="white")),
                hovertemplate="%{x|%b %Y}: <b>%{y:.1f}M</b><extra>Projection</extra>",
            )
        )

        style_fig(fig_fc, height=470, legend="bottom")
        fig_fc.update_layout(
            hovermode="x unified",
            xaxis_title=None,
            yaxis_title="Monthly ridership (millions)",
            yaxis=dict(rangemode="tozero"),
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Forecast Table & Plain-English Takeaway
    t_col, note_col = st.columns([1.3, 1])
    with t_col:
        with st.container(border=True):
            chart_header(
                f"Projected monthly ridership ({fc_df['month'].min().strftime('%b %Y')} – "
                f"{fc_df['month'].max().strftime('%b %Y')})",
                "Point forecast with 95% prediction bounds (millions of riders).",
            )
            display_fc = pd.DataFrame(
                {
                    "Forecast Month": fc_df["month"].dt.strftime("%Y-%m"),
                    "Projected Riders (M)": (fc_df["projected"] / 1e6).round(2),
                    "95% Lower Bound (M)": (fc_df["lower_95"] / 1e6).round(2),
                    "95% Upper Bound (M)": (fc_df["upper_95"] / 1e6).round(2),
                }
            )
            st.dataframe(display_fc, use_container_width=True, hide_index=True)

    with note_col:
        with st.container(border=True):
            chart_header("Operational model interpretation", "What the validation results mean in plain English.")
            if "2017" in regime_choice:
                st.info(
                    "**Why Seasonal Naïve beats Holt-Winters here:** Because the 2017–2024 training "
                    "window includes both the ~200M pre-pandemic baseline and the 2020 COVID-19 collapse "
                    "(<10M), Holt-Winters fits a downward long-term trend and under-predicts post-2022 "
                    "recovery. Switching to the post-2022 regime toggle removes this structural-break bias."
                )
            else:
                st.success(
                    "**Post-COVID Regime View:** Restricting training to Jan 2022 – Oct 2026 removes "
                    "the 2020 structural break, tightening the 95% prediction interval and tracking recent "
                    "seasonal recovery more closely."
                )
