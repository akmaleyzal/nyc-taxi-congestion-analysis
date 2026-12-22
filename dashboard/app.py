"""Dashboard Mobilitas Taksi Kuning NYC (1 Layar 16:9 — Kelompok 3).

Gaya visual: Royal Blue & Soft Lavender (panel putih bersih, hero KPI banner
biru solid berisi angka + penjelasan singkat saja, tab segmented_control bersih,
dan judul grafik yang menyatakan temuan serta korelasi terhadap P1–P3).

Menjawab 3 pertanyaan prioritas proyek secara pragmatis dalam satu layar
tanpa sidebar dan tanpa menggulir (Komponen Wajib #7 + B7).
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Dashboard Mobilitas NYC — Kelompok 3",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent.parent
DM_DIR = BASE_DIR / "data" / "datamart"

PERIOD_OPTIONS = [
    "Semua (3 Kuartal)",
    "2024Q1 (Pra)",
    "2024Q4 (Pra)",
    "2025Q1 (CRZ 5 Jan)",
]
PERIOD_MAP = {
    "Semua (3 Kuartal)": None,
    "2024Q1 (Pra)": "2024Q1",
    "2024Q4 (Pra)": "2024Q4",
    "2025Q1 (CRZ 5 Jan)": "2025Q1",
}
REGION_OPTIONS = ["Semua", "CBD", "Non-CBD", "Bandara"]
WEATHER_OPTIONS = ["Semua", "Kering (≥0°C)", "Dingin (<0°C)", "Hujan", "Salju"]
WEATHER_ORDER = ["Kering (≥0°C)", "Dingin (<0°C)", "Hujan", "Salju"]
REGION_ORDER = ["CBD", "Non-CBD", "Bandara"]

# --- Palet Royal Blue / Periwinkle / Soft Lavender (sesuai referensi) ---
NAVY_TITLE = "#1d3575"
ROYAL_BLUE = "#2b5ce6"
ROSE_ALERT = "#e11d48"

REGION_FILL = {
    "CBD": "#3b6cf5",
    "Non-CBD": "#a5befc",
    "Bandara": "#ddd2fd",
}
REGION_BORDER = {
    "CBD": "#2450d3",
    "Non-CBD": "#6389f5",
    "Bandara": "#947ef0",
}

# --- CSS: Soft blue-gray canvas, elevated white cards, royal-blue KPI banner ---
st.markdown(
    """
    <style>
        .stApp {
            background-color: #edf0f7;
            color: #1e293b;
            font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
        }
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        section[data-testid="stSidebar"],
        div[data-testid="stSidebarCollapsedControl"],
        #MainMenu, footer {
            display: none !important;
            height: 0 !important;
        }
        .block-container {
            padding-top: 0.72rem !important;
            padding-bottom: 0.35rem !important;
            padding-left: 1.15rem !important;
            padding-right: 1.15rem !important;
            max-width: 100% !important;
        }
        div[data-testid="stVerticalBlock"] {
            gap: 0.52rem !important;
        }
        div[data-testid="stHorizontalBlock"] {
            gap: 0.68rem !important;
        }
        .dash-title {
            font-size: 1.38rem;
            font-weight: 800;
            color: #1d3575;
            line-height: 1.18;
            margin: 0 0 0.14rem 0;
            letter-spacing: -0.015em;
        }
        .dash-sub {
            font-size: 0.75rem;
            color: #64748b;
            margin: 0;
            line-height: 1.25;
        }
        div[data-testid="stSelectbox"] {
            margin-bottom: 0 !important;
        }
        div[data-testid="stSelectbox"] label {
            margin-bottom: 0.10rem !important;
            min-height: 0 !important;
        }
        div[data-testid="stSelectbox"] label p {
            color: #1d3575 !important;
            font-size: 0.68rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #1d3575 !important;
            border: 1px solid #d4dceb !important;
            border-radius: 8px !important;
            min-height: 32px !important;
            font-size: 0.80rem !important;
            box-shadow: 0 1px 3px rgba(35, 65, 160, 0.04) !important;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
            color: #1d3575 !important;
            fill: #1d3575 !important;
        }
        /* Unified Royal-Blue Hero KPI Banner (simple: label + value only) */
        .hero-kpi-banner {
            background: linear-gradient(135deg, #2e60eb 0%, #2450d3 100%);
            border-radius: 12px;
            padding: 0.66rem 0.50rem;
            box-shadow: 0 6px 18px rgba(36, 80, 211, 0.18);
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            align-items: center;
            height: 68px;
            box-sizing: border-box;
        }
        .hero-kpi-item {
            padding: 0 1.05rem;
            border-right: 1px solid rgba(255, 255, 255, 0.22);
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .hero-kpi-item:last-child {
            border-right: none;
        }
        .hero-kpi-label {
            font-size: 0.72rem;
            font-weight: 500;
            color: rgba(255, 255, 255, 0.88);
            line-height: 1.15;
            margin-bottom: 0.18rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .hero-kpi-val {
            font-size: 1.50rem;
            font-weight: 700;
            color: #ffffff;
            line-height: 1.05;
            letter-spacing: -0.01em;
            white-space: nowrap;
        }
        .hero-kpi-unit {
            font-size: 0.80rem;
            font-weight: 500;
            color: rgba(255, 255, 255, 0.86);
            margin-left: 0.28rem;
        }
        /* Elevated white chart panels */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff !important;
            border: 1px solid #e4e9f5 !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 16px rgba(35, 65, 160, 0.055) !important;
            padding: 0.56rem 0.78rem 0.34rem 0.78rem !important;
        }
        .card-title {
            font-size: 0.81rem;
            font-weight: 700;
            color: #1d3575;
            line-height: 1.24;
            margin: 0 0 0.12rem 0;
        }
        .card-sub {
            font-size: 0.69rem;
            color: #64748b;
            line-height: 1.24;
            margin: 0 0 0.24rem 0;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        /* Clean segmented_control tab bar matching reference */
        div[data-testid="stButtonGroup"],
        div[data-testid="stSegmentedControl"] {
            margin: 0 !important;
            display: flex !important;
            justify-content: flex-end !important;
        }
        div[data-testid="stButtonGroup"] button,
        div[data-testid="stSegmentedControl"] button {
            font-size: 0.68rem !important;
            font-weight: 600 !important;
            padding: 0.16rem 0.44rem !important;
            min-height: 25px !important;
            border-radius: 7px !important;
            border: 1px solid #dce4f5 !important;
            background-color: #ffffff !important;
            color: #64748b !important;
            white-space: nowrap !important;
        }
        div[data-testid="stButtonGroup"] button[aria-pressed="true"],
        div[data-testid="stButtonGroup"] button[aria-checked="true"],
        div[data-testid="stButtonGroup"] button[kind*="Active"],
        div[data-testid="stSegmentedControl"] button[aria-pressed="true"],
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[kind*="Active"] {
            background-color: #edf2fe !important;
            color: #2b5ce6 !important;
            border-color: #93b4fc !important;
            font-weight: 700 !important;
        }
        div[data-testid="stButtonGroup"] button:hover,
        div[data-testid="stSegmentedControl"] button:hover {
            color: #1d3575 !important;
            border-color: #b7cafc !important;
        }
        /* Clean audit table matching reference palette */
        table.op-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.74rem;
            margin-top: 0.18rem;
        }
        table.op-table th {
            text-align: left;
            color: #1d3575;
            font-weight: 700;
            padding: 0.36rem 0.42rem;
            border-bottom: 1.5px solid #d4dceb;
            font-size: 0.69rem;
            background: #f2f5fc;
        }
        table.op-table th.num, table.op-table td.num {
            text-align: right;
        }
        table.op-table td {
            padding: 0.36rem 0.42rem;
            border-bottom: 1px solid #eef2f9;
            color: #1e293b;
        }
        table.op-table tr:last-child td {
            border-bottom: none;
        }
        .pill {
            display: inline-block;
            padding: 0.10rem 0.44rem;
            border-radius: 999px;
            font-size: 0.65rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .pill-ok   { background: #dcfce7; color: #166534; }
        .pill-warn { background: #fef3c7; color: #92400e; }
        .pill-bad  { background: #fee2e2; color: #991b1b; }
        .pill-reg  { background: #edf2fe; color: #2450d3; }
        .foot-note {
            font-size: 0.67rem;
            color: #64748b;
            margin: 0.08rem 0 0 0;
            display: flex;
            justify-content: space-between;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_datamarts() -> dict[str, pd.DataFrame]:
    """Load and precompute vectorized columns from the 9 Data Mart tables."""
    dim_date = pd.read_parquet(DM_DIR / "dim_date.parquet")
    dim_date["date"] = pd.to_datetime(dim_date["date"])

    dim_zone = pd.read_parquet(DM_DIR / "dim_zone.parquet")
    dim_zone["Zone"] = dim_zone["Zone"].fillna("Unknown")

    daily = pd.read_parquet(DM_DIR / "fact_policy_daily.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.merge(
        dim_date[["date", "period", "policy_phase"]],
        on="date",
        how="left",
    )
    daily["mph_w"] = daily["median_mph"] * daily["trips"]
    daily["dur_w"] = daily["median_duration_min"] * daily["trips"]

    zh = pd.read_parquet(DM_DIR / "fact_zone_hour.parquet")
    zh["date"] = pd.to_datetime(zh["date"])
    zh = zh.merge(
        dim_zone[["LocationID", "region", "Zone"]],
        left_on="zone",
        right_on="LocationID",
        how="left",
    ).merge(
        dim_date[["date", "policy_phase"]],
        on="date",
        how="left",
    )
    zh["mph_w"] = zh["median_mph"] * zh["n_trip"]
    zh["dur_w"] = zh["median_duration_min"] * zh["n_trip"]
    zh["weather4"] = np.select(
        [
            zh["weather_cat"] == "Hujan",
            zh["weather_cat"] == "Salju",
            zh["temp_c"].notna() & (zh["temp_c"] < 0),
        ],
        ["Hujan", "Salju", "Dingin (<0°C)"],
        default="Kering (≥0°C)",
    )

    zh_w = zh[["zone", "hour", "weather4"]].drop_duplicates(subset=["zone", "hour"])

    c_pred = pd.read_parquet(DM_DIR / "fact_congestion_pred.parquet")
    c_pred = c_pred[c_pred["model"] == "XGBoost"].copy()
    c_pred["date"] = pd.to_datetime(c_pred["date"])
    c_pred["zone_id"] = c_pred["zone"].round().astype(int)
    c_pred = c_pred.merge(
        dim_zone[["LocationID", "Zone", "region"]],
        left_on="zone_id",
        right_on="LocationID",
        how="left",
    ).merge(
        zh_w,
        on=["zone", "hour"],
        how="left",
    )
    fallback_w4 = pd.Series(
        np.where(c_pred["weather_cat"].isin(["Hujan", "Salju"]), c_pred["weather_cat"], "Kering (≥0°C)"),
        index=c_pred.index,
    )
    c_pred["weather4"] = c_pred["weather4"].fillna(fallback_w4)

    mc = pd.read_csv(DM_DIR / "model_metrics_congestion.csv")
    md = pd.read_csv(DM_DIR / "model_metrics_demand.csv")

    return {
        "dim_date": dim_date,
        "dim_zone": dim_zone,
        "daily": daily,
        "zh": zh,
        "c_pred": c_pred,
        "mc": mc,
        "md": md,
    }


def fmt_id(val: float, dec: int = 1) -> str:
    return f"{val:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_fee_compact(val: float) -> tuple[str, str]:
    if val >= 1_000_000:
        return f"${fmt_id(val / 1_000_000, 2)}", "juta"
    return f"${fmt_int(val)}", ""


def build_base_layout(height: int, margin: dict | None = None) -> dict:
    return dict(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Segoe UI, system-ui, sans-serif", color="#475569", size=10.5),
        height=height,
        margin=margin or dict(l=42, r=12, t=24, b=26),
    )


def main() -> None:
    data = load_datamarts()
    daily_all = data["daily"]
    zh_all = data["zh"]
    c_pred_all = data["c_pred"]
    mc = data["mc"]
    md = data["md"]

    # --- HEADER & 3 GLOBAL FILTERS (B7) ---
    hc0, hc1, hc2, hc3 = st.columns([4.5, 1.45, 1.15, 1.40], vertical_alignment="center")
    with hc0:
        st.markdown(
            """
            <div class="dash-title">Dashboard Mobilitas Taksi Kuning NYC</div>
            <p class="dash-sub">
                Kelompok 3 · 3 Kuartal (2024Q1, 2024Q4, 2025Q1) · CRZ 5 Jan 2025 · NOAA 3 Stasiun · XGBoost (&lt; p25)
            </p>
            """,
            unsafe_allow_html=True,
        )
    with hc1:
        sel_period_lbl = st.selectbox("Periode", PERIOD_OPTIONS, index=0, key="f_period")
    with hc2:
        sel_region = st.selectbox("Wilayah", REGION_OPTIONS, index=0, key="f_region")
    with hc3:
        sel_weather = st.selectbox("Cuaca", WEATHER_OPTIONS, index=0, key="f_weather")

    sel_period = PERIOD_MAP[sel_period_lbl]

    # --- APPLY GLOBAL FILTERS ---
    zh_f = zh_all.copy()
    daily_f = daily_all.copy()
    if sel_period is not None:
        zh_f = zh_f[zh_f["period"] == sel_period]
        daily_f = daily_f[daily_f["period"] == sel_period]
    if sel_region != "Semua":
        zh_f = zh_f[zh_f["region"] == sel_region]
        daily_f = daily_f[daily_f["region"] == sel_region]
    if sel_weather != "Semua":
        zh_f = zh_f[zh_f["weather4"] == sel_weather]

    if sel_weather == "Semua":
        kpi_df = daily_f.groupby(["date", "period", "policy_phase", "region"], as_index=False).agg(
            trips=("trips", "sum"),
            revenue=("revenue", "sum"),
            cbd_fee=("cbd_fee_total", "sum"),
            mph_w=("mph_w", "sum"),
            dur_w=("dur_w", "sum"),
        )
    else:
        kpi_df = zh_f.groupby(["date", "period", "policy_phase", "region"], as_index=False).agg(
            trips=("n_trip", "sum"),
            revenue=("revenue", "sum"),
            cbd_fee=("cbd_fee_total", "sum"),
            mph_w=("mph_w", "sum"),
            dur_w=("dur_w", "sum"),
        )

    if sel_weather == "Semua":
        share_base = daily_all[daily_all["period"] == sel_period] if sel_period else daily_all
        share_src = share_base.groupby(["period", "policy_phase", "region"], as_index=False).agg(
            trips=("trips", "sum"),
            revenue=("revenue", "sum"),
        )
    else:
        share_base = zh_all[zh_all["weather4"] == sel_weather]
        if sel_period is not None:
            share_base = share_base[share_base["period"] == sel_period]
        share_src = share_base.groupby(["period", "policy_phase", "region"], as_index=False).agg(
            trips=("n_trip", "sum"),
            revenue=("revenue", "sum"),
        )

    # --- KPI COMPUTATIONS ---
    total_trips = float(kpi_df["trips"].sum()) if len(kpi_df) else 0.0
    n_days = int(kpi_df["date"].nunique()) if len(kpi_df) else 0
    trips_per_day = total_trips / n_days if n_days > 0 else 0.0
    total_rev = float(kpi_df["revenue"].sum()) if len(kpi_df) else 0.0
    rev_per_trip = total_rev / total_trips if total_trips > 0 else 0.0
    cbd_fee_total = float(kpi_df["cbd_fee"].sum()) if len(kpi_df) else 0.0

    # Baseline comparison (2024Q1 vs 2025Q1 pasca) for dynamic P1a insight title
    p24q1_src = daily_all[daily_all["period"] == "2024Q1"]
    p25pas_src = daily_all[(daily_all["period"] == "2025Q1") & (daily_all["policy_phase"] == "Pasca kebijakan")]
    if sel_region != "Semua":
        p24q1_src = p24q1_src[p24q1_src["region"] == sel_region]
        p25pas_src = p25pas_src[p25pas_src["region"] == sel_region]
    td_24q1 = p24q1_src["trips"].sum() / max(p24q1_src["date"].nunique(), 1)
    td_25pas = p25pas_src["trips"].sum() / max(p25pas_src["date"].nunique(), 1)
    pct_crz_vs_24q1 = ((td_25pas / td_24q1) - 1.0) * 100.0 if td_24q1 > 0 else 0.0
    rev_24q1 = p24q1_src["revenue"].sum() / max(p24q1_src["trips"].sum(), 1)
    rev_25pas = p25pas_src["revenue"].sum() / max(p25pas_src["trips"].sum(), 1)
    p24q4_src = daily_all[daily_all["period"] == "2024Q4"]
    if sel_region != "Semua":
        p24q4_src = p24q4_src[p24q4_src["region"] == sel_region]
    rev_24q4 = p24q4_src["revenue"].sum() / max(p24q4_src["trips"].sum(), 1)

    # Region shares
    reg_tot = share_src.groupby("region")["trips"].sum()
    all_reg_trips = float(reg_tot.sum()) if len(reg_tot) else 0.0
    cbd_sh = float(reg_tot.get("CBD", 0.0) / all_reg_trips * 100.0) if all_reg_trips > 0 else 0.0

    # Model metrics (Mar 2025 benchmark)
    mc_mar = mc[mc["lipatan"] == "2025-03"].copy()
    xgb_mar = mc_mar[mc_mar["model"] == "XGBoost"].iloc[0]
    bias_mar = float(xgb_mar["%macet_prediksi"] - xgb_mar["%macet_aktual"])
    xgb_dem_mar = md[(md["lipatan"] == "2025-03") & (md["model"] == "XGBoost")].iloc[0]

    # --- ROW 1: SIMPLIFIED ROYAL-BLUE HERO KPI BANNER (label + number only) ---
    fee_num, fee_unit = fmt_fee_compact(cbd_fee_total)
    fee_unit_html = f'<span class="hero-kpi-unit">{html.escape(fee_unit)}</span>' if fee_unit else ""
    st.markdown(
        f"""
        <div class="hero-kpi-banner">
            <div class="hero-kpi-item">
                <div class="hero-kpi-label">Rata-Rata Perjalanan Harian</div>
                <div class="hero-kpi-val">{fmt_int(trips_per_day)}<span class="hero-kpi-unit">trip/hari</span></div>
            </div>
            <div class="hero-kpi-item">
                <div class="hero-kpi-label">Porsi Perjalanan Zona CBD</div>
                <div class="hero-kpi-val">{fmt_id(cbd_sh, 1)}%</div>
            </div>
            <div class="hero-kpi-item">
                <div class="hero-kpi-label">Total Pungutan CBD ($0,75)</div>
                <div class="hero-kpi-val">{html.escape(fee_num)}{fee_unit_html}</div>
            </div>
            <div class="hero-kpi-item">
                <div class="hero-kpi-label">Akurasi Prediksi Kemacetan (AUC)</div>
                <div class="hero-kpi-val">{fmt_id(xgb_mar["auc"], 3)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- ROW 2: P1a (Tren Kebijakan) | P1b (Porsi Wilayah & Tarif/Trip) ---
    r2_left, r2_right = st.columns(2)

    with r2_left:
        with st.container(border=True):
            th0, th1 = st.columns([3.10, 1.55], vertical_alignment="top")
            with th1:
                p1a_sel = st.segmented_control(
                    "Metrik P1a",
                    ["Volume/Hari", "Tarif/Trip ($)"],
                    default="Volume/Hari",
                    label_visibility="collapsed",
                    key="tog_p1a",
                )
                p1a_metric = p1a_sel or "Volume/Hari"
            with th0:
                if p1a_metric == "Volume/Hari":
                    if sel_weather == "Semua":
                        t_p1a = f"P1 · CRZ $0,75 Tak Turunkan Permintaan: Volume {pct_crz_vs_24q1:+.1f}% vs 2024Q1".replace(".", ",")
                        s_p1a = f"Korelasi kebijakan vs volume harian ({fmt_id(td_24q1 / 1000, 1)} → {fmt_id(td_25pas / 1000, 1)} rb/hari)"
                    else:
                        t_p1a = f"P1 · Tren Volume Harian ({sel_weather}): {fmt_int(trips_per_day)} Trip/Hari"
                        s_p1a = "Korelasi CRZ vs volume harian pada filter cuaca terpilih"
                else:
                    t_p1a = f"P1 · Tarif/Trip Stabil di ${fmt_id(rev_25pas if sel_weather == 'Semua' else rev_per_trip, 2)} Pasca-CRZ $0,75"
                    s_p1a = f"Korelasi kebijakan vs tarif (2024Q1 ${fmt_id(rev_24q1, 2)} · 2024Q4 ${fmt_id(rev_24q4, 2)})"
                st.markdown(f'<div class="card-title">{html.escape(t_p1a)}</div><p class="card-sub">{html.escape(s_p1a)}</p>', unsafe_allow_html=True)

            if len(kpi_df) == 0:
                st.info("Tidak ada data untuk kombinasi filter ini.")
            else:
                ts = kpi_df.groupby("date", as_index=False).agg(trips=("trips", "sum"), revenue=("revenue", "sum"))
                ts = ts.sort_values("date").reset_index(drop=True)
                ts["rev_trip"] = np.where(ts["trips"] > 0, ts["revenue"] / ts["trips"], 0.0)
                y_col = "trips" if p1a_metric == "Volume/Hari" else "rev_trip"

                segments = []
                cur_seg = []
                prev_dt = None
                for _, row in ts.iterrows():
                    dt = row["date"]
                    if prev_dt is not None and (dt - prev_dt).days > 7:
                        if cur_seg:
                            segments.append(cur_seg)
                        cur_seg = []
                    cur_seg.append((dt, float(row[y_col]) / 1000.0 if y_col == "trips" else float(row[y_col])))
                    prev_dt = dt
                if cur_seg:
                    segments.append(cur_seg)

                hover_tpl = (
                    "<b>%{x|%d %b %Y}</b><br>%{y:,.1f} rb trip<extra></extra>"
                    if y_col == "trips"
                    else "<b>%{x|%d %b %Y}</b><br>$%{y:.2f}/trip<extra></extra>"
                )
                fig1a = go.Figure()
                for seg in segments:
                    fig1a.add_trace(
                        go.Scatter(
                            x=[p[0] for p in seg],
                            y=[p[1] for p in seg],
                            mode="lines",
                            showlegend=False,
                            line=dict(color=ROYAL_BLUE, width=1.9),
                            fill="tozeroy",
                            fillcolor="rgba(59, 108, 245, 0.11)",
                            hovertemplate=hover_tpl,
                        )
                    )
                d_min, d_max = ts["date"].min(), ts["date"].max()
                crz_dt = pd.Timestamp("2025-01-05")
                if d_min <= crz_dt <= d_max:
                    fig1a.add_vline(x=crz_dt, line_dash="dash", line_color=ROSE_ALERT, line_width=1.4)
                    fig1a.add_annotation(
                        x=crz_dt,
                        y=1.02,
                        yref="paper",
                        text="<b>CRZ 5 Jan</b>",
                        showarrow=False,
                        font=dict(size=9.5, color=ROSE_ALERT, family="Segoe UI"),
                        xanchor="center",
                        yanchor="bottom",
                    )
                if d_min < pd.Timestamp("2024-04-01") and d_max > pd.Timestamp("2024-10-01"):
                    fig1a.add_annotation(
                        x=pd.Timestamp("2024-07-01"),
                        y=0.45,
                        yref="paper",
                        text="Jeda Q2–Q3 2024<br>(tidak dimodelkan)",
                        showarrow=False,
                        font=dict(size=9.5, color="#94a3b8", family="Segoe UI"),
                        align="center",
                    )
                y_axis_title = "Ribu Trip" if y_col == "trips" else "USD / Trip"
                fig1a.update_layout(**build_base_layout(height=242, margin=dict(l=46, r=12, t=22, b=26)))
                fig1a.update_yaxes(
                    title=dict(text=y_axis_title, font=dict(size=10, color="#64748b")),
                    rangemode="tozero" if y_col == "trips" else "normal",
                    gridcolor="#e6ebf5",
                    zerolinecolor="#cbd5e1",
                )
                fig1a.update_xaxes(showgrid=False, tickfont=dict(size=9.8))
                st.plotly_chart(fig1a, width="stretch", config={"displayModeBar": False})

    with r2_right:
        with st.container(border=True):
            s_df = share_src.copy()
            s_df["p_grp"] = np.select(
                [
                    s_df["period"] == "2024Q1",
                    s_df["period"] == "2024Q4",
                    (s_df["period"] == "2025Q1") & (s_df["policy_phase"] == "Pra kebijakan"),
                    (s_df["period"] == "2025Q1") & (s_df["policy_phase"] == "Pasca kebijakan"),
                ],
                ["2024Q1 (Pra)", "2024Q4 (Pra)", "2025Q1 (1–4 Jan)", "2025Q1 (Pasca CRZ)"],
                default=s_df["period"],
            )
            p_order = [p for p in ["2024Q1 (Pra)", "2024Q4 (Pra)", "2025Q1 (Pasca CRZ)"] if p in set(s_df["p_grp"])]
            if not p_order and "2025Q1 (1–4 Jan)" in set(s_df["p_grp"]):
                p_order = ["2025Q1 (1–4 Jan)"]

            sg = s_df[s_df["p_grp"].isin(p_order)].groupby(["p_grp", "region"], as_index=False).agg(
                trips=("trips", "sum"), revenue=("revenue", "sum")
            )
            p_tot = sg.groupby("p_grp", as_index=False)["trips"].sum().rename(columns={"trips": "tot"})
            sg = sg.merge(p_tot, on="p_grp", how="left")
            sg["share"] = np.where(sg["tot"] > 0, sg["trips"] / sg["tot"] * 100.0, 0.0)
            sg["rev_trip"] = np.where(sg["trips"] > 0, sg["revenue"] / sg["trips"], 0.0)

            cbd_pas = sg[(sg["p_grp"] == "2025Q1 (Pasca CRZ)") & (sg["region"] == "CBD")]
            cbd_24q1 = sg[(sg["p_grp"] == "2024Q1 (Pra)") & (sg["region"] == "CBD")]
            air_pas = sg[(sg["p_grp"] == "2025Q1 (Pasca CRZ)") & (sg["region"] == "Bandara")]
            if len(cbd_pas) and len(air_pas):
                vs_txt = f" (vs {fmt_id(cbd_24q1['share'].iloc[0], 1)}% di 2024Q1)" if len(cbd_24q1) else ""
                t_p1b = f"P1 · Porsi CBD Bertahan {fmt_id(cbd_pas['share'].iloc[0], 1)}% Pasca-CRZ; Bandara Tertinggi (${fmt_id(air_pas['rev_trip'].iloc[0], 1)}/Trip)"
                s_p1b = f"Korelasi kebijakan vs wilayah: tidak bergeser keluar CBD{vs_txt}"
            else:
                t_p1b = f"P1 · Porsi Trip CBD {fmt_id(cbd_sh, 1)}% dan Tarif/Trip antar Wilayah"
                s_p1b = f"Korelasi kebijakan vs wilayah ({sel_period_lbl} / {sel_weather})"
            st.markdown(f'<div class="card-title">{html.escape(t_p1b)}</div><p class="card-sub">{html.escape(s_p1b)}</p>', unsafe_allow_html=True)

            if len(sg) == 0:
                st.info("Tidak ada data wilayah untuk kombinasi filter ini.")
            else:
                fig1b = go.Figure()
                for reg in REGION_ORDER:
                    sub = sg[sg["region"] == reg].set_index("p_grp").reindex(p_order).reset_index()
                    sub["share"] = sub["share"].fillna(0.0)
                    sub["rev_trip"] = sub["rev_trip"].fillna(0.0)
                    opacity = 1.0 if sel_region in ("Semua", reg) else 0.28
                    labels = [
                        f"{s:.1f}%<br>${r:.1f}" if s > 0 else ""
                        for s, r in zip(sub["share"], sub["rev_trip"])
                    ]
                    fig1b.add_trace(
                        go.Bar(
                            name=reg,
                            x=sub["p_grp"],
                            y=sub["share"],
                            marker=dict(
                                color=REGION_FILL[reg],
                                opacity=opacity,
                                line=dict(color=REGION_BORDER[reg], width=1.1),
                            ),
                            text=labels,
                            textposition="outside",
                            textfont=dict(size=9.2, color="#1d3575"),
                            customdata=np.stack([sub["rev_trip"], sub["trips"]], axis=-1),
                            hovertemplate=(
                                f"<b>{reg}</b> · %{{x}}<br>Porsi: %{{y:.1f}}%<br>"
                                "Tarif/trip: $%{customdata[0]:.2f}<br>Trip: %{customdata[1]:,.0f}<extra></extra>"
                            ),
                        )
                    )
                y_max_1b = max(float(sg["share"].max()) * 1.34, 30.0)
                fig1b.update_layout(**build_base_layout(height=242, margin=dict(l=42, r=10, t=24, b=26)))
                fig1b.update_layout(
                    barmode="group",
                    bargap=0.22,
                    bargroupgap=0.08,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=9.5), title=""),
                )
                fig1b.update_yaxes(
                    title=dict(text="Porsi Trip (%)", font=dict(size=10, color="#64748b")),
                    range=[0, y_max_1b],
                    gridcolor="#e6ebf5",
                    zerolinecolor="#cbd5e1",
                )
                fig1b.update_xaxes(showgrid=False, tickfont=dict(size=9.8))
                st.plotly_chart(fig1b, width="stretch", config={"displayModeBar": False})

    # --- ROW 3: P2 (Cuaca & Suhu <0°C) | P3 (Evaluasi Model & Audit Bias) ---
    r3_left, r3_right = st.columns(2)

    with r3_left:
        with st.container(border=True):
            wh0, wh1 = st.columns([2.90, 1.75], vertical_alignment="top")
            with wh1:
                p2_sel = st.segmented_control(
                    "Metrik P2",
                    ["Kecepatan (mph)", "Durasi (menit)"],
                    default="Kecepatan (mph)",
                    label_visibility="collapsed",
                    key="tog_p2",
                )
                p2_metric = p2_sel or "Kecepatan (mph)"

            zh_p2 = zh_all.copy()
            if sel_period is not None:
                zh_p2 = zh_p2[zh_p2["period"] == sel_period]
            if sel_region != "Semua":
                zh_p2 = zh_p2[zh_p2["region"] == sel_region]

            wg = zh_p2.groupby(["region", "weather4"], as_index=False).agg(
                trips=("n_trip", "sum"), mph_w=("mph_w", "sum"), dur_w=("dur_w", "sum")
            )
            wg["val"] = (
                np.where(wg["trips"] > 0, wg["mph_w"] / wg["trips"], 0.0)
                if p2_metric == "Kecepatan (mph)"
                else np.where(wg["trips"] > 0, wg["dur_w"] / wg["trips"], 0.0)
            )

            def wg_val(reg: str, wc: str) -> float | None:
                sub = wg[(wg["region"] == reg) & (wg["weather4"] == wc)]
                return float(sub["val"].iloc[0]) if len(sub) else None

            with wh0:
                if p2_metric == "Kecepatan (mph)":
                    cbd_rain = wg_val("CBD", "Hujan")
                    cbd_txt = f" (CBD {fmt_id(cbd_rain, 1)} mph)" if cbd_rain is not None else ""
                    t_p2 = f"P2 · Hujan Perlambat Semua Wilayah{cbd_txt}, Suhu <0°C Lebih Lancar"
                    s_p2 = "Korelasi cuaca vs laju median (dingin/salju lebih sepi)"
                else:
                    air_dry, air_rain = wg_val("Bandara", "Kering (≥0°C)"), wg_val("Bandara", "Hujan")
                    cbd_dry, cbd_rain_d = wg_val("CBD", "Kering (≥0°C)"), wg_val("CBD", "Hujan")
                    if air_dry is not None and air_rain is not None and cbd_dry is not None and cbd_rain_d is not None:
                        t_p2 = f"P2 · Hujan Tambah Durasi Bandara (+{fmt_id(air_rain - air_dry, 1)} mnt), CBD (+{fmt_id(cbd_rain_d - cbd_dry, 1)} mnt)"
                        s_p2 = f"Korelasi cuaca vs durasi (Bandara {fmt_id(air_dry, 1)}→{fmt_id(air_rain, 1)} mnt saat hujan)"
                    else:
                        t_p2 = "P2 · Hujan Memperpanjang Durasi Tempuh dibanding Kondisi Kering"
                        s_p2 = "Korelasi cuaca NOAA vs durasi median tertimbang volume (menit)"
                st.markdown(f'<div class="card-title">{html.escape(t_p2)}</div><p class="card-sub">{html.escape(s_p2)}</p>', unsafe_allow_html=True)

            if len(wg) == 0:
                st.info("Tidak ada data cuaca untuk kombinasi filter ini.")
            else:
                regs_show = [sel_region] if sel_region != "Semua" else REGION_ORDER
                fig2 = go.Figure()
                for reg in regs_show:
                    sub = wg[wg["region"] == reg].set_index("weather4").reindex(WEATHER_ORDER).reset_index()
                    sub["val"] = sub["val"].fillna(0.0)
                    sub["trips"] = sub["trips"].fillna(0.0)
                    opacities = [
                        1.0 if (sel_weather == "Semua" or w == sel_weather) else 0.26
                        for w in WEATHER_ORDER
                    ]
                    fig2.add_trace(
                        go.Bar(
                            name=reg,
                            x=WEATHER_ORDER,
                            y=sub["val"],
                            marker=dict(
                                color=REGION_FILL[reg],
                                opacity=opacities,
                                line=dict(color=REGION_BORDER[reg], width=1.1),
                            ),
                            text=[f"{v:.1f}" if v > 0 else "" for v in sub["val"]],
                            textposition="outside",
                            textfont=dict(size=9.2, color="#1d3575"),
                            customdata=sub["trips"],
                            hovertemplate=(
                                f"<b>{reg}</b> · %{{x}}<br>"
                                + ("Kecepatan: %{y:.2f} mph" if p2_metric == "Kecepatan (mph)" else "Durasi: %{y:.2f} mnt")
                                + "<br>Trip: %{customdata:,.0f}<extra></extra>"
                            ),
                        )
                    )
                y_max_2 = max(float(wg["val"].max()) * 1.26, 10.0)
                y_lbl_2 = "Median mph" if p2_metric == "Kecepatan (mph)" else "Median menit"
                fig2.update_layout(**build_base_layout(height=242, margin=dict(l=44, r=10, t=24, b=26)))
                fig2.update_layout(
                    barmode="group",
                    bargap=0.22,
                    bargroupgap=0.08,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=9.5), title=""),
                )
                fig2.update_yaxes(
                    title=dict(text=y_lbl_2, font=dict(size=10, color="#64748b")),
                    range=[0, y_max_2],
                    gridcolor="#e6ebf5",
                    zerolinecolor="#cbd5e1",
                )
                fig2.update_xaxes(showgrid=False, tickfont=dict(size=9.8))
                st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})

    with r3_right:
        with st.container(border=True):
            mh0, mh1 = st.columns([3.15, 1.50], vertical_alignment="top")
            with mh1:
                p3_sel = st.segmented_control(
                    "Mode P3",
                    ["Skor Model", "Audit Zona"],
                    default="Skor Model",
                    label_visibility="collapsed",
                    key="tog_p3",
                )
                p3_mode = p3_sel or "Skor Model"
            with mh0:
                if p3_mode == "Skor Model":
                    t_p3 = f"P3 · XGBoost Unggul (AUC {fmt_id(xgb_mar['auc'], 3)}; F1 {fmt_id(xgb_mar['f1'], 3)}), Bias +{fmt_id(bias_mar, 2)} pp"
                    s_p3 = f"Korelasi waktu/lokasi/cuaca vs macet < p25 · Recall {fmt_id(xgb_mar['recall'] * 100, 1)}% · WAPE {fmt_id(xgb_dem_mar['WAPE_%'], 2)}%"
                else:
                    t_p3 = "P3 · Paling Rapat Times Sq (+3,3 pp), Terbesar East Village (+9,7 pp)"
                    s_p3 = f"Audit error XGBoost Q1 2025 ({sel_region} / {sel_weather}); perlu kalibrasi ambang"
                st.markdown(f'<div class="card-title">{html.escape(t_p3)}</div><p class="card-sub">{html.escape(s_p3)}</p>', unsafe_allow_html=True)

            if p3_mode == "Skor Model":
                short_map = {
                    "XGBoost": "XGBoost",
                    "MLP PyTorch (DDP)": "MLP PyTorch DDP",
                    "Baseline: sama dengan pekan lalu": "Base: Pekan Lalu",
                    "Baseline: sama dengan 1 jam lalu": "Base: 1 Jam Lalu",
                    "Baseline: slot historis (zona × jam × tipe hari)": "Base: Slot Historis",
                    "Baseline: kelas mayoritas": "Base: Mayoritas",
                }
                mdf = mc_mar.copy()
                mdf["label"] = mdf["model"].map(lambda m: short_map.get(m, m))
                mdf["auc_plot"] = mdf["auc"].fillna(0.0)
                mdf = mdf.sort_values("f1", ascending=True)

                fig3 = go.Figure()
                fig3.add_trace(
                    go.Bar(
                        name="F1 Score",
                        y=mdf["label"],
                        x=mdf["f1"],
                        orientation="h",
                        marker=dict(color="#d5c8fa", line=dict(color="#7c6ae6", width=1.0)),
                        text=[f"{v:.3f}" for v in mdf["f1"]],
                        textposition="outside",
                        textfont=dict(size=9.2, color="#1d3575"),
                        hovertemplate="<b>%{y}</b><br>F1: %{x:.4f}<extra></extra>",
                    )
                )
                fig3.add_trace(
                    go.Bar(
                        name="ROC AUC",
                        y=mdf["label"],
                        x=mdf["auc_plot"],
                        orientation="h",
                        marker=dict(color="#3b6cf5", line=dict(color="#2450d3", width=1.0)),
                        text=[f"{v:.3f}" if v > 0 else "—" for v in mdf["auc_plot"]],
                        textposition="outside",
                        textfont=dict(size=9.2, color="#1d3575"),
                        hovertemplate="<b>%{y}</b><br>AUC: %{x:.4f}<extra></extra>",
                    )
                )
                fig3.update_layout(**build_base_layout(height=242, margin=dict(l=102, r=32, t=24, b=26)))
                fig3.update_layout(
                    barmode="group",
                    bargap=0.22,
                    bargroupgap=0.06,
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=9.5), title=""),
                )
                fig3.update_xaxes(range=[0, 1.12], gridcolor="#e6ebf5", tickfont=dict(size=9.5), zerolinecolor="#cbd5e1")
                fig3.update_yaxes(showgrid=False, tickfont=dict(size=9.5))
                st.plotly_chart(fig3, width="stretch", config={"displayModeBar": False})
            else:
                cp_f = c_pred_all.copy()
                if sel_region != "Semua":
                    cp_f = cp_f[cp_f["region"] == sel_region]
                if sel_weather != "Semua":
                    cp_f = cp_f[cp_f["weather4"] == sel_weather]
                if len(cp_f) == 0:
                    st.info("Tidak ada baris evaluasi model untuk filter ini.")
                else:
                    zt = cp_f.groupby(["Zone", "region"], as_index=False).agg(
                        n_jam=("macet_aktual", "count"),
                        akt=("macet_aktual", lambda s: 100.0 * s.mean()),
                        pred=("macet_prediksi", lambda s: 100.0 * s.mean()),
                    )
                    zt["diff_pp"] = zt["pred"] - zt["akt"]
                    zt = zt.sort_values("n_jam", ascending=False).head(6)
                    rows_html = []
                    for _, r in zt.iterrows():
                        d = float(r["diff_pp"])
                        pill_cls = "pill-ok" if abs(d) <= 4.0 else ("pill-warn" if abs(d) <= 8.0 else "pill-bad")
                        diff_txt = f"{d:+.2f} pp".replace(".", ",")
                        rows_html.append(
                            f"<tr>"
                            f"<td><b>{html.escape(str(r['Zone']))}</b></td>"
                            f"<td><span class='pill pill-reg'>{html.escape(str(r['region']))}</span></td>"
                            f"<td class='num'>{fmt_int(r['n_jam'])}</td>"
                            f"<td class='num'>{fmt_id(r['akt'], 1)}%</td>"
                            f"<td class='num'>{fmt_id(r['pred'], 1)}%</td>"
                            f"<td class='num'><span class='pill {pill_cls}'>{diff_txt}</span></td>"
                            f"</tr>"
                        )
                    st.markdown(
                        f"""
                        <div style="height:242px; overflow:hidden;">
                            <table class="op-table">
                                <thead>
                                    <tr>
                                        <th>Zona Pickup</th>
                                        <th>Wilayah</th>
                                        <th class="num">Jam Uji</th>
                                        <th class="num">Aktual</th>
                                        <th class="num">Prediksi</th>
                                        <th class="num">Selisih</th>
                                    </tr>
                                </thead>
                                <tbody>{''.join(rows_html)}</tbody>
                            </table>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown(
        """
        <div class="foot-note">
            <span>Sumber: NYC TLC Yellow Taxi (29.634.111 trip bersih) · NOAA LCD (Central Park, LGA, JFK) · 38 zona resmi MTA CRZ.</span>
            <span>Skor P3 berasal dari fold tetap Mar 2025 (Q1 2025); filter Periode, Wilayah, dan Cuaca berlaku global untuk KPI &amp; visual terkait.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
