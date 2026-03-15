"""
Power to Prefill Dashboard

Energy-aware AI training scheduler — sequential pipeline UI.
Each step completes before the next one unlocks.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.electricity import (
    generate_realistic_electricity_prices,
    forecast_prices,
    get_electricity_data,
    HAS_GRIDSTATUS,
)
from scheduler.optimizer import TrainingJob, optimize_schedule, multi_region_optimize
from scheduler.fluidstack import FluidStackController

# ============================================================
# Page Config
# ============================================================

st.set_page_config(
    page_title="Power to Prefill",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

STEP_LABELS = [
    "Fetch Market Data",
    "Price Forecast",
    "Optimize Schedule",
    "Cluster Control",
    "Launch Training",
]

st.markdown("""
<style>
    .main-title { font-size: 2.4rem; font-weight: 700; margin-bottom: 0; }
    .sub-title { font-size: 1.05rem; color: #666; margin-top: -8px; margin-bottom: 24px; }
    .savings-big { font-size: 3rem; font-weight: 700; color: #10b981; text-align: center; }
    .savings-label { font-size: 1rem; color: #666; text-align: center; }
    .live-badge { background: #10b981; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; }
    .sim-badge { background: #f59e0b; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; }

    /* Pipeline stepper */
    .step-bar { display: flex; gap: 4px; margin-bottom: 28px; }
    .step-item {
        flex: 1; text-align: center; padding: 10px 6px; border-radius: 8px;
        font-size: 0.82rem; font-weight: 600; line-height: 1.3;
    }
    .step-done { background: #d1fae5; color: #065f46; border: 2px solid #10b981; }
    .step-active { background: #dbeafe; color: #1e40af; border: 2px solid #3b82f6;
                   box-shadow: 0 0 0 3px rgba(59,130,246,0.25); }
    .step-locked { background: #f1f5f9; color: #94a3b8; border: 2px solid #e2e8f0; }
    .step-num { font-size: 1.1rem; }

    /* Section headers */
    .section-hdr {
        font-size: 1.35rem; font-weight: 700; margin: 0 0 4px 0;
        display: flex; align-items: center; gap: 8px;
    }
    .section-sub { color: #64748b; font-size: 0.9rem; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Session State
# ============================================================

if "current_step" not in st.session_state:
    st.session_state.current_step = 0  # 0-indexed, starts at step 1

def advance_step():
    if st.session_state.current_step < len(STEP_LABELS) - 1:
        st.session_state.current_step += 1

def go_to_step(idx: int):
    """Allow jumping back to a completed step."""
    st.session_state.current_step = idx

# ============================================================
# Sidebar
# ============================================================

# Task-type presets: (gpu_count, gpu_type, required_hours, deadline_hours, preemptible)
TASK_PRESETS = {
    "Custom": None,
    "LLM Pre-training (70B)": (2048, "H100_SXM5_80GB", 336, 504, True),
    "LLM Pre-training (7B)": (256, "H100_SXM5_80GB", 72, 120, True),
    "LoRA Fine-tuning (7B)": (8, "H100_SXM5_80GB", 8, 24, True),
    "LoRA Fine-tuning (70B)": (64, "H100_SXM5_80GB", 24, 72, True),
    "Full Fine-tuning (7B)": (32, "H100_SXM5_80GB", 24, 48, True),
    "Inference Batch Job": (8, "H100_SXM5_80GB", 4, 12, False),
    "Diffusion Training": (16, "A100_SXM4_80GB", 48, 96, True),
    "Reinforcement Learning": (128, "H100_SXM5_80GB", 72, 168, True),
}

ALL_REGIONS = [
    "caiso_np15", "caiso_sp15",
    "ercot_west", "ercot_houston", "ercot_north",
    "pjm_dom", "pjm_pepco", "pjm_aep",
]

with st.sidebar:
    st.markdown("## ⚡ Power to Prefill")
    st.markdown("*Energy-Aware AI Training Scheduler*")
    st.divider()

    # --- Task type selector ---
    st.markdown("### Task Type")
    task_type = st.selectbox("Workload Preset", list(TASK_PRESETS.keys()), index=0,
                             help="Select a task type to auto-fill GPU requirements")

    preset = TASK_PRESETS[task_type]
    if preset:
        p_gpu_count, p_gpu_type, p_req_hours, p_deadline, p_preempt = preset

    st.divider()
    st.markdown("### Training Job")
    gpu_types_list = ["H100_SXM5_80GB", "H200", "A100_SXM4_80GB"]
    gpu_type = st.selectbox("GPU Type", gpu_types_list,
                            index=gpu_types_list.index(preset[1]) if preset else 0)
    gpu_count = st.number_input("GPU Count", 8, 20000,
                                preset[0] if preset else 2048, step=8)
    required_hours = st.number_input("Required Hours", 4, 720,
                                     preset[2] if preset else 48, step=4)
    deadline_hours = st.number_input("Deadline Hours", required_hours, 720,
                                      preset[3] if preset and preset[3] >= required_hours else min(required_hours * 2, 720),
                                      step=4)
    preemptible = st.checkbox("Preemptible (can pause/resume)",
                              value=preset[4] if preset else True)

    st.divider()
    st.markdown("### Electricity Market")
    auto_region = st.checkbox("Auto-select cheapest region", value=True,
                              help="Scan all regions and recommend the cheapest one")
    if not auto_region:
        region = st.selectbox("Region", ALL_REGIONS, index=0)
    else:
        region = None  # will be set during Step 1

    hist_days = st.slider("Historical Data (days)", 1, 14, 3)
    try_live = st.checkbox("Fetch live market data", value=True,
                           help="Try live API first, fall back to synthetic")

    st.divider()
    st.markdown("### Perspective")
    perspective = st.radio("Cost Model", [
        "DC Operator (owns hardware)",
        "GPU Renter (pays $/GPU-hr)"
    ], index=0)

    gpu_hourly_cost = 0.0
    if "Renter" in perspective:
        gpu_hourly_cost = st.number_input("GPU $/hr", 0.5, 10.0, 2.45, step=0.05)

    st.divider()

    # API status
    st.markdown("### API Status")
    fs_host = os.environ.get("FLUIDSTACK_SSH_HOST")

    if fs_host:
        st.markdown('<span class="live-badge">FluidStack SLURM: LIVE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="sim-badge">FluidStack SLURM: SIMULATION</span>', unsafe_allow_html=True)

    if HAS_GRIDSTATUS:
        st.markdown('<span class="live-badge">gridstatus: INSTALLED</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="sim-badge">gridstatus: NOT INSTALLED</span>', unsafe_allow_html=True)
    st.caption("CAISO / ERCOT / PJM — no API keys needed")

    st.divider()
    st.markdown("*Built for SemiAnalysis x FluidStack*")
    st.markdown("*GTC 2026 Hackathon*")

# ============================================================
# Header
# ============================================================

st.markdown('<p class="main-title">⚡ Power to Prefill</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Energy-aware AI training scheduler — from megawatts to prefill, from electrical transformers to transformer models</p>', unsafe_allow_html=True)

# ============================================================
# Step Progress Bar
# ============================================================

cur = st.session_state.current_step
step_html_parts = []
for i, label in enumerate(STEP_LABELS):
    if i < cur:
        cls = "step-done"
        icon = "✅"
    elif i == cur:
        cls = "step-active"
        icon = "▶️"
    else:
        cls = "step-locked"
        icon = "🔒"
    step_html_parts.append(
        f'<div class="step-item {cls}"><span class="step-num">{icon}</span><br>{i+1}. {label}</div>'
    )

st.markdown(f'<div class="step-bar">{"".join(step_html_parts)}</div>', unsafe_allow_html=True)


# ============================================================
# Helper: section container with header
# ============================================================

def section_header(step_idx: int, title: str, subtitle: str):
    """Render a section header with status icon."""
    if step_idx < cur:
        icon = "✅"
    elif step_idx == cur:
        icon = "▶️"
    else:
        icon = "🔒"
    st.markdown(f'<p class="section-hdr">{icon} Step {step_idx + 1}: {title}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="section-sub">{subtitle}</p>', unsafe_allow_html=True)


# ============================================================
# STEP 1: Fetch Market Data
# ============================================================

section_header(0, "Fetch Market Data", "Pull real-time electricity prices and auto-match the cheapest region for your workload")

if cur >= 0:
    # --- Auto-region matching ---
    if auto_region:
        st.markdown("#### Scanning all regions for cheapest electricity...")

        # Quick scan: fetch avg price from each region
        region_scores = {}
        scan_bar = st.progress(0, text="Scanning regions...")
        for idx, r in enumerate(ALL_REGIONS):
            try:
                rdata, rsrc = get_electricity_data(region=r, days=hist_days, try_live=try_live)
                avg_price = rdata["lmp_mwh"].mean()
                valley_avg = rdata[rdata["is_valley"]]["lmp_mwh"].mean() if len(rdata[rdata["is_valley"]]) > 0 else avg_price
                region_scores[r] = {
                    "avg_price": round(avg_price, 2),
                    "valley_avg": round(valley_avg, 2),
                    "records": len(rdata),
                    "source": rsrc,
                    "data": rdata,
                }
            except Exception:
                pass
            scan_bar.progress((idx + 1) / len(ALL_REGIONS), text=f"Scanned {r}...")

        scan_bar.empty()

        if region_scores:
            # Rank by valley price (training runs during cheapest hours)
            ranked = sorted(region_scores.items(), key=lambda x: x[1]["valley_avg"])
            best_region_key = ranked[0][0]
            region = best_region_key

            # Show comparison table
            score_df = pd.DataFrame([
                {"Region": r, "Avg $/MWh": s["avg_price"], "Valley Avg $/MWh": s["valley_avg"],
                 "Source": "Live" if "Live" in s["source"] else "Synthetic"}
                for r, s in ranked
            ])
            score_df["Rank"] = range(1, len(score_df) + 1)
            score_df[""] = ["⭐ Best" if i == 0 else "" for i in range(len(score_df))]
            score_df = score_df[["Rank", "", "Region", "Avg $/MWh", "Valley Avg $/MWh", "Source"]]

            st.success(f"**Recommended region: {best_region_key.upper()}** — "
                       f"lowest valley price at ${ranked[0][1]['valley_avg']:.1f}/MWh "
                       f"(saves ${ranked[-1][1]['valley_avg'] - ranked[0][1]['valley_avg']:.1f}/MWh vs worst)")

            with st.expander("All region comparison", expanded=True):
                st.dataframe(score_df, hide_index=True, width='stretch')

            hist_data = region_scores[region]["data"]
            data_source = region_scores[region]["source"]
        else:
            region = "caiso_np15"
            hist_data, data_source = get_electricity_data(region=region, days=hist_days, try_live=try_live)
    else:
        hist_data, data_source = get_electricity_data(region=region, days=hist_days, try_live=try_live)

    is_live_data = "Live" in data_source or "live" in data_source

    if is_live_data:
        st.success(f"**LIVE DATA** — {data_source}")
    else:
        st.warning(f"**Synthetic data** — {data_source} (install gridstatus for live data)")

    # Task type summary
    if task_type != "Custom":
        st.info(f"**Workload:** {task_type} | **GPUs:** {gpu_count}x {gpu_type} | "
                f"**Duration:** {required_hours}h | **Deadline:** {deadline_hours}h | "
                f"**Region:** {region.upper()}")

    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("Current Price", f"${hist_data['lmp_mwh'].iloc[-1]:.1f}/MWh")
    with mc2:
        recent_count = min(96, len(hist_data))
        st.metric("Recent Average", f"${hist_data['lmp_mwh'].tail(recent_count).mean():.1f}/MWh")
    with mc3:
        valley_data = hist_data[hist_data['is_valley']]
        if len(valley_data) > 0:
            st.metric("Valley (1-5am)", f"${valley_data['lmp_mwh'].mean():.1f}/MWh")
        else:
            st.metric("Valley", "N/A")
    with mc4:
        peak_data = hist_data[hist_data['is_peak']]
        if len(peak_data) > 0:
            st.metric("Peak (4-7pm)", f"${peak_data['lmp_mwh'].mean():.1f}/MWh")
        else:
            st.metric("Peak", "N/A")

    # Hourly profile
    hourly = hist_data.groupby("hour")["lmp_mwh"].agg(["mean", "std"]).reset_index()
    fig_hourly = go.Figure()
    colors = ["#10b981" if h["mean"] < hourly["mean"].median() else "#ef4444"
              for _, h in hourly.iterrows()]
    fig_hourly.add_trace(go.Bar(
        x=hourly["hour"], y=hourly["mean"], marker_color=colors,
        error_y=dict(type="data", array=hourly["std"].values, visible=True, color="#94a3b8"),
        text=[f"${m:.0f}" for m in hourly["mean"]], textposition="outside",
    ))
    fig_hourly.update_layout(
        height=300, template="plotly_white",
        xaxis_title="Hour of Day", yaxis_title="Avg $/MWh", xaxis=dict(dtick=1),
        margin=dict(t=20, b=40),
    )
    st.plotly_chart(fig_hourly, width='stretch')

    st.caption(f"{len(hist_data)} records loaded | Region: {region.upper()} | Window: {hist_days} days")

    # Auto-advance: data is loaded
    if cur == 0:
        st.button("Continue to Price Forecast →", on_click=advance_step,
                  type="primary", width='stretch')

    st.divider()

# ============================================================
# STEP 2: Price Forecast
# ============================================================

section_header(1, "Price Forecast", "Project electricity prices forward to cover the training deadline window")

if cur >= 1:
    forecast_data = forecast_prices(hist_data, horizon_hours=deadline_hours)

    from data.electricity import HAS_STATSFORECAST
    if HAS_STATSFORECAST:
        st.success("Forecast method: **AutoARIMA** (statsforecast)")
    else:
        st.info("Forecast method: **Hourly average heuristic** (install `statsforecast` for ARIMA)")

    # Historical + forecast chart
    fig_fc = make_subplots(rows=1, cols=1)
    fig_fc.add_trace(go.Scatter(
        x=hist_data["timestamp"], y=hist_data["lmp_mwh"],
        mode="lines", name="Historical LMP",
        line=dict(color="#3b82f6", width=1.5),
        fill="tozeroy", fillcolor="rgba(59,130,246,0.1)",
    ))
    fig_fc.add_trace(go.Scatter(
        x=forecast_data["timestamp"], y=forecast_data["forecast_lmp"],
        mode="lines", name="Forecast",
        line=dict(color="#f59e0b", width=2, dash="dash"),
    ))
    fig_fc.add_trace(go.Scatter(
        x=forecast_data["timestamp"].tolist() + forecast_data["timestamp"].tolist()[::-1],
        y=forecast_data["ci_upper_95"].tolist() + forecast_data["ci_lower_95"].tolist()[::-1],
        fill="toself", fillcolor="rgba(245,158,11,0.1)",
        line=dict(color="rgba(255,255,255,0)"), name="95% CI",
    ))
    fig_fc.update_layout(
        height=380, template="plotly_white", yaxis_title="$/MWh",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=30, b=30),
    )
    st.plotly_chart(fig_fc, width='stretch')

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        st.metric("Forecast Horizon", f"{deadline_hours}h ({deadline_hours/24:.1f} days)")
    with fc2:
        valley_fc = forecast_data[forecast_data["is_valley"]]
        if len(valley_fc) > 0:
            st.metric("Forecast Valley Avg", f"${valley_fc['forecast_lmp'].mean():.1f}/MWh")
        else:
            st.metric("Forecast Valley Avg", "N/A")
    with fc3:
        peak_fc = forecast_data[forecast_data["is_peak"]]
        if len(peak_fc) > 0:
            st.metric("Forecast Peak Avg", f"${peak_fc['forecast_lmp'].mean():.1f}/MWh")
        else:
            st.metric("Forecast Peak Avg", "N/A")

    if cur == 1:
        st.button("Continue to Schedule Optimization →", on_click=advance_step,
                  type="primary", width='stretch')

    st.divider()

# ============================================================
# STEP 3: Optimize Schedule
# ============================================================

section_header(2, "Optimize Schedule", "Find the cheapest time slots to run GPU training within the deadline")

if cur >= 2:
    gpu_power_map = {"H100_SXM5_80GB": 0.7, "H200": 1.0, "A100_SXM4_80GB": 0.4}
    job = TrainingJob(
        name="user-training-job",
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        required_hours=required_hours,
        deadline_hours=deadline_hours,
        preemptible=preemptible,
        gpu_power_kw=gpu_power_map.get(gpu_type, 0.7),
        gpu_cost_per_hour=gpu_hourly_cost,
    )
    result = optimize_schedule(job, forecast_data)

    if not result["feasible"]:
        st.error(f"Infeasible: {result.get('error', 'Unknown error')}")
    else:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Electricity Cost",
                      f"${result['optimized_electricity_cost']:,.0f}",
                      delta=f"-${result['electricity_savings_vs_baseline']:,.0f} saved",
                      delta_color="inverse")
        with col2:
            st.metric("Savings vs Baseline",
                      f"{result['electricity_savings_pct']:.1f}%",
                      help="vs running immediately without optimization")
        with col3:
            st.metric("Avg Price During Run",
                      f"${result['avg_price_during_run']:.1f}/MWh",
                      delta=f"${result['price_advantage']:.1f} below avg",
                      delta_color="inverse")
        with col4:
            st.metric("Interruptions",
                      result['n_interruptions'],
                      help="Number of pause/resume cycles")

        st.info(f"**Cluster:** {job.cluster_description} | "
                f"**Strategy:** {result['strategy']} | "
                f"**Data:** {data_source}")

        # Schedule timeline chart
        timeline = result["timeline"]
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.7, 0.3],
            vertical_spacing=0.05,
            subplot_titles=("Electricity Price & Schedule", "GPU Cluster Status")
        )
        fig.add_trace(go.Scatter(
            x=timeline["timestamp"], y=timeline["forecast_lmp"],
            mode="lines", name="Price ($/MWh)",
            line=dict(color="#94a3b8", width=1.5),
        ), row=1, col=1)

        running = timeline[timeline["running"]]
        idle = timeline[~timeline["running"]]
        fig.add_trace(go.Scatter(
            x=running["timestamp"], y=running["forecast_lmp"],
            mode="markers", name="Running (cheap)",
            marker=dict(color="#10b981", size=6, opacity=0.8),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=idle["timestamp"], y=idle["forecast_lmp"],
            mode="markers", name="Idle (expensive)",
            marker=dict(color="#ef4444", size=4, opacity=0.3),
        ), row=1, col=1)

        fig.add_hline(y=result["avg_price_during_run"], line_dash="dash",
                      line_color="#10b981", row=1, col=1,
                      annotation_text=f"Avg during run: ${result['avg_price_during_run']:.0f}")
        fig.add_hline(y=result["avg_price_overall"], line_dash="dot",
                      line_color="#ef4444", row=1, col=1,
                      annotation_text=f"Overall avg: ${result['avg_price_overall']:.0f}")

        fig.add_trace(go.Scatter(
            x=timeline["timestamp"], y=timeline["running"].astype(int),
            fill="tozeroy", fillcolor="rgba(16,185,129,0.3)",
            line=dict(color="#10b981", width=2), name="GPU Active",
        ), row=2, col=1)

        fig.update_layout(
            height=500, template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40, b=20),
        )
        fig.update_yaxes(title_text="$/MWh", row=1, col=1)
        fig.update_yaxes(title_text="Status", tickvals=[0, 1],
                         ticktext=["Idle", "Running"], row=2, col=1)
        st.plotly_chart(fig, width='stretch')

        # Cost comparison + annualized
        col_l, col_r = st.columns([2, 1])

        with col_l:
            st.markdown("#### Cost Comparison")
            comparison = pd.DataFrame([
                {"Strategy": "⚡ Optimized", "Electricity ($)": result["optimized_electricity_cost"],
                 "GPU Rental ($)": result["optimized_gpu_cost"],
                 "Total ($)": result["optimized_total_cost"]},
                {"Strategy": "▶️ Run Immediately", "Electricity ($)": result["baseline_electricity_cost"],
                 "GPU Rental ($)": result["optimized_gpu_cost"],
                 "Total ($)": result["baseline_total_cost"]},
                {"Strategy": "❌ Worst Timing", "Electricity ($)": result["worst_case_total_cost"] - result["optimized_gpu_cost"],
                 "GPU Rental ($)": result["optimized_gpu_cost"],
                 "Total ($)": result["worst_case_total_cost"]},
            ])
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                x=comparison["Strategy"], y=comparison["Electricity ($)"],
                name="Electricity",
                marker_color=["#10b981", "#f59e0b", "#ef4444"],
                text=[f"${v:,.0f}" for v in comparison["Electricity ($)"]],
                textposition="outside",
            ))
            if result["optimized_gpu_cost"] > 0:
                fig_comp.add_trace(go.Bar(
                    x=comparison["Strategy"], y=comparison["GPU Rental ($)"],
                    name="GPU Rental",
                    marker_color=["#6366f1", "#6366f1", "#6366f1"],
                    text=[f"${v:,.0f}" for v in comparison["GPU Rental ($)"]],
                    textposition="inside",
                ))
            fig_comp.update_layout(
                barmode="stack", height=320, template="plotly_white",
                yaxis_title="Cost ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_comp, width='stretch')

        with col_r:
            st.markdown("#### Annualized Impact")
            annual_runs = 365 * 24 / deadline_hours
            annual_savings = result["electricity_savings_vs_baseline"] * annual_runs
            st.markdown(f'<p class="savings-big">${annual_savings:,.0f}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="savings-label">Estimated annual electricity savings</p>', unsafe_allow_html=True)
            st.divider()
            st.markdown(f"""
            **Assumptions:**
            - {annual_runs:.0f} training runs/year
            - {job.total_power_mw:.1f} MW cluster
            - {region.upper()} electricity market
            - {result['electricity_savings_pct']:.1f}% savings per run
            """)

        # Multi-region arbitrage (inline)
        with st.expander("Multi-Region Arbitrage — compare costs across all regions"):
            if st.button("Run Cross-Region Optimization", type="primary"):
                with st.spinner("Optimizing across regions..."):
                    multi = multi_region_optimize(job)

                st.success(f"Best region: **{multi['best_region'].upper()}** — "
                           f"saves ${multi['savings_vs_worst_region']:,.0f} vs worst region")

                region_data = []
                for r, res in multi["region_results"].items():
                    if res["feasible"]:
                        region_data.append({
                            "Region": r,
                            "Electricity Cost": res["optimized_electricity_cost"],
                            "Avg Price ($/MWh)": res["avg_price_during_run"],
                            "Savings %": res["electricity_savings_pct"],
                        })

                region_df = pd.DataFrame(region_data)
                fig_region = px.bar(
                    region_df, x="Region", y="Electricity Cost", color="Region",
                    text=[f"${c:,.0f}" for c in region_df["Electricity Cost"]],
                )
                fig_region.update_layout(
                    height=350, template="plotly_white",
                    yaxis_title="Electricity Cost ($)", showlegend=False,
                )
                st.plotly_chart(fig_region, width='stretch')
                st.dataframe(region_df, hide_index=True, width='stretch')

    if cur == 2:
        st.button("Continue to Cluster Control →", on_click=advance_step,
                  type="primary", width='stretch')

    st.divider()


# ============================================================
# STEP 4: Cluster Control
# ============================================================

section_header(3, "Cluster Control", "Connect to GPU cluster and set electricity price threshold for auto-scheduling")

if cur >= 3:
    ctrl = FluidStackController()

    if ctrl.simulate:
        st.warning("**Mode: SIMULATION** — Set `FLUIDSTACK_SSH_HOST` and `FLUIDSTACK_SSH_USER` for real SLURM cluster")
    else:
        st.success("**Mode: SLURM LIVE** — Connected to FluidStack cluster")

    # Current price threshold
    current_price = hist_data["lmp_mwh"].iloc[-1]
    threshold = st.slider("Price Threshold ($/MWh)", 10, 80,
                           int(hist_data["lmp_mwh"].quantile(0.3)),
                           help="Start GPUs below this price, stop above")

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown(f"**Current Price:** ${current_price:.1f}/MWh")
        if current_price <= threshold:
            st.success(f"Below threshold (${threshold}/MWh) → GPUs should be RUNNING")
        else:
            st.warning(f"Above threshold (${threshold}/MWh) → GPUs should be IDLE")

    with col_r:
        st.markdown("**Controls:**")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Start All", width='stretch'):
                r = ctrl.execute_schedule_action("start_all", current_price)
                st.success(f"Started! {r['reason']}")
        with c2:
            if st.button("Stop All", width='stretch'):
                r = ctrl.execute_schedule_action("stop_all", current_price)
                st.warning(f"Stopped! {r['reason']}")
        with c3:
            if st.button("Refresh", width='stretch'):
                st.rerun()

    # Instance table
    st.markdown("#### Instances")
    instances = ctrl.list_instances()
    if instances:
        inst_df = pd.DataFrame(instances)
        st.dataframe(inst_df, hide_index=True, width='stretch')
    else:
        st.info("No instances found")

    # Available configurations
    with st.expander("Available GPU Configurations"):
        configs = ctrl.get_available_configs()
        if configs:
            cfg_df = pd.DataFrame(configs)
            st.dataframe(cfg_df, hide_index=True, width='stretch')

    # Event log
    if ctrl.event_log:
        with st.expander("Event Log"):
            for e in ctrl.get_event_log():
                st.text(f"[{e['timestamp'][:19]}] {e['event']} {e['job_id']}: {e['message']}")

    if cur == 3:
        st.button("Continue to Launch Training →", on_click=advance_step,
                  type="primary", width='stretch')

    st.divider()


# ============================================================
# STEP 5: Launch Training
# ============================================================

section_header(4, "Launch Training", "Decide whether to launch now, schedule for later, or defer based on Steps 1–4")

if cur >= 4:
    # ----------------------------------------------------------------
    # Pull computed values from Steps 1-4
    # ----------------------------------------------------------------
    timeline = result["timeline"]
    first_slot_running = bool(timeline.iloc[0]["running"])
    first_slot_price = float(timeline.iloc[0]["forecast_lmp"])

    # Find the next RUNNING window start time (if not running now)
    next_run_start = None
    next_run_price = None
    if not first_slot_running:
        future_running = timeline[timeline["running"]]
        if len(future_running) > 0:
            next_run_start = future_running.iloc[0]["timestamp"]
            next_run_price = float(future_running.iloc[0]["forecast_lmp"])

    # Compute how many hours until the next run window
    hours_until_run = None
    if next_run_start is not None:
        delta = pd.Timestamp(next_run_start) - pd.Timestamp(timeline.iloc[0]["timestamp"])
        hours_until_run = max(0, delta.total_seconds() / 3600)

    # ----------------------------------------------------------------
    # Launch Decision
    # ----------------------------------------------------------------
    st.markdown("#### Schedule Decision")

    if not result["feasible"]:
        decision = "infeasible"
        st.error("**INFEASIBLE** — The optimizer could not find a valid schedule. "
                 "Increase the deadline or reduce required hours.")
    elif current_price > threshold and not first_slot_running:
        decision = "defer"
        if next_run_start is not None:
            st.warning(
                f"**DEFER** — Current price **${current_price:.1f}/MWh** exceeds "
                f"threshold **${threshold}/MWh** and optimizer says IDLE now.  \n"
                f"Next optimal window: **{pd.Timestamp(next_run_start).strftime('%b %d, %I:%M %p')}** "
                f"(in ~{hours_until_run:.0f}h) at ~${next_run_price:.0f}/MWh"
            )
        else:
            st.error(
                f"**DEFER** — Current price **${current_price:.1f}/MWh** exceeds "
                f"threshold **${threshold}/MWh** and no RUNNING slots remain in the schedule."
            )
    elif first_slot_running and current_price <= threshold:
        decision = "launch"
        st.success(
            f"**LAUNCH NOW** — Price **${current_price:.1f}/MWh** is below "
            f"threshold **${threshold}/MWh** and optimizer says RUN.  \n"
            f"Estimated savings: **{result['electricity_savings_pct']:.1f}%** vs running unoptimized "
            f"(${result['electricity_savings_vs_baseline']:,.0f} saved)"
        )
    elif first_slot_running:
        # Schedule says run but price is above threshold — optimizer picked this slot anyway
        decision = "launch"
        st.info(
            f"**LAUNCH NOW** — Optimizer selected this slot despite price "
            f"**${current_price:.1f}/MWh** (above threshold ${threshold}/MWh). "
            f"This is the best option within the deadline."
        )
    else:
        decision = "scheduled"
        st.info(
            f"**SCHEDULED** — Price **${current_price:.1f}/MWh** is OK but optimizer "
            f"found cheaper slots ahead.  \n"
            f"Launch at: **{pd.Timestamp(next_run_start).strftime('%b %d, %I:%M %p')}** "
            f"(in ~{hours_until_run:.0f}h) at ~${next_run_price:.0f}/MWh"
        )

    # Summary metrics
    dm1, dm2, dm3, dm4 = st.columns(4)
    with dm1:
        st.metric("Current Price", f"${current_price:.1f}/MWh")
    with dm2:
        st.metric("Threshold", f"${threshold}/MWh")
    with dm3:
        st.metric("Schedule Says", "RUN" if first_slot_running else "WAIT")
    with dm4:
        if decision == "launch":
            st.metric("Decision", "LAUNCH NOW")
        elif decision == "scheduled" and hours_until_run is not None:
            st.metric("Launch In", f"~{hours_until_run:.0f}h")
        else:
            st.metric("Decision", "DEFERRED")

    st.divider()

    # ----------------------------------------------------------------
    # Backend Selection & Concrete Commands
    # ----------------------------------------------------------------
    st.markdown("#### Training Backend")

    backend = st.radio(
        "Backend",
        ["FluidStack SLURM + Script", "Tinker (Thinking Machines)"],
        horizontal=True,
    )

    ssh_host = os.environ.get("FLUIDSTACK_SSH_HOST", "")
    ssh_user = os.environ.get("FLUIDSTACK_SSH_USER", "user")
    ssh_port = os.environ.get("FLUIDSTACK_SSH_PORT", "22")
    tinker_key = os.environ.get("TINKER_API_KEY", "")

    # ---- FluidStack SLURM backend ----
    if backend == "FluidStack SLURM + Script":
        host_display = ssh_host if ssh_host else "<INSTANCE_IP>"

        if decision == "launch":
            st.markdown("##### Ready to launch")
            deploy_cmd = (
                f"python workload/controller.py deploy {host_display}"
                f"{f' --ssh_key ~/.ssh/id_rsa --user {ssh_user} --port {ssh_port}' if ssh_host else ''}"
            )
            st.code(deploy_cmd, language="bash")

            st.markdown("Monitor & manage:")
            st.code(
                f"python workload/controller.py status {host_display}\n"
                f"python workload/controller.py stop {host_display}    # saves checkpoint via SIGTERM\n"
                f"python workload/controller.py resume {host_display}  # resume from checkpoint",
                language="bash",
            )

        elif decision == "scheduled" and next_run_start is not None:
            launch_ts = pd.Timestamp(next_run_start)
            st.markdown(f"##### Scheduled for {launch_ts.strftime('%b %d, %I:%M %p')}")
            st.markdown(f"The optimizer identified a cheaper window starting in ~{hours_until_run:.0f}h. "
                        f"Run this command at that time, or use a cron/at job:")

            # Generate an `at` command for the scheduled time
            at_time = launch_ts.strftime("%H:%M %m/%d/%Y")
            deploy_cmd = (
                f"python workload/controller.py deploy {host_display}"
                f"{f' --ssh_key ~/.ssh/id_rsa --user {ssh_user} --port {ssh_port}' if ssh_host else ''}"
            )
            st.code(
                f"# Option 1: Run manually at {launch_ts.strftime('%b %d, %I:%M %p')}\n"
                f"{deploy_cmd}\n\n"
                f"# Option 2: Schedule with `at`\n"
                f'echo "{deploy_cmd}" | at {at_time}',
                language="bash",
            )

        else:
            st.markdown("##### Deferred — do not launch")
            st.markdown("Electricity is too expensive and no good window exists within the deadline. "
                        "Consider extending the deadline or waiting for prices to drop.")

    # ---- Tinker backend ----
    elif backend == "Tinker (Thinking Machines)":
        if not tinker_key:
            st.warning("Set `TINKER_API_KEY` env var to connect to Tinker")

        if decision == "launch":
            st.markdown("##### Ready to launch")
            tinker_cmd = (
                f"python workload/tinker_train.py train \\\n"
                f"  --model Qwen3-8B \\\n"
                f"  --epochs {job.required_hours // 8 if job.required_hours >= 8 else 3} \\\n"
                f"  --electricity_price {current_price:.1f} \\\n"
                f"  --price_threshold {threshold:.1f}"
            )
            st.code(tinker_cmd, language="bash")
            st.caption("Tinker will proceed — current price is within threshold.")

        elif decision == "scheduled" and next_run_start is not None:
            launch_ts = pd.Timestamp(next_run_start)
            st.markdown(f"##### Scheduled for {launch_ts.strftime('%b %d, %I:%M %p')}")
            st.markdown(f"Cheaper electricity in ~{hours_until_run:.0f}h. You can launch now with "
                        f"`--electricity_price` and Tinker will auto-defer, or wait and launch then.")

            tinker_cmd_now = (
                f"# Launch now — Tinker auto-defers (price ${current_price:.1f} > threshold ${threshold})\n"
                f"python workload/tinker_train.py train \\\n"
                f"  --model Qwen3-8B \\\n"
                f"  --electricity_price {current_price:.1f} \\\n"
                f"  --price_threshold {threshold:.1f} \\\n"
                f"  --resume"
            )
            tinker_cmd_later = (
                f"\n# Or launch at {launch_ts.strftime('%b %d, %I:%M %p')} "
                f"(~${next_run_price:.0f}/MWh)\n"
                f"python workload/tinker_train.py train \\\n"
                f"  --model Qwen3-8B \\\n"
                f"  --electricity_price {next_run_price:.1f} \\\n"
                f"  --price_threshold {threshold:.1f}"
            )
            st.code(tinker_cmd_now + tinker_cmd_later, language="bash")

        else:
            st.markdown("##### Deferred — do not launch")
            tinker_cmd = (
                f"# Will immediately defer (price exceeds threshold)\n"
                f"python workload/tinker_train.py train \\\n"
                f"  --model Qwen3-8B \\\n"
                f"  --electricity_price {current_price:.1f} \\\n"
                f"  --price_threshold {threshold:.1f}"
            )
            st.code(tinker_cmd, language="bash")
            st.caption("Tinker will print 'deferring training' and exit without running.")

    st.divider()

    # ----------------------------------------------------------------
    # Training Status (poll from status files)
    # ----------------------------------------------------------------
    st.markdown("#### Training Status")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    status_files = {
        "FluidStack SLURM/Local": os.path.join(project_root, "training_status.json"),
        "Tinker": os.path.join(project_root, "tinker_training_status.json"),
    }

    found_status = False
    for label, sf in status_files.items():
        if os.path.exists(sf):
            found_status = True
            try:
                with open(sf) as f:
                    ts = json.load(f)
                state = ts.get("state", "?")
                step = ts.get("current_step", "?")
                loss = ts.get("loss")
                model = ts.get("model", "?")
                st.markdown(f"**{label}**: {state} | Step {step} | "
                            f"Loss {loss:.4f if isinstance(loss, (int, float)) else 'N/A'} | "
                            f"Model: {model}")
            except (json.JSONDecodeError, KeyError):
                pass

    if not found_status:
        if decision == "launch":
            st.info("No active training yet. Run the command above to start.")
        elif decision == "scheduled":
            st.info("Training is scheduled for a future window. No active job yet.")
        else:
            st.info("Training deferred. Waiting for better electricity prices.")


# ============================================================
# Footer
# ============================================================

st.divider()
st.markdown("""
<div style="text-align: center; color: #999; font-size: 0.85rem;">
    ⚡ <b>Power to Prefill</b> — Energy-Aware AI Training Scheduler<br>
    SemiAnalysis x FluidStack Hackathon @ GTC 2026<br>
    <i>"From Megawatts to Prefill, from Electrical Transformers to Transformer Models"</i>
</div>
""", unsafe_allow_html=True)
