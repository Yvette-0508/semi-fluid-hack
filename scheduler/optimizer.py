"""
Energy-Aware Compute Scheduler

Given a training job and electricity price forecast, finds the optimal
schedule to minimize total energy cost while meeting the deadline.

This is a constrained optimization problem:
  Minimize: sum(price[t] * gpu_power * x[t]) for all t
  Subject to:
    - sum(x[t]) >= required_gpu_hours (job must complete)
    - x[t] ∈ {0, 1} (each slot: running or not)
    - deadline constraint
    - optional: minimum continuous run length
    - optional: max interruptions
"""

import numpy as np
import pandas as pd
from scipy import optimize
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.electricity import generate_realistic_electricity_prices, forecast_prices


# ============================================================
# Job Specification
# ============================================================

@dataclass
class TrainingJob:
    """Define a GPU training job to be scheduled."""
    name: str = "llama-finetune"
    gpu_type: str = "H100_SXM"
    gpu_count: int = 8
    required_hours: float = 48       # total GPU-hours needed
    deadline_hours: float = 72       # must finish within this window
    preemptible: bool = True         # can be paused/resumed?
    min_run_length_hours: float = 1  # minimum continuous run (checkpoint interval)
    max_interruptions: int = 10      # max number of pause/resume cycles
    gpu_power_kw: float = 0.7       # power per GPU in kW (H100 SXM ~700W)
    pue: float = 1.3               # Power Usage Effectiveness (cooling overhead)
    gpu_cost_per_hour: float = 2.50  # FluidStack/neocloud rate $/GPU-hr
    priority: str = "cost"           # cost, speed, balanced

    @property
    def total_power_kw(self) -> float:
        """Total cluster power draw in kW (with PUE for cooling)."""
        return self.gpu_count * self.gpu_power_kw * self.pue

    @property
    def total_power_mw(self) -> float:
        """Total cluster power draw in MW."""
        return self.total_power_kw / 1000

    @property
    def cluster_description(self) -> str:
        return f"{self.gpu_count}x {self.gpu_type} ({self.total_power_kw:.0f}kW / {self.total_power_mw:.2f}MW)"


# ============================================================
# Schedule Optimizer
# ============================================================

def optimize_schedule(
    job: TrainingJob,
    price_forecast: pd.DataFrame,
    slot_minutes: int = 15,
) -> dict:
    """
    Find the cost-optimal schedule for a training job.

    Uses a greedy approach: sort time slots by price, fill cheapest first.
    This is optimal for the basic problem (no minimum run length constraint).
    For the constrained version, uses dynamic programming.
    """
    # Calculate number of slots needed
    slot_hours = slot_minutes / 60
    total_slots_needed = int(np.ceil(job.required_hours / slot_hours))
    deadline_slots = int(np.ceil(job.deadline_hours / slot_hours))

    # Limit forecast to deadline window
    forecast = price_forecast.head(deadline_slots).copy()
    n_available = len(forecast)

    if n_available < total_slots_needed:
        return {
            "feasible": False,
            "error": f"Not enough time slots ({n_available}) for job ({total_slots_needed} needed)",
        }

    # Calculate cost per slot (electricity + GPU rental)
    forecast["electricity_cost"] = (
        forecast["forecast_lmp"] * job.total_power_mw * slot_hours  # $/MWh * MW * h
    )
    forecast["gpu_rental_cost"] = job.gpu_cost_per_hour * job.gpu_count * slot_hours
    forecast["total_slot_cost"] = forecast["electricity_cost"] + forecast["gpu_rental_cost"]
    forecast["electricity_only_cost"] = forecast["electricity_cost"]

    if job.preemptible and job.priority == "cost":
        # Greedy: pick cheapest slots
        schedule = _greedy_schedule(forecast, total_slots_needed, job, slot_hours)
    elif job.priority == "speed":
        # Run immediately, no optimization
        schedule = _immediate_schedule(forecast, total_slots_needed, job, slot_hours)
    else:
        # Balanced: greedy with minimum run length constraint
        schedule = _constrained_schedule(forecast, total_slots_needed, job, slot_hours)

    return schedule


def _greedy_schedule(
    forecast: pd.DataFrame,
    slots_needed: int,
    job: TrainingJob,
    slot_hours: float,
) -> dict:
    """Greedy: pick the cheapest time slots."""
    forecast = forecast.copy()
    forecast["slot_idx"] = range(len(forecast))

    # Sort by electricity cost (GPU rental is same regardless of timing)
    sorted_slots = forecast.sort_values("electricity_cost")
    selected = sorted_slots.head(slots_needed).sort_values("slot_idx")

    # Build schedule
    schedule_mask = np.zeros(len(forecast), dtype=bool)
    schedule_mask[selected["slot_idx"].values] = True

    return _build_result(forecast, schedule_mask, job, slot_hours, "greedy_cost_optimal")


def _immediate_schedule(
    forecast: pd.DataFrame,
    slots_needed: int,
    job: TrainingJob,
    slot_hours: float,
) -> dict:
    """Immediate: run right now, no optimization."""
    schedule_mask = np.zeros(len(forecast), dtype=bool)
    schedule_mask[:slots_needed] = True

    return _build_result(forecast, schedule_mask, job, slot_hours, "immediate")


def _constrained_schedule(
    forecast: pd.DataFrame,
    slots_needed: int,
    job: TrainingJob,
    slot_hours: float,
) -> dict:
    """
    Constrained: greedy with minimum continuous run length.
    Groups time into blocks of min_run_length, picks cheapest blocks.
    """
    min_slots_per_block = max(1, int(job.min_run_length_hours / slot_hours))
    n = len(forecast)

    # Create blocks
    block_costs = []
    for i in range(0, n - min_slots_per_block + 1, min_slots_per_block):
        block_end = min(i + min_slots_per_block, n)
        block_cost = forecast["electricity_cost"].iloc[i:block_end].sum()
        block_costs.append((i, block_end, block_cost))

    # Sort blocks by cost
    block_costs.sort(key=lambda x: x[2])

    # Select cheapest blocks until we have enough slots
    schedule_mask = np.zeros(n, dtype=bool)
    slots_filled = 0
    interruptions = 0

    for start, end, cost in block_costs:
        if slots_filled >= slots_needed:
            break
        if interruptions >= job.max_interruptions and slots_filled > 0:
            # Check if this block is contiguous with existing schedule
            if start > 0 and not schedule_mask[start - 1]:
                continue

        schedule_mask[start:end] = True
        slots_filled += (end - start)
        interruptions += 1

    return _build_result(forecast, schedule_mask, job, slot_hours, "constrained_balanced")


def _build_result(
    forecast: pd.DataFrame,
    schedule_mask: np.ndarray,
    job: TrainingJob,
    slot_hours: float,
    strategy: str,
) -> dict:
    """Build the result dictionary from a schedule mask."""
    forecast = forecast.copy()
    forecast["running"] = schedule_mask

    # Cost calculations
    running_slots = forecast[forecast["running"]]
    idle_slots = forecast[~forecast["running"]]

    optimized_electricity_cost = running_slots["electricity_cost"].sum()
    optimized_gpu_cost = running_slots["gpu_rental_cost"].sum()
    optimized_total = optimized_electricity_cost + optimized_gpu_cost

    # Baseline: run immediately (first N slots)
    n_running = schedule_mask.sum()
    baseline_slots = forecast.head(n_running)
    baseline_electricity = baseline_slots["electricity_cost"].sum()
    baseline_gpu = baseline_slots["gpu_rental_cost"].sum()
    baseline_total = baseline_electricity + baseline_gpu

    # Worst case: run during most expensive slots
    worst_slots = forecast.nlargest(n_running, "electricity_cost")
    worst_electricity = worst_slots["electricity_cost"].sum()
    worst_total = worst_electricity + worst_slots["gpu_rental_cost"].sum()

    # Count interruptions
    transitions = np.diff(schedule_mask.astype(int))
    n_starts = (transitions == 1).sum() + (1 if schedule_mask[0] else 0)
    n_stops = (transitions == -1).sum() + (1 if schedule_mask[-1] else 0)

    # Average price during run vs overall
    avg_price_during_run = running_slots["forecast_lmp"].mean()
    avg_price_overall = forecast["forecast_lmp"].mean()

    # Schedule timeline
    timeline = forecast[["timestamp", "forecast_lmp", "electricity_cost", "running"]].copy()
    timeline["status"] = timeline["running"].map({True: "RUNNING", False: "IDLE"})

    return {
        "feasible": True,
        "strategy": strategy,
        "job_name": job.name,
        "gpu_type": job.gpu_type,
        "gpu_count": job.gpu_count,

        # Timing
        "total_run_hours": round(n_running * slot_hours, 1),
        "deadline_hours": job.deadline_hours,
        "utilization_pct": round(n_running / len(forecast) * 100, 1),
        "n_interruptions": int(n_starts - 1) if n_starts > 1 else 0,

        # Costs
        "optimized_electricity_cost": round(optimized_electricity_cost, 2),
        "optimized_gpu_cost": round(optimized_gpu_cost, 2),
        "optimized_total_cost": round(optimized_total, 2),

        "baseline_electricity_cost": round(baseline_electricity, 2),
        "baseline_total_cost": round(baseline_total, 2),

        "worst_case_total_cost": round(worst_total, 2),

        # Savings
        "electricity_savings_vs_baseline": round(baseline_electricity - optimized_electricity_cost, 2),
        "electricity_savings_pct": round((1 - optimized_electricity_cost / baseline_electricity) * 100, 1) if baseline_electricity > 0 else 0,
        "total_savings_vs_baseline": round(baseline_total - optimized_total, 2),
        "total_savings_pct": round((1 - optimized_total / baseline_total) * 100, 1) if baseline_total > 0 else 0,

        # Price stats
        "avg_price_during_run": round(avg_price_during_run, 2),
        "avg_price_overall": round(avg_price_overall, 2),
        "price_advantage": round(avg_price_overall - avg_price_during_run, 2),

        # Timeline
        "timeline": timeline,
    }


# ============================================================
# Multi-Region Arbitrage
# ============================================================

def multi_region_optimize(
    job: TrainingJob,
    regions: List[str] = None,
    days: int = 7,
) -> dict:
    """
    Optimize across multiple electricity markets.
    Spatial arbitrage: run in whichever region has cheapest power right now.
    """
    if regions is None:
        regions = ["ercot_west", "ercot_houston", "caiso_np15", "pjm_dom"]

    region_results = {}
    for region in regions:
        hist = generate_realistic_electricity_prices(days=days, region=region)
        forecast = forecast_prices(hist, horizon_hours=int(job.deadline_hours))
        result = optimize_schedule(job, forecast)
        region_results[region] = result

    # Find best region
    best_region = min(
        region_results.keys(),
        key=lambda r: region_results[r]["optimized_total_cost"] if region_results[r]["feasible"] else float('inf')
    )

    return {
        "best_region": best_region,
        "region_results": region_results,
        "savings_vs_worst_region": round(
            max(r["optimized_total_cost"] for r in region_results.values() if r["feasible"])
            - region_results[best_region]["optimized_total_cost"], 2
        ),
    }


if __name__ == "__main__":
    print("=== Power-to-Prefill Scheduler ===\n")

    # ============================================================
    # Two perspectives:
    # 1. DC Operator (FluidStack): owns hardware, pays electricity directly
    #    GPU cost = depreciation (fixed), electricity = variable cost
    # 2. End User (renting GPUs): pays $/GPU-hr, electricity baked in
    #    Only matters if provider passes through energy savings
    # ============================================================

    # DC Operator perspective: 10MW datacenter, ~11,000 H100s
    job = TrainingJob(
        name="dc-operator-batch-training",
        gpu_type="H100_SXM",
        gpu_count=11000,
        required_hours=48,
        deadline_hours=72,
        preemptible=True,
        gpu_cost_per_hour=0.0,  # operator owns hardware, no rental cost
        priority="cost",
    )

    print(f"Job: {job.name}")
    print(f"Cluster: {job.cluster_description}")
    print(f"Required: {job.required_hours}h, Deadline: {job.deadline_hours}h")
    print(f"NOTE: DC operator model — GPU cost = $0 (owned hardware), optimizing electricity only")

    # Get price data and forecast
    hist = generate_realistic_electricity_prices(days=7, region="ercot_west")
    forecast = forecast_prices(hist, horizon_hours=72)

    print(f"\nForecast: {len(forecast)} slots over {job.deadline_hours}h")
    print(f"Price range: ${forecast['forecast_lmp'].min():.0f} - ${forecast['forecast_lmp'].max():.0f}/MWh")

    # Optimize
    result = optimize_schedule(job, forecast)

    print(f"\n=== Optimization Result ({result['strategy']}) ===")
    print(f"Feasible: {result['feasible']}")
    print(f"Run hours: {result['total_run_hours']}h / {result['deadline_hours']}h deadline")
    print(f"Interruptions: {result['n_interruptions']}")
    print(f"Avg price during run: ${result['avg_price_during_run']}/MWh (vs ${result['avg_price_overall']}/MWh overall)")

    print(f"\n--- Cost Breakdown ---")
    print(f"Optimized:  Electricity ${result['optimized_electricity_cost']:>8.2f} + GPU ${result['optimized_gpu_cost']:>8.2f} = ${result['optimized_total_cost']:>8.2f}")
    print(f"Baseline:   Electricity ${result['baseline_electricity_cost']:>8.2f} + GPU ${result['optimized_gpu_cost']:>8.2f} = ${result['baseline_total_cost']:>8.2f}")
    print(f"Worst case: ${result['worst_case_total_cost']:>8.2f}")

    print(f"\n--- Savings ---")
    print(f"Electricity saved: ${result['electricity_savings_vs_baseline']:.2f} ({result['electricity_savings_pct']:.1f}%)")
    print(f"Total saved: ${result['total_savings_vs_baseline']:.2f} ({result['total_savings_pct']:.1f}%)")

    # Multi-region
    print(f"\n=== Multi-Region Arbitrage ===")
    multi = multi_region_optimize(job)
    print(f"Best region: {multi['best_region']}")
    for region, r in multi['region_results'].items():
        if r['feasible']:
            print(f"  {region:20s}: ${r['optimized_total_cost']:>8.2f} (elec: ${r['optimized_electricity_cost']:.2f})")
    print(f"Savings vs worst region: ${multi['savings_vs_worst_region']:.2f}")
