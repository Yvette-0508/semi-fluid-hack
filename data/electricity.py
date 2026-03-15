"""
Real-Time Electricity Price Data Module

Fetches live pricing via gridstatus (https://github.com/gridstatus/gridstatus):
- CAISO (California)
- ERCOT (Texas)
- PJM (Mid-Atlantic/Virginia)

No API keys needed for any ISO.
Falls back to realistic synthetic data when gridstatus is unavailable.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple

try:
    import gridstatus
    from gridstatus.base import Markets
    HAS_GRIDSTATUS = True
except ImportError:
    HAS_GRIDSTATUS = False
    Markets = None
    print("gridstatus not installed — will use synthetic data. pip install gridstatus")


# Region -> (ISO class, location/node filter)
REGION_MAP = {
    "caiso_np15": ("CAISO", "TH_NP15_GEN-APND"),
    "caiso_sp15": ("CAISO", "TH_SP15_GEN-APND"),
    "ercot_west": ("Ercot", "HB_WEST"),
    "ercot_houston": ("Ercot", "HB_HOUSTON"),
    "ercot_north": ("Ercot", "HB_NORTH"),
    "pjm_dom": ("PJM", "DOM"),
    "pjm_pepco": ("PJM", "PEPCO"),
    "pjm_aep": ("PJM", "AEP"),
}


def _get_iso(iso_name: str):
    """Get a gridstatus ISO object by name."""
    if not HAS_GRIDSTATUS:
        return None
    iso_map = {
        "CAISO": gridstatus.CAISO,
        "Ercot": gridstatus.Ercot,
        "PJM": gridstatus.PJM,
    }
    cls = iso_map.get(iso_name)
    return cls() if cls else None


def fetch_lmp(
    region: str = "caiso_np15",
    days: int = 3,
    market: str = "DAM",
) -> Optional[pd.DataFrame]:
    """
    Fetch LMP data from any supported ISO via gridstatus.
    market: "DAM" (day-ahead) or "REAL_TIME_5_MIN" / "REAL_TIME_15_MIN"
    """
    if not HAS_GRIDSTATUS:
        return None

    iso_name, location = REGION_MAP.get(region, ("CAISO", "TH_NP15_GEN-APND"))
    iso = _get_iso(iso_name)
    if iso is None:
        return None

    end = pd.Timestamp.now(tz="US/Pacific" if iso_name == "CAISO" else
                           "US/Central" if iso_name == "Ercot" else "US/Eastern")
    start = end - timedelta(days=days)

    try:
        print(f"  gridstatus: fetching {iso_name} {market} for {location}...")

        if iso_name == "Ercot":
            # ERCOT uses get_spp() for hub-level pricing (HB_WEST, HB_HOUSTON, etc.)
            # get_lmp() is node-level SCED only and doesn't accept 'market'
            market_enum_map = {
                "DAM": Markets.DAY_AHEAD_HOURLY,
                "REAL_TIME_5_MIN": Markets.REAL_TIME_15_MIN,  # ERCOT SPP uses 15-min RT
                "REAL_TIME_15_MIN": Markets.REAL_TIME_15_MIN,
            }
            market_enum = market_enum_map.get(market, Markets.REAL_TIME_15_MIN)
            df = iso.get_spp(
                date=start,
                end=end,
                market=market_enum,
                locations=[location],
                location_type="Trading Hub",
                verbose=False,
            )
        elif iso_name == "CAISO":
            # CAISO requires Markets enum, not string
            market_enum_map = {
                "DAM": Markets.DAY_AHEAD_HOURLY,
                "REAL_TIME_5_MIN": Markets.REAL_TIME_5_MIN,
                "REAL_TIME_15_MIN": Markets.REAL_TIME_15_MIN,
            }
            market_enum = market_enum_map.get(market, Markets.REAL_TIME_5_MIN)
            df = iso.get_lmp(
                date=start,
                end=end,
                market=market_enum,
                locations=[location],
                sleep=3,
            )
        else:
            # PJM and others
            df = iso.get_lmp(
                date=start,
                end=end,
                market=market,
                locations=[location],
            )

        if df is None or df.empty:
            print(f"  gridstatus: no data returned for {region}")
            return None

        # gridstatus returns columns like "LMP", "Time", "Location"
        # Normalize to our standard format
        lmp_col = None
        for col in ["LMP", "lmp", "SPP", "spp", "Total LMP"]:
            if col in df.columns:
                lmp_col = col
                break
        if lmp_col is None:
            # Try to find any column with "lmp" or "price" in the name
            for col in df.columns:
                if "lmp" in col.lower() or "price" in col.lower():
                    lmp_col = col
                    break

        time_col = None
        for col in ["Time", "Interval Start", "Interval End", "time", "timestamp"]:
            if col in df.columns:
                time_col = col
                break

        if lmp_col is None or time_col is None:
            print(f"  gridstatus: could not identify LMP/time columns in {list(df.columns)}")
            return None

        result = pd.DataFrame({
            "timestamp": pd.to_datetime(df[time_col]).dt.tz_localize(None),
            "lmp_mwh": pd.to_numeric(df[lmp_col], errors="coerce"),
            "region": location,
            "source": f"{iso_name.lower()}_{market.lower()}",
        })
        result = result.dropna(subset=["lmp_mwh"])
        result = result.sort_values("timestamp").reset_index(drop=True)
        result = _add_derived_columns(result)

        print(f"  gridstatus: {len(result)} records from {iso_name} ({location})")
        return result

    except Exception as e:
        print(f"  gridstatus fetch error ({iso_name}): {e}")
        return None


# ============================================================
# Helpers
# ============================================================

def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add standard derived columns to a price DataFrame."""
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
    df["is_peak"] = df["hour"].between(16, 19)
    df["is_valley"] = df["hour"].between(1, 5)
    df["dc_cost_per_hour"] = df["lmp_mwh"] * 10 / 1000  # 10MW datacenter
    return df


# ============================================================
# Synthetic Data (fallback, based on real market patterns)
# ============================================================

def generate_realistic_electricity_prices(
    days: int = 7,
    freq_minutes: int = 15,
    region: str = "ercot_west",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic electricity price data based on actual market patterns.

    Real characteristics:
    - Average LMP: $25-45/MWh
    - Intraday pattern: low 2-5am ($15-25), high 4-7pm ($40-80)
    - Occasional spikes to $200-5000/MWh
    - Weekend prices ~15-20% lower
    """
    np.random.seed(seed)

    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    timestamps = pd.date_range(start=start_time, end=end_time, freq=f"{freq_minutes}min")
    n = len(timestamps)

    base_configs = {
        "ercot_west": {"base": 28, "vol": 12, "spike_prob": 0.005},
        "ercot_houston": {"base": 35, "vol": 15, "spike_prob": 0.008},
        "ercot_north": {"base": 32, "vol": 13, "spike_prob": 0.006},
        "caiso_np15": {"base": 42, "vol": 18, "spike_prob": 0.004},
        "caiso_sp15": {"base": 45, "vol": 20, "spike_prob": 0.005},
        "pjm_dom": {"base": 38, "vol": 14, "spike_prob": 0.003},
        "pjm_pepco": {"base": 40, "vol": 15, "spike_prob": 0.004},
        "pjm_aep": {"base": 34, "vol": 12, "spike_prob": 0.003},
    }
    cfg = base_configs.get(region, base_configs["ercot_west"])

    hours = np.array([t.hour + t.minute / 60 for t in timestamps])
    morning_peak = 8 * np.exp(-0.5 * ((hours - 8) / 1.5) ** 2)
    evening_peak = 20 * np.exp(-0.5 * ((hours - 17) / 2.0) ** 2)
    overnight_trough = -12 * np.exp(-0.5 * ((hours - 3) / 2.0) ** 2)
    intraday = morning_peak + evening_peak + overnight_trough

    dow = np.array([t.dayofweek for t in timestamps])
    weekend_effect = np.where(dow >= 5, -0.15, 0.0) * cfg["base"]

    noise = np.zeros(n)
    theta = 0.3
    dt = freq_minutes / (60 * 24)
    for i in range(1, n):
        noise[i] = noise[i-1] * (1 - theta * dt) + cfg["vol"] * np.sqrt(dt) * np.random.randn()

    spikes = np.zeros(n)
    for i in range(n):
        if np.random.random() < cfg["spike_prob"]:
            spike_magnitude = np.random.uniform(100, 800)
            spike_duration = np.random.randint(1, 8)
            end_idx = min(i + spike_duration, n)
            spikes[i:end_idx] = spike_magnitude

    prices = cfg["base"] + intraday + weekend_effect + noise + spikes
    prices = np.maximum(prices, -10)

    dc_load_mw = 10.0
    cost_per_hour = prices * dc_load_mw / 1000

    df = pd.DataFrame({
        "timestamp": timestamps,
        "region": region,
        "lmp_mwh": np.round(prices, 2),
        "dc_cost_per_hour": np.round(cost_per_hour, 2),
        "hour": hours.astype(int),
        "is_weekend": dow >= 5,
        "is_peak": (hours >= 16) & (hours <= 19),
        "is_valley": (hours >= 1) & (hours <= 5),
        "source": "synthetic",
    })

    return df


# ============================================================
# Price Forecasting
# ============================================================

try:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoARIMA, SeasonalNaive
    HAS_STATSFORECAST = True
except ImportError:
    HAS_STATSFORECAST = False


def forecast_prices(
    historical: pd.DataFrame,
    horizon_hours: int = 24,
    freq_minutes: int = 15,
) -> pd.DataFrame:
    """
    Electricity price forecaster.

    Uses AutoARIMA (via statsforecast) when available — captures
    trend, seasonality, and autocorrelation from real historical data.
    Falls back to hourly-average heuristic otherwise.
    """
    if HAS_STATSFORECAST:
        try:
            return _forecast_arima(historical, horizon_hours, freq_minutes)
        except Exception as e:
            print(f"  ARIMA forecast failed ({e}), falling back to heuristic")

    return _forecast_heuristic(historical, horizon_hours, freq_minutes)


def _forecast_arima(
    historical: pd.DataFrame,
    horizon_hours: int,
    freq_minutes: int,
) -> pd.DataFrame:
    """ARIMA-based forecast using statsforecast."""
    horizon = horizon_hours * (60 // freq_minutes)
    season_length = 24 * (60 // freq_minutes)  # daily seasonality

    # statsforecast expects columns: unique_id, ds, y
    sf_df = pd.DataFrame({
        "unique_id": "lmp",
        "ds": pd.to_datetime(historical["timestamp"]),
        "y": historical["lmp_mwh"].values,
    }).sort_values("ds").reset_index(drop=True)

    sf = StatsForecast(
        models=[
            AutoARIMA(season_length=season_length),
            SeasonalNaive(season_length=season_length),
        ],
        freq=f"{freq_minutes}min",
        n_jobs=1,
    )
    sf.fit(sf_df)
    fc = sf.predict(h=horizon, level=[68, 95])

    # Build output DataFrame
    records = []
    for _, row in fc.iterrows():
        ts = row["ds"]
        arima_val = row.get("AutoARIMA", row.get("SeasonalNaive", 0))
        lo_68 = row.get("AutoARIMA-lo-68", arima_val - 5)
        hi_68 = row.get("AutoARIMA-hi-68", arima_val + 5)
        lo_95 = row.get("AutoARIMA-lo-95", arima_val - 10)
        hi_95 = row.get("AutoARIMA-hi-95", arima_val + 10)

        h = ts.hour
        records.append({
            "timestamp": ts,
            "forecast_lmp": round(max(float(arima_val), 0), 2),
            "ci_lower_68": round(max(float(lo_68), -10), 2),
            "ci_upper_68": round(float(hi_68), 2),
            "ci_lower_95": round(max(float(lo_95), -10), 2),
            "ci_upper_95": round(float(hi_95), 2),
            "hour": h,
            "is_peak": 16 <= h <= 19,
            "is_valley": 1 <= h <= 5,
        })

    print(f"  ARIMA forecast: {len(records)} periods ({horizon_hours}h ahead)")
    return pd.DataFrame(records)


def _forecast_heuristic(
    historical: pd.DataFrame,
    horizon_hours: int,
    freq_minutes: int,
) -> pd.DataFrame:
    """Fallback: hourly average + recent trend adjustment."""
    historical = historical.copy()
    historical["hour"] = historical["timestamp"].dt.hour

    hourly_avg = historical.groupby("hour")["lmp_mwh"].agg(["mean", "std", "min", "max"])
    hourly_avg.columns = ["avg", "std", "min", "max"]

    recent = historical.tail(24)
    recent_avg = recent["lmp_mwh"].mean()
    hist_avg = historical["lmp_mwh"].mean()
    trend_adjustment = (recent_avg - hist_avg) * 0.3

    last_ts = historical["timestamp"].max()
    forecast_ts = pd.date_range(
        start=last_ts + timedelta(minutes=freq_minutes),
        periods=horizon_hours * (60 // freq_minutes),
        freq=f"{freq_minutes}min"
    )

    records = []
    for ts in forecast_ts:
        h = ts.hour
        if h in hourly_avg.index:
            base = hourly_avg.loc[h, "avg"]
            std = hourly_avg.loc[h, "std"]
        else:
            base = hist_avg
            std = historical["lmp_mwh"].std()

        if ts.dayofweek >= 5:
            base *= 0.85

        forecast = base + trend_adjustment

        records.append({
            "timestamp": ts,
            "forecast_lmp": round(max(forecast, 0), 2),
            "ci_lower_68": round(max(forecast - std, -10), 2),
            "ci_upper_68": round(forecast + std, 2),
            "ci_lower_95": round(max(forecast - 1.96 * std, -10), 2),
            "ci_upper_95": round(forecast + 1.96 * std, 2),
            "hour": h,
            "is_peak": 16 <= h <= 19,
            "is_valley": 1 <= h <= 5,
        })

    return pd.DataFrame(records)


# ============================================================
# Main entry: get best available data
# ============================================================

def get_electricity_data(
    region: str = "caiso_np15",
    days: int = 7,
    try_live: bool = True,
) -> Tuple[pd.DataFrame, str]:
    """
    Get best available electricity data.
    Priority: gridstatus live → synthetic fallback.
    Returns: (dataframe, source_label)
    """
    if try_live and HAS_GRIDSTATUS:
        print(f"Fetching live data for {region} via gridstatus...")

        iso_name, location = REGION_MAP.get(region, ("CAISO", "TH_NP15_GEN-APND"))

        # Try DAM first (more complete), then real-time
        for market in ["DAM", "REAL_TIME_5_MIN"]:
            live = fetch_lmp(region=region, days=days, market=market)
            if live is not None and len(live) > 10:
                return live, f"{iso_name} {market} Live ({location}) via gridstatus"

        print(f"  Live fetch failed, falling back to synthetic data")

    # Fallback to synthetic
    df = generate_realistic_electricity_prices(days=days, region=region)
    return df, f"Synthetic ({region})"


if __name__ == "__main__":
    print("=== Electricity Data Module ===\n")
    print(f"gridstatus available: {HAS_GRIDSTATUS}\n")

    # Test CAISO
    print("--- CAISO ---")
    data, source = get_electricity_data(region="caiso_np15", days=3, try_live=True)
    print(f"Source: {source}")
    print(f"Records: {len(data)}")
    print(f"Price range: ${data['lmp_mwh'].min():.1f} - ${data['lmp_mwh'].max():.1f}/MWh")
    print(f"Mean: ${data['lmp_mwh'].mean():.1f}/MWh\n")

    # Test ERCOT
    print("--- ERCOT ---")
    data, source = get_electricity_data(region="ercot_west", days=3, try_live=True)
    print(f"Source: {source}")
    print(f"Records: {len(data)}\n")

    # Test forecasting
    print("--- Forecast ---")
    forecast = forecast_prices(data, horizon_hours=24)
    print(f"Forecast records: {len(forecast)}")
    print(f"Valley: ${forecast[forecast['is_valley']]['forecast_lmp'].mean():.1f}/MWh")
    print(f"Peak: ${forecast[forecast['is_peak']]['forecast_lmp'].mean():.1f}/MWh")
