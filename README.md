# ⚡ Power to Prefill

**Energy-aware AI training scheduler — from megawatts to prefill, from electrical transformers to transformer models.**

> Built for SemiAnalysis x FluidStack Hackathon @ GTC 2026

## The Problem

AI datacenters consume megawatts of power. Electricity prices vary 2-5x within a single day (ERCOT peak vs off-peak). Yet most training jobs run 24/7 without regard to electricity cost.

## The Solution

Power to Prefill automatically schedules GPU training workloads around electricity price signals:

1. **Real-time electricity data** from ERCOT (Texas), CAISO (California), and PJM (Virginia/Mid-Atlantic)
2. **Price forecasting** using historical patterns and time-series analysis
3. **Schedule optimization** — constrained LP that minimizes electricity cost while meeting training deadlines
4. **FluidStack integration** — automatically start/stop GPU instances based on price signals
5. **Multi-region arbitrage** — run workloads in whichever electricity market is cheapest

## Quick Start

```bash
chmod +x run.sh && ./run.sh
```

Open `http://localhost:8501`.

## Key Results

For a 2048x H100 cluster (1.86 MW):
- **17-20% electricity cost reduction** per training run
- **$5,000+** savings via cross-region arbitrage (ERCOT vs CAISO)
- **Six-figure annual savings** at datacenter scale

## Architecture

```
power-to-prefill/
├── data/
│   └── electricity.py      # ERCOT/CAISO/PJM price data + forecasting
├── scheduler/
│   ├── optimizer.py         # Schedule optimization (greedy + constrained LP)
│   └── fluidstack.py        # FluidStack API integration
├── dashboard/
│   └── app.py               # Streamlit dashboard (4 tabs)
├── requirements.txt
├── run.sh
└── README.md
```

## License

MIT
