#!/bin/bash
echo "⚡ Power to Prefill"
echo "Energy-Aware AI Training Scheduler"
echo "==================================="
pip install streamlit pandas numpy scipy requests plotly --break-system-packages -q 2>/dev/null
echo ""
echo "Starting dashboard at http://localhost:8501"
streamlit run dashboard/app.py --server.headless true --server.port 8501
