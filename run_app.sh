#!/usr/bin/env bash
# ==============================================================================
# CardioDSP: Launch Script for Streamlit Dashboard
# Uses the ml_dl conda environment where streamlit and scipy are installed.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_EXEC="/home/amin/miniconda3/envs/ml_dl/bin/python"
STREAMLIT_EXEC="/home/amin/miniconda3/envs/ml_dl/bin/streamlit"

echo "=========================================================="
echo " 🫀 CardioDSP: ECG Denoising & Arrhythmia Screener"
echo "=========================================================="
echo "Starting Streamlit Dashboard at $SCRIPT_DIR/app.py ..."

"$STREAMLIT_EXEC" run "$SCRIPT_DIR/app.py" \
    --server.headless=false \
    --server.address=localhost \
    --theme.base="light" \
    --theme.primaryColor="#0D9488"
