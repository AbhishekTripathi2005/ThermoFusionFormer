#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python -m streamlit run app.py --global.developmentMode false --browser.gatherUsageStats false
