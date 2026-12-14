#!/usr/bin/env bash
# Regenerate all figures from the stored data (no new particle simulations).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p figures
(cd certification && python3 figs_paper2.py)
(cd speed_limit && python3 fig_prl2.py && python3 fig_speed_heat.py && python3 fig_exponent.py)
(cd marconi_puglisi && python3 fig.py && mv -f "Marconi-Puglisi rerun.png" ../figures/marconi_puglisi_rerun.png)
echo "Figures written to figures/"
