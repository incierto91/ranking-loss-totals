#!/usr/bin/env bash
# Reproduce every number of the paper from scratch (seed 20261201; VaR/ES: audit seed 424242). Approximate times on one CPU core.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
t(){ local s=$SECONDS; echo ">> $*" >&2; "$@"; echo "   done in $((SECONDS-s)) s" >&2; }   # progress goes to stderr, so result files stay clean
cd code6
t $PY e1_alpha_amplio.py > ../results/e1.log
t $PY e2_suaves.py       > ../results/e2.log
t $PY e4_regla_T.py      > ../results/e4.log
cd ../code7 && t $PY e6_v7.py > ../results/e6.log
cd ../code10 && t $PY e8_v10.py > ../results/e8.log && t $PY e9_v10f.py > ../results/e9.log
cd ../code11 && t $PY k11_bounds.py > ../results/k11.log && t $PY num11_tv.py > ../results/num11.log
cd ../audit && t $PY a2_var_es.py > ../results/a2_var_es.out
cd .. && t $PY make_numbers.py
t $PY check_final.py
