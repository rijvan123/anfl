#!/usr/bin/env bash
# ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
# Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
# Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
# Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
# Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl
# Runs every experiment of Sects 4-5 with seeds 0-4, in the order used for the paper (CPU; about two days on 8 cores).
# Needs the parsed datasets in $ANFL_DATA (see docs/reproduce.md). Results go to $ANFL_WORK/results, logs to $ANFL_WORK/logs.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
export ANFL_WORK="${ANFL_WORK:-$PWD/work}"; export ANFL_DATA="${ANFL_DATA:-$PWD/data_store}"; export NT="${NT:-2}"
mkdir -p "$ANFL_WORK/logs"; L="$ANFL_WORK/logs"
SEEDS="${SEEDS:-0 1 2 3 4}"
python "$HERE/s5_data.py" d1 d3           > "$L/cache.log" 2>&1     # D1/D3 caches (keyed-hash subsets, scalers fitted on training rows)
python "$HERE/d2_cache.py"                > "$L/d2_cache.log" 2>&1  # D2 evidence-graph tensors
python "$HERE/exp_d1.py" $SEEDS           > "$L/exp_d1.log" 2>&1    # D1 detection/attribution: P-temporal, P-base-rate, P-challenge, P-obfuscated, P-missing
python "$HERE/exp_stream_d1.py" $SEEDS    > "$L/exp_stream_d1.log" 2>&1  # D1 P-stream: label-free adaptation, drift gate, rollback
python "$HERE/exp_d3.py" $SEEDS           > "$L/exp_d3.log" 2>&1    # D3 detection and type attribution
python "$HERE/exp_d2.py" $SEEDS           > "$L/exp_d2.log" 2>&1    # D2 correlation, chains, localization, conformal coverage
python "$HERE/exp_d2_extra.py" $SEEDS     > "$L/exp_d2_extra.log" 2>&1
python "$HERE/exp_d5.py" $SEEDS           > "$L/exp_d5.log" 2>&1    # D5 memory-view benchmark
python "$HERE/exp_xsrc.py" $SEEDS         > "$L/exp_xsrc.log" 2>&1  # P-cross-source
python "$HERE/exp_ledger.py" $SEEDS       > "$L/ledger.log" 2>&1    # ledger overhead and simulated tampering
python "$HERE/exp_sens.py" a $SEEDS       > "$L/sens_a.log" 2>&1    # parameter sensitivity
python "$HERE/exp_sens.py" b $SEEDS       > "$L/sens_b.log" 2>&1
python "$HERE/exp_sens.py" c $SEEDS       > "$L/sens_c.log" 2>&1
python "$HERE/case_study.py"              > "$L/case_study.log" 2>&1
python "$HERE/analysis.py"                > "$L/analysis.log" 2>&1  # statistics and Tables 2-5
echo "all experiments done: $ANFL_WORK/results"
