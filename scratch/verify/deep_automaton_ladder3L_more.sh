#!/bin/bash
# c016: продолжение лестницы 3L после первой партии (порядки rev/rand0, сид центров 1, центры L3 из облака весов).
cd /home/vadim/Documents/projects/nerode
export CUDA_VISIBLE_DEVICES="" DA_THREADS=8
while pgrep -f "deep_automaton.py ladder L6_3L 0.3,0.1" > /dev/null; do sleep 10; done
P="uv run --no-sync python scratch/verify/deep_automaton.py"
$P ladder L6_3L 0.3 rev,rand0 0
$P ladder L6_3L 0.3 lex,rand1 0 weights
until [ -f scratch/verify/deep_automaton_cache/C3auto_L6_3L_sk1_sc0_m9.npy ]; do sleep 10; done
$P ladder L6_3L 0.3 lex,rev,rand0,rand1 1
