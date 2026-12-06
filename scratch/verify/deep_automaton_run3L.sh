#!/bin/bash
# c016: ждёт модель 3L, затем сверка со спецификацией, эталон, ε = 0 (сначала вариант sk0_sc0 с разложением).
cd /home/vadim/Documents/projects/nerode
export CUDA_VISIBLE_DEVICES="" DA_THREADS=20
until [ -f scratch/open/open_poison_L6_3L.report.txt ]; do sleep 10; done
P="uv run --no-sync python scratch/verify/deep_automaton.py"
$P spec L6_3L
$P spec L6
$P eps0 L6_3L decomp 0_0
$P eps0 L6_3L nodecomp 1_0,0_1,1_1
