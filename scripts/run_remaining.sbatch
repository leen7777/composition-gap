#!/bin/bash
#SBATCH --job-name=finalize
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/finalize-%j.out

P=~/composition-gap/env/bin/python

echo "=== 1. test-split pass ==="
$P ~/composition-gap/scripts/test_split.py

echo
echo "=== 2. matched real-image baseline on test ==="
$P ~/composition-gap/scripts/judge_baseline.py --split test

echo
echo "=== 3. Figure 2 sample panel ==="
$P ~/composition-gap/scripts/make_sample_panel.py --seed 0 --n 8 --w 3.0

echo
echo "done"
