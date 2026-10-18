#!/bin/bash
#SBATCH --job-name=jbase
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/jbase-%j.out

~/composition-gap/env/bin/python ~/composition-gap/scripts/judge_baseline.py --split "${SPLIT:-val}"
