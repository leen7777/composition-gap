#!/bin/bash
#SBATCH --job-name=gen
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/gen-%j.out
~/composition-gap/env/bin/python ~/composition-gap/scripts/train_gen.py --tag "$TAG" --seed "$SEED" --withhold "$WITHHOLD" --steps "${STEPS:-60000}"
