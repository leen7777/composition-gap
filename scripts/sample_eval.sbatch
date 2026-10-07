#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=logs/eval-%j.out
~/composition-gap/env/bin/python ~/composition-gap/scripts/sample_eval.py --tag "$TAG" --seed "$SEED" --pair "$PAIR" --w "${W:-2.0}" --n "${N:-2000}"