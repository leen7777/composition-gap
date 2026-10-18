#!/bin/bash
#SBATCH --job-name=indep
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/indep-%j.out

~/composition-gap/env/bin/python ~/composition-gap/scripts/independence_sweep.py \
  --tag "${TAG:-full}" --seed "${SEED:-0}" \
  --w "${W:-3.0}" --n "${N:-1000}" --steps "${STEPS:-100}" --bs "${BS:-500}"
