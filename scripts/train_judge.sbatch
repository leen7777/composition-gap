#!/bin/bash
#SBATCH --job-name=judge
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/judge-%A_%a.out
#SBATCH --array=0-2

~/composition-gap/env/bin/python ~/composition-gap/scripts/train_judge.py --seed $SLURM_ARRAY_TASK_ID