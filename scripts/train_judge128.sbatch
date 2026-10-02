#!/bin/bash
#SBATCH --job-name=judge128
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/judge128-%A_%a.out
#SBATCH --array=0-0

~/composition-gap/env/bin/python ~/composition-gap/scripts/train_judge.py --seed 0 --size 128