#!/bin/bash
#SBATCH --job-name=calibrate
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/calibrate-%j.out
~/composition-gap/env/bin/python ~/composition-gap/scripts/calibrate_judge.py