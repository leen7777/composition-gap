
#!/bin/bash
#SBATCH --job-name=grids
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/grids-%j.out
~/composition-gap/env/bin/python ~/composition-gap/scripts/make_sample_grids.py --seeds ${SEEDS:-0} --ws ${WS:-3.0} --n "${N:-16}"


