#!/bin/bash
#SBATCH --job-name=sensitivity
#SBATCH --partition=RTX3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/sens-%j.out

# Operating-point sensitivity check promised in PREREGISTRATION.md Section 6.
#
#   1. recalibrate the frozen judges at 80% and 95% specificity
#   2. regenerate and score at all three operating points, 18 runs
#         2 pairs x 3 seeds x (control + withheld)
#
# N controls the cost. 500 is a quarter of the original run and enough to show
# whether the verdict flips. Set N=2000 and BS=500 to reproduce the published
# images bit-for-bit, at four times the time.
#
# Submit with:  sbatch scripts/run_sensitivity.sbatch
# Then:         python scripts/aggregate_sensitivity.py > results/sensitivity_table.md

P=~/composition-gap/env/bin/python
S=~/composition-gap/scripts
N=500
W=3.0

echo "=== 1. recalibrate judges at 80 / 90 / 95 percent specificity ==="
$P $S/calibrate_extra.py
echo

echo "=== 2. regenerate and score ==="
for PAIR in cardiomegaly+effusion effusion+edema; do
  case $PAIR in
    cardiomegaly+effusion) WH=wh_cardiomegaly_effusion ;;
    effusion+edema)        WH=wh_effusion_edema ;;
  esac
  for SEED in 0 1 2; do
    for TAG in full $WH; do
      echo "--- $TAG seed $SEED $PAIR ---"
      $P $S/sensitivity_eval.py --tag $TAG --seed $SEED --pair $PAIR \
                                --n $N --w $W
    done
  done
done

echo
echo "done. Now run:"
echo "  $P $S/aggregate_sensitivity.py > results/sensitivity_table.md"