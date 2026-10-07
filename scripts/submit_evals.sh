#!/bin/bash
# Submit sample_eval for every FINISHED run that has no evaluation yet (w=3.0).
cd ~/composition-gap
W=3.0
submit() {
  tag=$1; s=$2; pair=$3
  [ -f results/gen_${tag}_seed${s}_train.json ] || return
  [ -f "results/eval_${tag}_s${s}_${pair}_w${W}.json" ] && return
  sbatch --export=ALL,TAG=$tag,SEED=$s,PAIR=$pair,W=$W scripts/sample_eval.sbatch
}
for s in 0 1 2; do
  submit wh_cardiomegaly_effusion $s cardiomegaly+effusion
  submit wh_effusion_edema $s effusion+edema
  for pair in cardiomegaly+effusion effusion+edema; do
    submit full $s $pair
    submit rand741 $s $pair
  done
done