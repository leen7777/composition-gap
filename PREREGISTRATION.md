# Preregistration — Composition Gap

**Project:** Testing compositional generalization in conditional diffusion models for chest radiograph synthesis
**Author:** Leen, KFUPM — RES-200
**Written:** 2 October 2026
**Status:** Fixed before any generative model has been trained. Changes after this date are logged under Deviations.

## 1. Question

Conditional diffusion models are used to generate synthetic medical images on the argument that
they can cover rare presentations. Rare presentations are often rare *combinations* of findings
rather than rare individual findings. This study asks whether such a model can generate a
combination it was never shown, given that it saw each finding separately.

**RQ1 (primary, confirmatory).** When a conditional diffusion model has seen finding A and seen
finding B but never together, does it produce images containing both at a lower rate than an
otherwise identical model that saw the combination?

**RQ2 (secondary, exploratory).** Does any such deficit vary with how rare the withheld
combination is in the real data? With few pairs this cannot support a scaling law. It will be
described, not fitted: no trend line, no correlation statistic, no p-value.

## 2. Data

ChestMNIST (MedMNIST), derived from NIH ChestX-ray14. Public, no data use agreement.
Splits as shipped: train 78,468 / val 11,219 / test 22,433. Multi-label, 14 findings.

Label order was verified by hand on 1 Oct 2026 and written to `configs/labels.yaml`.
Index 0 is atelectasis, 1 cardiomegaly, 2 effusion, 9 edema.

Resolution: 64x64, unless the 128x128 test described in section 4 changes it.

## 3. The judge (measuring instrument)

An independently trained multi-label classifier is the measurement device. It is trained on real
images only and never sees anything a generator produced.

ImageNet-pretrained DenseNet-121, final layer replaced with 14 outputs. Images are repeated to
3 channels, resized to 224, normalised with ImageNet statistics. Loss BCEWithLogits. Adam, lr 1e-4,
batch 64, 12 epochs, three seeds. The checkpoint from the best epoch by mean validation AUC is kept.

**Freeze rule.** Once the judge is chosen it is frozen: not retrained, not re-thresholded, not
replaced, for the rest of the project. Adjusting the instrument after seeing what it measures would
invalidate every comparison made with it.

## 4. Gate 1 — is the judge good enough (result)

Criterion, fixed in advance: validation AUC >= 0.82 for every finding used in a pair.
If a finding fails, it is dropped and pairs are re-picked. The threshold is not lowered.

Result, 2 Oct 2026, mean over three seeds (mean AUC across all 14 findings: 0.814, 0.817, 0.814):

| finding | AUC | |
|---|---|---|
| edema | 0.903 | pass |
| cardiomegaly | 0.896 | pass |
| effusion | 0.873 | pass |
| hernia | 0.866 | pass |
| pneumothorax | 0.860 | pass |
| emphysema | 0.841 | pass |
| mass | 0.835 | pass (excluded on resolution grounds) |
| consolidation | 0.807 | fail |
| atelectasis | 0.791 | fail |
| pleural thickening | 0.788 | fail |
| fibrosis | 0.788 | fail |
| pneumonia | 0.744 | fail |
| nodule | 0.725 | fail |
| infiltration | 0.695 | fail |

Atelectasis fails. Published models at full resolution report roughly 0.81 for this finding, so
0.791 at 64 pixels is close to the field's own ceiling rather than a training failure. The
threshold is nonetheless not being lowered.

**128x128 test, declared before its result was known.** One judge was trained at
128x128 (job 29902, submitted 2 Oct, seed 0). The decision rule, fixed in advance:

- If atelectasis reached AUC >= 0.82 at 128, the whole project would move to
  128x128, the judge would be retrained at 128 with three seeds and re-frozen,
  and atelectasis would be reinstated.
- If it did not, the project would stay at 64x64 and atelectasis would be dropped.

**Result (3 Oct):** atelectasis AUC 0.802 at 128 (mean val AUC over 14 findings
0.8241), below 0.82. The project therefore stays at 64x64 and atelectasis is
dropped, as pre-specified. The 128px judge is not used. This is the application
of a pre-registered rule, not a deviation.

Note: the best epoch is selected on validation AUC, so reported validation AUCs
are slightly optimistic. Validation AUC peaked early and declined in later epochs
(overfitting) at both 64px and 128px.

## 5. Pair selection

A pair is usable only if both findings pass Gate 1, both are large enough to be represented at the
working resolution, and the pair appears in at least **30 validation images** so that the judge's
real-image reference rate can be estimated at all.

The 30-image rule was fixed before the counts were examined per pair. It removed
atelectasis+edema, which has only 15 validation images, despite that pair having been the intended
low endpoint in earlier planning.

Pairs if the project stays at 64x64 (atelectasis excluded):

| pair | train | val | lift |
|---|---|---|---|
| cardiomegaly + effusion | 741 | 90 | 3.22 |
| effusion + edema | 437 | 53 | 2.19 |

Pairs if the project moves to 128x128 (atelectasis reinstated):

| pair | train | val | lift |
|---|---|---|---|
| atelectasis + effusion | 2,226 | 301 | 2.36 |
| cardiomegaly + effusion | 741 | 90 | 3.22 |
| effusion + edema | 437 | 53 | 2.19 |

Effusion appears in every pair. This is partly deliberate — holding one finding constant means
differences between pairs come from the partner finding rather than from effusion's own
renderability — but the pairs are not statistically independent and this is reported as a
limitation.

## 6. Measurement protocol

Every model, control and treatment alike, is measured identically. Differences between models must
come only from which images were withheld.

- same frozen judge and same thresholds (per class, 90% specificity on validation; 80% and 95%
  reported only as sensitivity checks)
- 1,000 samples per condition for every model
- same scheduler, same number of sampling steps, same guidance strength
- shared initial noise across models, so model differences are not noise differences
- conditions per model: A alone, B alone, A+B, one seen pair, unconditional

Recorded for every model and pair, always together:

    p_A, p_B, J_AB, p_A_joint, p_B_joint, J_real
    R = J_AB / J_real
    C = J_AB / (p_A * p_B)

plus per-image boolean detections, the A-only / B-only / neither / both counts, 95% bootstrap
confidence intervals, and the hashes of the measurement script and threshold file.

`R` is the reported magnitude: how much of the judge's own real-image ceiling the generator
reaches. `C` adjusts for the fact that withholding a pair also removes support for each finding
individually. Both are always reported, never `C` alone.

For pairs with lift above 1, a faithful generator should give C above 1, because the findings are
positively correlated in reality. C is therefore compared against the control model, not against 1.

## 7. Gate 2 — is the generator measurable at all

On combinations the control model *did* train on, per pair:

    R_seen >= 0.5   AND   J_AB >= 3 x unconditional base rate

0.5 and 3x are judgment calls chosen for headroom above noise, not derived quantities. They are
fixed here, before any image has been generated. No treatment model is trained until Gate 2 passes.

## 8. Primary outcome

For a given pair, the deficit is **reproducible** if:

    delta = C_control - C_withheld > 0 in all three seeds
    AND the per-seed bootstrap 95% CI for delta excludes 0

The bootstrap captures sampling noise; the seeds capture training variance. They are different
sources of uncertainty and both are reported. No test pools across pairs, since the pairs share
findings.

## 9. Controls

- Full-data control, three seeds.
- Random-ablation control, three seeds, removing the same number of randomly chosen images as the
  largest withheld pair, to answer "you simply trained on less data".
- A per-run label-count table reporting how many images of each of the 14 findings each training
  set lost. An exactly label-matched control is impossible at equal dataset size, so this table is
  reported instead and in addition.

## 10. Other fixed rules

- The test split is opened once, at the end, for final AUCs and J_real. It is not used for any
  tuning or model-selection decision.
- Three seeds throughout. A standard deviation from n = 3 is itself noisy, and this is stated as a
  limitation rather than hidden.
- A null result is reported as one: "no deficit was detected in this setting", together with the
  smallest deficit the measurement could have resolved.
- Claims are scoped to the model, resolution, dataset and training budget actually tested. Nothing
  is claimed about conditional diffusion models in general.
- Literature searches are dated. The novelty claim is "we found no prior medical-image study that
  evaluates held-out clinical-finding combinations using an independent joint-detection measure",
  not that no such work exists.

## Deviations

Logged with date and reason. Deviating is allowed; deviating silently is not.

- **2026-10-02** — The rarity range narrowed from the fifteenfold figure in the submitted RES-200
  summary. That figure came from the full NIH dataset; the ChestMNIST training split gives 13.7x
  for the same pairs. After applying the 30-validation-image rule and Gate 1, the achievable range
  is about 5x at 128 pixels or 1.7x at 64 pixels. Reason: pairs rare enough for a wide range have
  too few validation images to estimate J_real reliably. A narrower range measured soundly was
  preferred to a wider one resting on 15 images.
- **2026-10-02** — Intended low endpoint changed from atelectasis+edema to effusion+edema. Reason:
  15 validation images, and lift 0.95, meaning that pair co-occurs slightly less than chance and
  sits awkwardly on a rarity axis.


  ## Amendment 1 (5 Oct 2026, written before any image was generated)

Clarifications to Sections 6-8; no other section changes.

- Base rate in Gate 2 = the judge's both-finding rate on unconditional samples
  (generator conditioned on its learned null vector), J_uncond.
- Gate 2 is evaluated separately for each of the three frozen judges. A pair passes
  if it passes for at least 2 of the 3 judges. All three judges' results are reported.
- Generator configuration, identical for the control and every withheld model:
  UNet width 64 (channels 64/128/256/256), 40,000 steps, batch 128, AdamW lr 2e-4,
  EMA 0.999, 10% condition dropout, DDPM training, DDIM sampling with 100 steps,
  2,000 samples per condition.
- Guidance scale w is chosen once, on the full-data control only, from {1, 2, 3},
  as the value maximising mean J_AB over the two pairs and three judges, and is then
  fixed for all models. No withheld model is used to choose it.

  ## Amendment 2 (5 Oct 2026, after control evaluation, before any withheld model)

Gate 2 evaluated on the full-data control (seed 0), 2,000 samples per condition.
Guidance scale w=3.0 selected by the rule in Amendment 1 (highest mean J_AB over
2 pairs x 3 judges; results in results/eval_full_s0_*). Both pairs pass Gate 2
for all three judges at w=2 and w=3. w=3.0 is fixed for all models.
Note: at w=3, R_seen > 1 for all pairs and judges (guidance exaggerates judged features).

## Amendment 3 (6 Oct 2026, written before any withheld-model evaluation was read)

Primary outcome (Section 8) is computed separately for each of the three frozen judges,
for each pair, with each withheld seed compared to the full-data control of the same seed.
RQ1 is supported for a pair if, for at least 2 of the 3 judges, Delta > 0 in all 3 seeds
and the per-seed 95% interval excludes 0. Results for all judges and seeds are reported
whatever the outcome. The random-ablation control (741 random images removed) is reported
alongside as the reference for data-size effects. Delta_pair is compared with Delta_random.


## Results freeze (7 Oct 2026)

All training and evaluation complete: 2 pairs x 3 seeds x {control, withheld,
random-ablation}, 3 frozen judges, w=3.0, 2,000 samples per condition.
Aggregate table in results/final_table.txt, tagged results-freeze-2026-10-07.
Primary outcome under Amendment 3: RQ1 not supported for either pair.
cardiomegaly+effusion, 0 of 3 judges qualify. effusion+edema, 1 of 3 judges
qualify (judge 0, 3/3 seeds; judges 1 and 2, 2/3 seeds each, seed 1 failing in both).
Delta positive in 9 of 9 effusion+edema rows; random-ablation Delta near zero
(-1.3 to +0.9). No analysis decisions were changed after this table was read.