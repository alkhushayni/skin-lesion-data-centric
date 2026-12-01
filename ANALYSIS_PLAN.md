# Analysis plan, protocol v2 (pre-registration)

This file was committed and tagged `analysis-plan-v2` before any protocol-v2 experiment was run and
before the protocol-v2 code was written. It fixes what is run, what is compared with what, and when a
difference counts. A later change to this file is a deviation: it gets its own commit, and the
manuscript lists it with the reason.

Data: HAM10000 (10,015 dermoscopic images, 7 classes), cross-validated. External test sets: ISIC 2019
training images that are not in HAM10000 (the 7 HAM classes; SCC and UNK excluded) and PH2 (melanoma
vs nevus). The external sets are never used for training, model selection or tuning.

## 1. Splits

- 5-fold cross-validation, stratified by class and grouped by `lesion_id` (all images of a lesion fall
  in one fold). Split seed 42. Every image is tested exactly once.
- From each training fold, about 15 % of the images (lesion-grouped, stratified) are held out as the
  validation set. It is used for early stopping and for hyper-parameter selection only.
- A check that no lesion appears in two of train / validation / test runs for every fold and stops
  the run if it fails.
- Every class prior, class weight, margin, sampling weight and synthetic-image count is computed from
  the labels of the images the model is trained on in that fold, never from validation or test
  images. A class without a training image is counted as one image.

## 2. Backbones

Input 224 x 224, ImageNet mean and standard deviation, a dropout layer (p = 0.2) directly before the
7-class output layer of every backbone.

| Name | Weights | Source |
|---|---|---|
| `efficientnet_b0` | ImageNet-1k | torchvision `EfficientNet_B0_Weights.IMAGENET1K_V1` |
| `convnext_tiny` | ImageNet-1k | torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` |
| `dinov2_vitb14` | DINOv2 (LVD-142M) | timm `vit_base_patch14_dinov2.lvd142m`, position embedding resampled to 224 px |
| `panderm` | PanDerm_Base, ViT-B/16, the smallest public PanDerm checkpoint | `panderm_bb_data6_checkpoint-499.pth` from github.com/SiyuanYan1/PanDerm |

All four are fully fine-tuned. PanDerm is trained with mixed precision and gradient checkpointing.
One exception is fixed in advance: before any training, one training step of PanDerm at batch 16 is
measured on the target GPU (16 GB T4). If its peak memory is above 15 GB, only the last 4 transformer
blocks, the final normalisation and the head of PanDerm are trained. This choice is made once from
the memory measurement, never from results, and is written to the run's configuration file.

Limit known in advance: we cannot check whether the pre-training images of DINOv2 or PanDerm include
images of the three test sets (without labels). Results of these two backbones are reported with that
caveat.

## 3. Training (every classifier)

- AdamW, weight decay 0.05 on all trained parameters, batch size 16, mixed precision on GPU.
- Learning rate: linear warm-up from 0 over the first epoch, then cosine decay to 0 at the last
  possible epoch.
- At most 40 epochs; early stopping when the validation macro-F1 has not improved for 8 epochs; the
  epoch with the best validation macro-F1 is kept.
- Augmentation: horizontal and vertical flips, rotation up to 30 degrees, translation up to 10 %, scale
  0.9 to 1.1, brightness 0.2.
- Every condition of one backbone and fold starts from the same initial weights
  (seed = 42 + 10 x fold + backbone index) and uses the same folds.

Hyper-parameters selected on validation data (fold 0 only, validation macro-F1 only, the test fold is
not evaluated):

| Hyper-parameter | Candidates | Selected with |
|---|---|---|
| Learning rate, per backbone | 1e-4, 3e-5, 1e-5 | baseline |
| Focal gamma, per backbone | 1, 2 | focal loss at the selected learning rate |
| LDAM largest margin, per backbone | 0.3, 0.5 | LDAM-DRW at the selected learning rate |

The candidate with the highest validation macro-F1 wins; an exact tie goes to the smaller value. The
selected learning rate of a backbone is used for all its conditions in all folds. Nothing else is
tuned.

## 4. Conditions

### 4.1 Full-label conditions (all four backbones)

| Name | Definition |
|---|---|
| `baseline` | cross-entropy |
| `cwl` | class-weighted cross-entropy, w_c = N / (C n_c) |
| `focal` | focal loss, gamma selected (section 3) |
| `oversample` | class-balanced sampling with replacement, cross-entropy |
| `diffusion` | training fold plus synthetic images from one class-conditional diffusion model per fold (DDPM, 128 px, 40,000 steps; DDIM 50 steps; classifier-free guidance 2.0); each class topped up to 1500 images |
| `logit_adjusted_loss` | logit-adjusted cross-entropy (Menon et al. 2021), tau = 1 |
| `ldam_drw` | LDAM loss (Cao et al. 2019) on a normalised output layer with scale 30, largest margin selected (section 3); deferred re-weighting with effective-number weights (beta = 0.9999) from 60 % of the 40 epochs, i.e. from epoch 25; early stopping cannot stop before epoch 25 |
| `crt` | classifier re-training (Kang et al. 2020): the trained `baseline` network of the same backbone and fold with all layers before the output layer frozen; the output layer is re-initialised and trained 10 epochs with class-balanced sampling (AdamW, learning rate 1e-3, same schedule shape); the best of the 10 epochs on validation macro-F1 is kept |
| `posthoc_la` | post-hoc logit adjustment (Menon et al. 2021), tau = 1, applied to the saved probabilities of the same `baseline` network: p'_c proportional to p_c / prior_c; no training |

Balanced softmax (Ren et al. 2020) is the same loss as `logit_adjusted_loss` with tau = 1 (log n_c and
log prior_c differ by a constant that the softmax removes). It is implemented and unit-tested, but it
is not a condition of this protocol. The DCGAN condition and the backbones of protocol v1 stay in the
code and are not part of this protocol.

### 4.2 Label budgets and label-budget conditions

Backbones: `efficientnet_b0`, `dinov2_vitb14`, `panderm`.

Budgets, as shares of the images of the training fold (whole lesions are drawn class by class):
50 % labelled for the semi-supervised conditions; active learning starts from 20 % labelled and adds
5 % per round up to 50 % (6 rounds). The other training images are treated as unlabelled; the
validation set stays fully labelled.

| Name | Definition | Equal-budget reference |
|---|---|---|
| `sup50` | supervised on the 50 % labelled subset | reference |
| `selftrain` | self-training from `sup50`: pseudo-labels with confidence >= 0.90, at most 5 iterations of 10 epochs, iteration chosen on validation macro-F1 | `sup50` |
| `st_cwl` | `selftrain` with class-weighted loss | `sup50`, and `selftrain` |
| `fixmatch` | FixMatch, threshold 0.95, mu = 2, lambda = 1, at most 50 epochs | `sup50` |
| `random` | random queries, 20 % to 50 % | reference |
| `al_lc`, `al_entropy`, `al_bald`, `al_coreset` | active learning with least confidence, entropy, BALD (10 Monte-Carlo dropout passes), core-set k-centre; 10 epochs per round | `random` |
| `al_cwl` | `al_lc` with class-weighted loss | `al_lc` |

Label-budget conditions use the learning rate selected for the backbone in section 3.

## 5. Metrics

Primary: macro-F1 (unweighted mean of the 7 per-class F1 values of the arg-max prediction), computed
on the pooled out-of-fold predictions of the 5 folds.

Secondary, reported without tests unless stated: accuracy, balanced accuracy, MCC, macro one-vs-rest
AUC, per-class F1, melanoma AUC, melanoma sensitivity at 80 % specificity, melanoma specificity at
90 % sensitivity, expected calibration error (15 bins), Brier score. Per-fold mean and standard
deviation are reported for description only.

## 6. Statistical tests

For a comparison of condition A with its reference B on the same backbone:

- Delta macro-F1 = macro-F1(A) - macro-F1(B) on the pooled out-of-fold predictions.
- Paired bootstrap with 2000 resamples, clustered by lesion (all images of a lesion are drawn
  together): 95 % percentile interval, and the two-sided p-value
  p = 2 x min(share of resamples with Delta <= 0, share with Delta >= 0), not below 1/2000.
- The exact McNemar test on correct/incorrect predictions is reported as a secondary test.
- p-values are Holm-adjusted within each family below. Families are fixed here and do not shrink if a
  comparison is uninteresting.

| Family | Comparisons | Backbones | Size |
|---|---|---|---|
| F1 full-label, internal | each of the 8 conditions `cwl`, `focal`, `oversample`, `diffusion`, `logit_adjusted_loss`, `ldam_drw`, `crt`, `posthoc_la` vs `baseline` | 4 | 32 |
| F2 label-budget, internal | `selftrain`, `st_cwl`, `fixmatch` vs `sup50`; `al_lc`, `al_entropy`, `al_bald`, `al_coreset` vs `random`; `al_cwl` vs `al_lc`; `st_cwl` vs `selftrain` (each at the final 50 % budget) | 3 | 27 |
| E1 external, ISIC 2019 | the 8 comparisons of F1, Delta macro-F1 on the ISIC 2019 non-HAM images | 4 | 32 |
| E2 external, PH2 | the 8 comparisons of F1, Delta melanoma AUC (melanoma vs nevus) on PH2 | 4 | 32 |

External predictions: the mean of the class probabilities of the 5 fold models of a condition. The
bootstrap for E1 is clustered by `lesion_id` where the ISIC 2019 metadata gives one and by image
otherwise; for E2 by image. The external families are a check of transfer: they are reported next to
F1 and never replace it.

## 7. Seed-noise floor and decision rule

For each backbone the `baseline` is trained again with 3 extra training seeds (seeds 1, 2, 3: other
initial head weights, other mini-batch order and augmentation draws; the same folds and validation
sets) on all 5 folds. For each extra seed the statistic of the comparison is computed as in sections
5 and 6 (internal: pooled out-of-fold macro-F1; E1: macro-F1 on ISIC 2019; E2: melanoma AUC on PH2).

Seed-noise floor of a backbone = 2 x the standard deviation (n - 1 in the denominator) of that
statistic over the 3 extra seeds. Families F1 and F2 use the internal floor of the backbone; E1 and
E2 use the floor computed on their own test set.

Decision rule: a gain counts only if the Holm-adjusted bootstrap p is below 0.05 AND the absolute
Delta macro-F1 (E2: Delta melanoma AUC) exceeds the seed-noise floor of that backbone. A loss counts
by the same rule. Every other result is reported as "no difference shown", with its interval. If the
seed runs of a backbone are missing, no gain or loss is counted for that backbone.

Results are stated per backbone ("gain for k of 4 backbones"). There is no pooled test across
backbones and no claim that one condition beats another condition unless that pair is in a family.

## 8. Sensitivity analyses (descriptive, no tests)

On `efficientnet_b0`, all folds: self-training threshold 0.80 and 0.95; synthetic top-up target 1000
and 2500 images per class. The validation tables of the hyper-parameter selection (section 3) are
reported in full.

## 9. Record of what was run

Every process writes its own configuration file (`config_<hostname>_<pid>_<timestamp>.json`) with the
git commit, the backbones, the label-budget backbones, the conditions, the folds and all settings.
The analysis reads all of them and reports any setting that differs between processes.

## 10. Deviations from the plan tagged `analysis-plan-v2`

Sections 1 to 9 are the text of the tag and are not edited. Each deviation is listed here, in its own
commit.

### Deviation 1 (2026-12-01): generator of the synthetic-image condition

What changes. The condition `diffusion` of section 4.1 (a class-conditional DDPM trained from scratch)
is replaced by `diffusion_sd`: Stable Diffusion 1.5 (Hugging Face
`stable-diffusion-v1-5/stable-diffusion-v1-5`) with a LoRA of rank 16 trained per fold on the training
images of that fold only, all 7 classes jointly, prompt "a dermoscopic image of <class name>", 512 px,
4000 steps, batch 4 with class-balanced batches; sampling with DPM-Solver++ (25 steps), guidance 3.0;
generated images resized to 224 px; every class topped up to 1500 training images, as before.
`diffusion_sd` takes the place of `diffusion` in the families F1, E1 and E2 of section 6 (their sizes
stay 8 conditions and 32 comparisons) and in the top-up sensitivity analysis of section 8. `diffusion`
stays in the code and is not part of the protocol.

Why. A diffusion model trained from scratch on the roughly 7,000 images of a training fold is a weak
generator, so a missing gain would say little about synthetic augmentation. This deviation was written
in the same pull request as the `diffusion_sd` code, before that code was run on the real data.

Unchanged. Section 1 applies: the LoRA sees no validation, test or external image, and the number of
synthetic images comes from the training fold. As for DINOv2 and PanDerm (section 2), we cannot check
whether the pre-training images of Stable Diffusion 1.5 include images of the three test sets.

Added, descriptive only (no test, no decision depends on it): per fold and class, FID and KID
(Inception, 2048 features) of the generated images against the training-fold images of the class, the
nearest-neighbour SSIM and LPIPS of every generated image to those training images, and the share of
generated images with nearest-neighbour SSIM above 0.9 (memorisation check).

---

## Amendment 1 (2026-12-01, before any real experiment was run)

Added after protocol v2 was merged and before any protocol-v2 experiment was run: no result of a real
run existed when this was written (only unit tests and the CPU smoke test on synthetic images). The
text above this line is unchanged and the tag `analysis-plan-v2` still points to it. Families F1, F2,
E1 and E2, their statistics, their sizes and the decision rule of section 7 are not changed by this
amendment. What it adds is reported next to them and never replaces them.

### A1.1 ISIC 2019: lesion identifier and site

- `lesion_id` is read from `ISIC_2019_Training_Metadata.csv`. The share of the non-HAM images that have
  one is reported. The bootstrap of E1 is clustered by lesion for these images and by image for the
  others, as section 6 says; every comparison table has a column `bootstrap_unit` (`lesion`, `image`
  or `lesion+image`) and the share of images with a lesion identifier.
- Every non-HAM image gets a site, BCN (BCN20000) or MSK. Rule 1, wherever a `lesion_id` exists: its
  prefix (`BCN_` is BCN, `MSK` followed by anything is MSK). Rule 2, for images without `lesion_id` or
  with another prefix: the image name (`_downsampled` in the name, or a number below ISIC_0024306, the first HAM10000 image, is
  MSK; a number above ISIC_0034320, the last HAM10000 image, is BCN). The loader prints how many images
  each rule placed, how often the two rules agree where both apply, and the images per site and class.
  An image that neither rule places is `unknown`: it stays in E1 and is in no per-site analysis.
- If a non-HAM image carries a HAM10000 `lesion_id`, the loader reports the number. Such images get the
  site `HAM`, stay in the set (the paragraph "Data" defines it by image), are in no per-site analysis and
  are named as a limitation.

### A1.2 Derm7pt as a third external test set

Derm7pt (Kawahara et al. 2019; 1,011 cases, one dermoscopic image per case is used) is an external
dermoscopic test set from a source other than the ISIC archive. It is never used for training, model
selection or tuning. A diagnosis is mapped to a HAM10000 class only where the mapping is not in doubt;
the other cases are dropped:

| Derm7pt diagnosis | HAM10000 class |
|---|---|
| basal cell carcinoma | `bcc` |
| blue nevus, clark nevus, combined nevus, congenital nevus, dermal nevus, recurrent nevus, reed or spitz nevus | `nv` (HAM10000 `nv` holds all variants of melanocytic nevi) |
| melanoma, melanoma (in situ), melanoma (less than 0.76 mm), melanoma (0.76 to 1.5 mm), melanoma (more than 1.5 mm) | `mel` |
| dermatofibroma | `df` |
| vascular lesion | `vasc` |
| seborrheic keratosis | `bkl` |
| melanoma metastasis | dropped (not a primary melanoma) |
| lentigo | dropped (solar lentigo would be `bkl`, lentigo simplex would not; the label does not say which) |
| melanosis, miscellaneous | dropped (no HAM10000 class) |

Derm7pt has no `akiec` case. On an external set (or a site) that lacks a class, macro-F1 is the mean
of the F1 values of the classes that have an image there; a prediction of the absent class is an error
for the true class. On ISIC 2019 as a whole all 7 classes are present, so E1 is computed as before.

| Family | Comparisons | Backbones | Size |
|---|---|---|---|
| E3 external, Derm7pt | the 8 comparisons of F1, Delta macro-F1 on the mapped Derm7pt images | 4 | 32 |

E3 uses the mean probabilities of the 5 fold models, a bootstrap by image (one image per case), Holm
within E3, and the seed-noise floor computed on Derm7pt, exactly as E1. It is a check of transfer like
E1 and E2. The limit of section 2 applies: we cannot check whether the pre-training images of DINOv2
or PanDerm include Derm7pt images. If Derm7pt cannot be obtained, E3 is reported as not run.

### A1.3 Prior-shift analysis (every external multi-class result: ISIC 2019, Derm7pt)

The class frequencies of the external sets differ from HAM10000. Every external macro-F1 is therefore
reported three ways:

- (a) raw: the probabilities as predicted (this is E1 and E3);
- (b) EM prior adaptation (Saerens, Latinne and Decaestecker 2002) on the unlabelled external images:
  starting from the source prior, q_ic proportional to p_ic x prior_c / source_c and
  prior_c = mean_i q_ic are iterated until no prior changes by more than 1e-8 (at most 10,000
  iterations; the number of iterations and whether the rule was met are reported); the adapted
  probabilities q are evaluated. No external label is used;
- (c) oracle: the same correction with the true class frequencies of the external images. It uses the
  labels, so it is an upper reference only: it is reported and never tested.

Fixed in advance: the source prior of a condition is the mean class probability of its pooled
out-of-fold predictions on HAM10000, not the label frequencies. Reason: conditions trained with
re-weighting, re-sampling or logit adjustment do not output posteriors under the training frequencies;
with this choice the adaptation leaves predictions on data without shift unchanged for every condition
(Alexandari et al. 2020). The probabilities are not re-calibrated before the adaptation. The priors
are estimated once per set (or site) from the ensemble probabilities and are held fixed in the
bootstrap, so the interval does not include the uncertainty of the prior estimate. The estimated, the
source and the true priors are reported. If runs or seed runs lack the predictions of an external set,
the analysis names the families with missing comparisons or without a floor; nothing is counted there.

The paired comparisons of E1 and E3 are run under (a) and under (b). PH2 (E2, melanoma AUC of two
classes) has no prior-shift analysis.

### A1.4 Per-site analysis (ISIC 2019: BCN, MSK)

Everything of A1.3 and the comparisons of E1 are repeated within each site, with macro-F1 over the
classes that have an image in the site and the priors of (b) and (c) estimated within the site.

### A1.5 Families, floors and standing of the added analyses

| Family | Set, site, probabilities | Size |
|---|---|---|
| E1-em | ISIC 2019, all sites, EM-adapted | 32 |
| E1-BCN, E1-MSK | ISIC 2019, one site, raw | 32 each |
| E1-BCN-em, E1-MSK-em | ISIC 2019, one site, EM-adapted | 32 each |
| E3-em | Derm7pt, EM-adapted | 32 |

Each is the 8 comparisons of F1 on 4 backbones, Holm-adjusted within the family. The seed-noise floor
of a family is 2 x the standard deviation of the baseline's statistic over the 3 extra seeds, computed
the same way as the family (same set, same site, same adjustment, each seed with its own source
prior). Every comparison table has a column `meaningful`: Holm-adjusted bootstrap p below 0.05 AND
absolute Delta above that floor (the rule of section 7).

These six families are sensitivity analyses of E1 and E3. They are reported in full and are used to
say whether a result of E1 or E3 holds after prior adaptation and in each site. They are not counted
as further gains or losses.

### A1.6 Two points of section 6 made explicit

- "Families ... do not shrink": if comparisons of a family are missing because runs are incomplete,
  the Holm adjustment still uses the full size of the family (the missing comparisons count as
  p = 1). With complete runs this changes nothing.
- All tables of the supplement are generated from the saved predictions and from the configuration
  records of all processes (section 9); the paired comparisons are written to
  `comparisons_internal.csv` (F1, F2) and `comparisons_external.csv` (E1, E2, E3 and the families of
  A1.5 and A1.7).

### A1.7 Label-budget comparisons on the external sets

The label-budget conditions predict the external sets like the full-label conditions do. Their
comparisons are tested there too, as families of their own:

| Family | Comparisons | Backbones | Size |
|---|---|---|---|
| EB1 external label-budget, ISIC 2019 | the 9 comparisons of F2, Delta macro-F1 on the ISIC 2019 non-HAM images | 3 | 27 |
| EB2 external label-budget, PH2 | the 9 comparisons of F2, Delta melanoma AUC (melanoma vs nevus) on PH2 | 3 | 27 |
| EB3 external label-budget, Derm7pt | the 9 comparisons of F2, Delta macro-F1 on the mapped Derm7pt images | 3 | 27 |

Each condition and each reference is the mean of the class probabilities of its 5 fold models at the
final 50 % budget. The bootstrap is that of the set (E1, E2, E3), Holm is applied within each family
at its fixed size, and the decision rule of section 7 applies. The seed-noise floor is the one of the
same set (the `baseline` with full labels over the 3 extra seeds), in the same way as F2 uses the
internal floor of F1: no label-budget condition is trained with extra seeds.

EB1, EB2 and EB3 are a check of transfer of F2, as E1, E2 and E3 are of F1: they are reported next to
F2 and never replace it.

Sensitivity families, as in A1.5 and with the same standing (reported in full, not counted as further
gains or losses), each the 9 comparisons of F2 on 3 backbones (27) with the floor of the same set,
site and adjustment:

| Family | Set, site, probabilities | Size |
|---|---|---|
| EB1-em | ISIC 2019, all sites, EM-adapted | 27 |
| EB1-BCN, EB1-MSK | ISIC 2019, one site, raw | 27 each |
| EB1-BCN-em, EB1-MSK-em | ISIC 2019, one site, EM-adapted | 27 each |
| EB3-em | Derm7pt, EM-adapted | 27 |

### A1.8 Conditions of the full-label families of this amendment

E3 and the families of A1.5 are "the 8 comparisons of F1". Where a deviation recorded in this file
replaces a condition of F1, they follow it. Deviation 1 (section 10, written with the code of that
condition on the day of this amendment and before any real experiment) puts `diffusion_sd` (Stable
Diffusion 1.5 with a LoRA trained on the training fold) in the place of `diffusion` in F1, E1 and E2.
The same holds for E3 and the families of A1.5: `diffusion_sd` is compared with `baseline` exactly as
the other 7 full-label conditions are, and every family keeps 8 conditions and 32 comparisons.
`diffusion`, like every condition outside the protocol, is described in the tables and never tested.

---

## Amendment 2 (2026-12-01, before any real experiment was run)

Added after Amendment 1 and before any protocol-v2 experiment was run: no result of a real run existed
when this was written (only unit tests and the CPU smoke test on synthetic images). The text above this
line is unchanged and the tag `analysis-plan-v2` still points to the text of sections 1 to 9. This
amendment changes the label-budget arm only: the budgets and conditions of section 4.2, the row F2 of
section 6 and the sizes of the label-budget families of A1.7. Families F1, E1, E2 and E3, the
sensitivity families of A1.5, the statistics, the seed-noise floors and the decision rule of section 7
are not changed by it.

### A2.1 Three label budgets, seven conditions at each

Section 4.2 had one budget (50 % of the images of the training fold) and ten conditions. The
label-budget arm is run at three budgets, 10 %, 25 % and 50 % of the images of the training fold, on
the same three backbones (`efficientnet_b0`, `dinov2_vitb14`, `panderm`), with seven conditions at each
budget:

| Name | Definition | Equal-budget reference |
|---|---|---|
| `sup` | supervised on the labelled subset of the budget | reference |
| `selftrain` | self-training as in section 4.2, starting from `sup` of the same budget | `sup` |
| `fixmatch_da` | FixMatch as in section 4.2 (threshold 0.95, mu = 2, lambda = 1, at most 50 epochs) with distribution alignment as in ReMixMatch (Berthelot et al. 2020), see A2.2 | `sup` |
| `random` | random queries | reference |
| `al_entropy`, `al_bald`, `al_coreset` | active learning as in section 4.2 (entropy; BALD with 10 Monte-Carlo dropout passes; core-set k-centre; 10 epochs per round) | `random` |

- Labelled subsets: whole lesions are drawn class by class from the training fold only, as in section
  4.2. The draw order is the same for every budget, so the subset of a smaller budget is part of the
  subset of a larger one. The other training images are treated as unlabelled; the validation set stays
  fully labelled.
- Active learning starts from half the budget, and not from less than 5 % of the training fold (5 %,
  12.5 % and 25 % for the three budgets), drawn in the same way, and reaches the budget in 6 query
  rounds of equal size. `random` and the three criteria start from the same subset and end with the same
  number of labelled images. A query is a single image, as in section 4.2.
- The run of a condition at a budget is named `<condition>_b<percent>` (`al_bald_b10`, `sup_b50`).
  `sup_b50` is the `sup50` of section 4.2.
- `st_cwl`, `fixmatch` (without distribution alignment), `al_lc` and `al_cwl` are no longer conditions of
  the protocol. They stay in the code and can be run; if they are run they are described in the tables
  and never tested.

### A2.2 Distribution alignment of `fixmatch_da`

As in ReMixMatch (Berthelot et al., ICLR 2020, section 3.1.2) and its published code: for every
weakly augmented unlabelled image the class probabilities q are replaced by Normalize(q x p(y) / p~(y))
before the confidence threshold of FixMatch is applied and the pseudo-label is taken.

- p~(y), the model's marginal on unlabelled data, is the mean of the model's predictions (the
  probabilities as predicted, before alignment) on the weakly augmented unlabelled images over the last
  128 batches. The 128 entries start uniform, and a batch is aligned with the mean of the batches before
  it; its own predictions enter the mean afterwards.
- p(y), the target, is the class frequencies of the labelled subset of the training fold at that budget.
  It is not uniform, and it uses no label of an unlabelled, validation or test image (section 1).
- Both terms of the ratio get 1e-6 added, as in the published code.

Two points differ from ReMixMatch because the method is FixMatch: the aligned probabilities are not
sharpened (FixMatch takes the arg-max class above the threshold), and p(y) is computed once from the
labelled subset instead of being estimated from the labelled batches seen so far (the estimate of the
published code converges to the same frequencies).

### A2.3 Families

Every comparison is made at one budget, against the reference of the same budget; nothing is compared
across budgets. F2 is one family over the three budgets, and so is each external label-budget family of
A1.7, which stays one family per external set (EB1 ISIC 2019, EB2 PH2, EB3 Derm7pt):

| Family | Comparisons | Budgets | Backbones | Size |
|---|---|---|---|---|
| F2 label-budget, internal | `selftrain`, `fixmatch_da` vs `sup`; `al_entropy`, `al_bald`, `al_coreset` vs `random` (each at the same budget) | 3 | 3 | 45 |
| EB1 external label-budget, ISIC 2019 | the 15 comparisons of F2 (5 at each budget), Delta macro-F1 on the ISIC 2019 non-HAM images | 3 | 3 | 45 |
| EB2 external label-budget, PH2 | the 15 comparisons of F2 (5 at each budget), Delta melanoma AUC (melanoma vs nevus) on PH2 | 3 | 3 | 45 |
| EB3 external label-budget, Derm7pt | the 15 comparisons of F2 (5 at each budget), Delta macro-F1 on the mapped Derm7pt images | 3 | 3 | 45 |

This replaces the row F2 of section 6 (9 comparisons, 27) and the sizes of A1.7 (27): the sensitivity
families of A1.7 (EB1-em, EB1-BCN, EB1-MSK, EB1-BCN-em, EB1-MSK-em, EB3-em) hold the same 15
comparisons on the 3 backbones (45 each). Holm is applied within each family at this fixed size (A1.6).

### A2.4 What stays as it was

The statistic of each family, the bootstrap, the decision rule of section 7 and the seed-noise floors
(the `baseline` with full labels over the 3 extra seeds; no label-budget condition is trained with extra
seeds); section 1 (every labelled and unlabelled subset lies inside the training fold); the standing of
EB1, EB2 and EB3 as a check of transfer of F2 and of their sensitivity families (A1.7). The
self-training threshold of the sensitivity analysis (section 8) is varied at the 50 % budget.

### A2.5 Reason

One budget cannot show whether the effect of a label-budget method depends on how many labels there
are; three budgets give that curve. On a class-imbalanced unlabelled set the confident pseudo-labels of
plain FixMatch follow the majority class, which distribution alignment is meant to correct.
