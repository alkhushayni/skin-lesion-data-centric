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
