# Data-centric strategies for imbalanced skin lesion classification (HAM10000)

Code for the manuscript "Which data-centric strategies help imbalanced skin lesion classification? A leakage-controlled,
statistically tested benchmark with external validation". It reproduces every number, table and figure from the raw data.

This is **protocol v2**. What is run, what is compared with what, and when a difference counts was fixed in
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) (git tag `analysis-plan-v2`) before the code below was written. The defaults of
`config.py` are the protocol; `kaggle_run.py` and the shell scripts pass no protocol value. Amendment 1 of the plan
(2026-12-01, before any real experiment was run) adds Derm7pt, the label-budget comparisons on the external sets, the
prior-shift analysis and the per-site analysis of the external sets; it changes nothing above it. Amendment 2
(2026-12-01, also before any real experiment was run) changes the label-budget arm: three budgets, seven conditions at
each, FixMatch with distribution alignment (see 3.3). One deviation is recorded in section 10 of the plan:
`diffusion_sd` replaces `diffusion`.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # install the CUDA build of torch for your GPU first
```

Data (put each in its own folder; any sub-folder layout works):

| Dataset | Where to get it | Folder |
|---|---|---|
| HAM10000 | https://doi.org/10.7910/DVN/DBW86T (or Kaggle "skin-cancer-mnist-ham10000") | `data/HAM10000/` with `HAM10000_metadata.csv` + images |
| ISIC 2019 (external) | https://challenge.isic-archive.com/data/ → 2019 training images + ground truth + `ISIC_2019_Training_Metadata.csv` (its `lesion_id` gives the bootstrap cluster and, with the image name, the site BCN / MSK) | `data/ISIC2019/` with `ISIC_2019_Training_GroundTruth.csv` + `ISIC_2019_Training_Metadata.csv` + `ISIC_2019_Training_Input/` |
| PH2 (external) | https://www.fc.up.pt/addi/ph2%20database.html | `data/PH2/` with `PH2_dataset.txt` + `PH2 Dataset images/` |
| Derm7pt (external, Amendment 1) | https://derm.cs.sfu.ca (request form); a copy with the `release_v0` layout is on Kaggle as `menakamohanakumar/derm7pt` (third-party upload, licence not stated) | `data/Derm7pt/` with `release_v0/meta/meta.csv` + `release_v0/images/`; pass it with `--derm7pt-dir` (without the option the environment variable `DERM7PT_DIR` is used) |

Weights: EfficientNet-B0 and ConvNeXt-Tiny (torchvision) and DINOv2 ViT-B/14 (timm, from the Hugging Face hub) are
downloaded on first use. PanDerm is not: download `panderm_bb_data6_checkpoint-499.pth` (PanDerm_Base) from the table in
https://github.com/SiyuanYan1/PanDerm and put it in `weights/` (or pass `--set panderm_checkpoint=<path>`); see 3.1.
Stable Diffusion 1.5 (condition `diffusion_sd`, see 3.2) is downloaded from the Hugging Face hub on first use (about 2 GB
of half-precision files). No model weights are part of this repository.

## 2. Run

```bash
# 0) once per GPU type: does full fine-tuning of PanDerm fit? (see 3.1)
python scripts/check_gpu_memory.py

# 1) hyper-parameter selection on fold 0, validation macro-F1 only -> results/lr_selection.json
python scripts/select_lr.py --data-dir data/HAM10000

# 1b) optional: LoRA and synthetic images of diffusion_sd for all folds, ahead of step 2 (resumable; step 2 does
#     this itself for a fold whose images are missing)
python diffusion_sd.py --data-dir data/HAM10000

# 2) main experiments (resumable: re-running skips finished runs); reads results/lr_selection.json
#    --derm7pt-dir: third external set (without it DERM7PT_DIR is used; neither = Derm7pt is not evaluated)
python run_experiments.py --data-dir data/HAM10000 --isic2019-dir data/ISIC2019 --ph2-dir data/PH2 \
    --derm7pt-dir data/Derm7pt --out-dir results/main

# 3) baseline with the 3 extra training seeds (seed-noise floor of the decision rule)
bash run_seed_noise.sh data/HAM10000 data/ISIC2019 data/PH2 data/Derm7pt

# 4) sensitivity analysis on EfficientNet-B0 (Supplementary Table S5)
bash run_sensitivity.sh data/HAM10000

# 5) tables, statistics, figures (300 dpi), values.json and Supplementary_Material.docx
python analyze.py --results results/main --cache-dir cache --seed-noise results/seed_noise --sensitivity results/sens
python supplement.py --results results/main               # optional: the supplement again, from the files of step 5

# 6) fill the manuscript (and cover letter): writes *_FILLED.docx next to them
python fill_documents.py --values results/main/analysis/values.json \
    --docs Manuscript.docx Cover_Letter.docx --set CODE_URL=https://github.com/<user>/<repo> SUBMISSION_DATE="<date>"
```

**Several GPUs:** run one process per fold or per backbone (`CUDA_VISIBLE_DEVICES=k python run_experiments.py --folds k ...`),
all with the same `--out-dir`, after the image cache exists. Each process writes its own
`config_<hostname>_<pid>_<timestamp>.json` (git commit, models, budget models, strategies, label budgets, folds, every
setting, the selected hyper-parameters); `analyze.py` reads all of them and reports any protocol setting that differs
between processes. The label budgets can be split too (`--label-budget 0.10` in one process, `--label-budget 0.25 0.50`
in another).

**Result files:** `results/main/fold<k>/<backbone>/<run>.npz` (test, validation and external probabilities) and `.json`
(metrics, history, details). `<run>` is the condition for a full-label run (`baseline.npz`) and
`<condition>_b<percent>` for a label-budget run (`al_bald_b10.npz` is `al_bald` at the 10 % budget). The analysis takes
the budget from this name; a label-budget file without it (written before the budgets existed) is named in a warning
and left out.

**What step 5 writes** (`results/main/analysis/`): every table of the manuscript and the supplement is one of these files.

| File | Content |
|---|---|
| `comparisons_internal.csv` | families F1 and F2: Δ macro-F1 on the pooled out-of-fold predictions, 95 % CI, bootstrap p and exact McNemar p (raw and Holm), `bootstrap_unit`, seed-noise `floor`, `meaningful`; `label_budget` gives the budget of a label-budget comparison (the condition and its reference are runs of that budget) |
| `comparisons_external.csv` | on the 5-fold-ensemble mean probabilities: families E1 (ISIC 2019), E2 (PH2), E3 (Derm7pt) with the 8 full-label comparisons, families EB1 (ISIC 2019), EB2 (PH2), EB3 (Derm7pt) with the 15 label-budget comparisons (5 at each budget) on the same sets, and for the multi-class sets the same comparisons per site (`E1-BCN`, `EB1-MSK`, ...) and after EM prior adaptation (`-em`); same columns, `regime` says full or budget |
| `external_prior_shift.csv`, `external_priors.csv` | macro-F1 of every condition on ISIC 2019 (all, BCN, MSK) and Derm7pt with the probabilities as predicted, EM-adapted and with oracle priors; the source, estimated and true priors |
| `external_sets.csv` | images per external set, site and class; bootstrap clusters; images with a `lesion_id` |
| `seed_noise.csv` | the baseline statistic of each extra seed and the floor, per backbone and analysis |
| `process_configs.csv` | every process record, one block per process (Supplementary Table S6) |
| `per_run_metrics.csv`, `summary.csv`, `per_class_f1.csv`, `external_metrics.csv`, `sensitivity.csv`, `hyperparameter_selection.csv` | descriptive tables |
| `values.json`, `fig_*.png`, `Supplementary_Material.docx` | numbers and sentences for `fill_documents.py`, figures, the supplement (built by `supplement.py` from the files above only) |

**Size of protocol v2** (a run = one result file: one backbone, one condition, one fold, and for a label-budget
condition one budget):

| Part | Runs | Count |
|---|---|---|
| Full-label | 4 backbones x 9 conditions x 5 folds | 180 |
| Label-budget | 3 backbones x 7 conditions x 3 budgets x 5 folds | 315 |
| Seed noise | 4 backbones x 3 extra seeds x 5 folds (`baseline` only) | 60 |
| **Total** | full-label + label-budget + seed noise | **555** |

Not in this total: the hyper-parameter selection (4 backbones x 7 trainings on fold 0, validation only, no result
file) and the sensitivity runs on EfficientNet-B0 (2 thresholds x 2 conditions x 5 folds at the 50 % budget, and 2
top-up targets x 5 folds: 30 runs). A run is not always one training: `posthoc_la` trains nothing, `crt` trains one layer
for 10 epochs, an active-learning run trains once per query round (6 rounds of at most 10 epochs, after one starting
model per backbone, fold and budget that `random` and the three criteria share), `selftrain` continues the `sup` model
of its budget for at most 5 iterations of 10 epochs. For `diffusion_sd`: one LoRA per fold (4,000 steps) and about 6,750
synthetic images per fold. The time this takes has not been measured for protocol v2: `python kaggle_run.py --stage
test` prints images/s per backbone and, for `diffusion_sd`, the LoRA training steps/s, the sampling images/s and the hours
they imply per fold and for all 5 folds on the GPU at hand (see 3.2 for the estimate made without a GPU).

**Kaggle (GPU T4 x2):** `python kaggle_run.py --stage test`, then `--stage select`, `--stage generate` (repeat until every
fold reports "ready"), `--stage full`, `--stage budget`, `--stage seeds` (see the docstring; every stage is resumable with
`--prev`). **`kaggle_run.py` has not been updated for the three label budgets yet:** its `--stage budget` still lists the
conditions of the single 50 % budget (`sup50`, ...), which `run_experiments.py` no longer accepts, so that stage stops at
once; it also does not pass a Derm7pt folder. The other stages are unchanged.

## 3. Protocol

| Item | Setting |
|---|---|
| Splits | 5-fold CV, stratified and grouped by `lesion_id` (split seed 42); ~15 % lesion-grouped validation per training fold (early stopping and hyper-parameter selection only); every image tested once; splits saved in `results/main/splits/`; a leakage check stops the run if a lesion is in two of train / validation / test |
| Backbones | EfficientNet-B0 and ConvNeXt-Tiny (torchvision, ImageNet-1k), DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m` at 224 px), PanDerm_Base ViT-B/16 (public checkpoint, see 3.1); 224 x 224 input, ImageNet normalisation, dropout 0.2 before the 7-class output layer; full fine-tuning |
| Training | AdamW (weight decay 0.05 on all trained parameters), batch 16, mixed precision; linear warm-up over 1 epoch, then cosine decay to 0 at epoch 40; max 40 epochs, early stopping on validation macro-F1 (patience 8), best validation epoch kept; same initial weights for every condition of a backbone/fold |
| Selected on validation (fold 0, validation macro-F1 only; `scripts/select_lr.py`) | per backbone: learning rate in {1e-4, 3e-5, 1e-5} with the baseline; then focal γ in {1, 2} and LDAM largest margin in {0.3, 0.5} at the selected learning rate; ties go to the smaller value; the test fold is not predicted |
| Class statistics | every prior, class weight, margin and sampling weight comes from the training images of the fold only |
| Full-label conditions (4 backbones) | `baseline`; `cwl` class-weighted loss, w = N / (C n); `focal` (γ selected); `oversample` class-balanced sampling; `diffusion_sd` synthetic minority images from Stable Diffusion 1.5 with a LoRA trained on the training fold (LoRA rank 16, 512 px, 4,000 steps, LoRA batch 4, all 7 classes jointly, prompt "a dermoscopic image of <class name>"; DPM-Solver++ 25 steps, guidance 3; images resized to 224 px), top-up to 1500 images/class, see 3.2; `logit_adjusted_loss` (Menon et al., τ = 1); `ldam_drw` LDAM on a normalised output layer (scale 30, margin selected) with deferred re-weighting (effective number, β = 0.9999) from 60 % of the epochs, i.e. epoch 25, where the patience count also starts; `crt` frozen features of the trained baseline, output layer re-initialised and trained 10 epochs with class-balanced sampling (AdamW, lr 1e-3, network in inference mode); `posthoc_la` logit adjustment (τ = 1) of the saved baseline probabilities, no training |
| Synthetic-image checks (descriptive) | per fold and class, generated images against the training-fold images of the same class: FID and KID (Inception, 2048 features); memorisation: nearest-neighbour SSIM and nearest-neighbour LPIPS (AlexNet), and the share of generated images with nearest-neighbour SSIM > 0.9; written to `<cache-dir>/diffusion_sd_fold<k>/quality.json` |
| Label budgets (3.3) | three budgets: 10 %, 25 % and 50 % of the images of the training fold are labelled; the labelled subset is drawn as whole lesions, class by class, from the training fold only, and the subset of a smaller budget is part of that of a larger one; the other training images are unlabelled, the validation set stays labelled; active learning goes from half the budget (at least 5 % of the training fold) to the budget in 6 equal rounds |
| Label-budget conditions, at each budget (the backbones of `budget_models` in `config.py`: EfficientNet-B0, DINOv2 ViT-B/14, PanDerm) | `sup` supervised on the labelled subset (reference of the semi-supervised conditions); `selftrain` self-training from `sup` (θ = 0.90, ≤ 5 iterations of 10 epochs); `fixmatch_da` FixMatch (τ = 0.95, μ = 2, λ = 1, ≤ 50 epochs) with distribution alignment as in ReMixMatch (target: class frequencies of the labelled subset; model: mean prediction on unlabelled images over the last 128 batches); `random` sampling (reference of active learning) and AL `al_entropy` entropy, `al_bald` BALD (10 MC-dropout samples), `al_coreset` core-set k-centre; 10 epochs per round; `random` and the criteria start from the same subset and end with the same number of labels |
| External tests | ISIC 2019 non-HAM images (7 HAM classes, SCC/UNK excluded); PH2 melanoma vs nevus; never used for training, selection or tuning |
| External tests, Amendment 1 | Derm7pt (third set, E3): diagnoses mapped to a HAM class only where the mapping is not in doubt (BCC → `bcc`; the 7 nevus types → `nv`; melanoma incl. in situ → `mel`; dermatofibroma → `df`; vascular lesion → `vasc`; seborrheic keratosis → `bkl`; melanoma metastasis, lentigo, melanosis and miscellaneous dropped; no `akiec`), macro-F1 over the classes a set holds. ISIC 2019 site (BCN / MSK) from the `lesion_id` prefix, else from the image name. Prior shift for ISIC 2019 and Derm7pt: macro-F1 as predicted, after EM prior adaptation on the unlabelled external images (Saerens et al. 2002; source prior = mean out-of-fold probability of the condition) and with oracle priors; paired comparisons as predicted and EM-adapted; all of it also per site. These added families are sensitivity analyses and are not counted as further gains or losses. Label-budget comparisons on the external sets: EB1 (ISIC 2019, Δ macro-F1), EB2 (PH2, Δ melanoma AUC), EB3 (Derm7pt, Δ macro-F1): one family per external set, each the 15 comparisons of F2 (5 at each of the 3 budgets) on the 3 label-budget backbones (45), with the seed-noise floor of the set; a check of transfer of F2, with the same per-site and EM-adapted sensitivity families. In every full-label family the synthetic-image condition is `diffusion_sd` (it takes the place of `diffusion`, which is described and not tested); `stats.py` makes this replacement itself |
| Metrics | primary: macro-F1 on pooled out-of-fold predictions; secondary: accuracy, balanced accuracy, MCC, macro AUC, per-class F1, melanoma AUC / sensitivity at 80 % specificity / specificity at 90 % sensitivity, ECE, Brier |
| Statistics (`stats.py`) | paired bootstrap (2000 resamples, clustered by lesion wherever a `lesion_id` exists, by image otherwise; the column `bootstrap_unit` says which) for Δ macro-F1: 95 % CI and two-sided p; exact McNemar as secondary; Holm within four fixed families: F1 full-label, each of the 8 conditions vs `baseline` (4 backbones, 32 comparisons); F2 label-budget, one family over the three budgets: at each budget `selftrain` and `fixmatch_da` vs `sup` and the three AL criteria vs `random`, always the reference of the same budget and never across budgets (5 comparisons x 3 budgets x 3 backbones, 45); E1 ISIC 2019 (the 8 comparisons of F1, Δ macro-F1, ensemble of the 5 fold models; 32); E2 PH2 (the same, Δ melanoma AUC; 32) |
| Seed-noise floor and decision rule | per backbone, the baseline is retrained with 3 extra training seeds on all 5 folds (same splits); floor = 2 × SD of its pooled macro-F1 (E1, E2: of the statistic on that external set). A gain (or loss) counts only if the Holm-adjusted bootstrap p < 0.05 AND \|Δ\| exceeds the floor; without the seed runs nothing counts |
| Sensitivity (descriptive) | EfficientNet-B0: self-training threshold 0.80 / 0.95 (at the 50 % budget); synthetic top-up 1000 / 2500 per class |
| Not part of protocol v2 (code kept) | backbones `cnn`, `resnet50`, `inceptionv3`, `mobilenetv2`, `vit_b16`; conditions `dcgan`, `balanced_softmax` (the same loss as `logit_adjusted_loss` at τ = 1) and `diffusion` (class-conditional DDPM 128 px trained from scratch, 40,000 steps, DDIM 50 steps, classifier-free guidance 2; replaced by `diffusion_sd`, ANALYSIS_PLAN.md section 10); label-budget conditions `fixmatch` (FixMatch without distribution alignment), `st_cwl` (self-training + CWL), `al_lc` (least confidence) and `al_cwl` (least confidence + CWL): they can be run with `--strategies` at any budget, are described in the tables and never tested (Amendment 2) |

### 3.1 PanDerm

- **Checkpoint.** github.com/SiyuanYan1/PanDerm lists (checked 2026-12-01) PanDerm (ViT-L/16) and PanDerm_Base (ViT-B/16) on
  Google Drive, and DermLIP_PanDerm (an image-text model) on Hugging Face. The protocol uses the smallest PanDerm
  checkpoint, **PanDerm_Base** (`panderm_bb_data6_checkpoint-499.pth`).
- **Licence.** PanDerm's weights and code are CC-BY-NC-ND 4.0 (non-commercial research). The weights are not part of this
  repository, and no PanDerm source file is copied: `models.py` builds the same architecture (BEiT/CAE-style ViT-B/16)
  with timm and maps the checkpoint as the published fine-tuning script does (encoder weights only; mean pooling, the
  encoder's final norm becomes the norm after pooling; layer scale 0.1; fixed sine-cosine positions; per-block relative
  position bias starting at zero). Training itself is the unified recipe of the table above, not PanDerm's own
  fine-tuning recipe.
- **Not yet verified against the real file.** The checkpoint was not downloaded while this code was written. The loader is
  tested against a checkpoint in the layout of the PanDerm code and against the tensor names of its model definition. It
  stops with an error if any encoder tensor is missing from the file, so a wrong file cannot become a silently random
  backbone. On the first real run, read the line `PanDerm: <n> tensors loaded ...` that it prints.
- **Memory (16 GB T4).** The default is full fine-tuning at batch 16 with mixed precision and gradient checkpointing. This
  has not been measured on a T4 yet. Run `python scripts/check_gpu_memory.py` on the training GPU before anything else: if
  the peak is above 15 GB (or out of memory), train only the last 4 transformer blocks, the final norm and the head by
  adding `--set panderm_trainable_blocks=4` to every command (`--panderm-blocks 4` for `kaggle_run.py`). The choice
  follows the memory check only (ANALYSIS_PLAN.md section 2), is written to every `config_*.json`, and must be stated in
  the manuscript if it is used.

### 3.2 Stable Diffusion + LoRA (`diffusion_sd`)

- **What it does.** Per fold, `diffusion_sd.py` fine-tunes Stable Diffusion 1.5 with a LoRA (rank 16, attention layers of
  the U-Net) on the training images of the fold, all 7 classes jointly, and then generates the images each minority class
  lacks to reach 1500 training images. Training reads the original image files resized to 512 x 512 (the whole image, as
  in the 224 px cache); generated images are resized to 224 px. All settings are in `SDConfig` in `diffusion_sd.py`
  (`--sd-set key=value` changes one; the values used are written to every `config_*.json`), not in `config.py`.
- **Choices not fixed by the analysis plan** (defaults of `SDConfig`): batches are class-balanced (`class_balanced`), so
  the small classes are seen as often as `nv`; 10 % of the prompts are empty (needed for guidance); learning rate 1e-4
  after 100 warm-up steps; horizontal and vertical flips; the safety checker of the pipeline is not loaded (it blanks
  images it takes for nudity).
- **Leakage.** One function (`training_fold_images`) chooses the images the LoRA sees and stops the run if one of them
  is a validation or test image or shares a lesion with one; the list is saved (`lora/train_images.json`). The cache of a
  fold carries a fingerprint of its training images and settings, and a cache made for other training images is refused
  instead of reused. The external test sets never reach this module. Synthetic images are added to the training set only.
  Not checkable: whether the pre-training images of Stable Diffusion 1.5 (LAION) include images of the test sets.
- **Resumable.** `<cache-dir>/diffusion_sd_fold<k>/` holds the LoRA (`lora/`, with a checkpoint while training is
  unfinished), the samples (`samples/<class>/`, 32 images per file) and `quality.json`. An interrupted run continues from
  the checkpoint and generates only the missing images; with `--deadline-hours` it stops cleanly and the condition is
  postponed to the next run. Image *j* of a class always starts from the same noise, so the images do not depend on the
  interruptions, and the sensitivity runs (top-up 1000 / 2500) reuse the stored images.
- **Model and licence.** `stable-diffusion-v1-5/stable-diffusion-v1-5` on the Hugging Face hub (the mirror of the removed
  `runwayml/stable-diffusion-v1-5`), pinned to one commit; CreativeML OpenRAIL-M licence. Neither the base weights nor the
  LoRA weights nor the samples are part of this repository (`cache/` and `*.safetensors` are ignored by git).
- **Compute (estimated, not measured).** This code was written on a PC without a GPU; only the tiny test pipeline was
  run. From commonly reported speeds of Stable Diffusion 1.5 on a 16 GB T4 we expect roughly 3 to 4 h for the 4,000 LoRA
  steps and 8 to 10 h for the about 6,750 images of a fold (25 steps with guidance), i.e. about 11 to 14 T4-hours per
  fold and 55 to 70 for the 5 folds (half of that in elapsed time on two T4s), plus the quality checks. The sensitivity
  run with top-up 2500 needs about 6,000 more images per fold. `python kaggle_run.py --stage test` measures both speeds
  and the peak memory and prints the hours per fold; use those numbers, not this estimate.

### 3.3 Label budgets

- **What is run.** Every label-budget condition is run at each budget of `label_budget` in `config.py` (0.10, 0.25,
  0.50), on the backbones of `budget_models` in `config.py`. `--label-budget` and `--budget-models` choose a part of
  them for one process. The runner and the analysis take both lists from `config.py` and name no backbone or budget
  themselves (`kaggle_run.py`, which is not updated yet, still carries its own lists).
- **Labelled subsets.** For each fold and budget, `data.py` draws whole lesions class by class from the training fold
  until the class has the budget's share of its images (at least one lesion per class). The lesions of a class are
  taken in one fixed order, so the 10 % subset is part of the 25 % subset, which is part of the 50 % subset. The rest of
  the training fold is the unlabelled set. Validation and test images are never in either; the leakage check of the
  run covers every budget subset, and the subsets are saved with the splits (`b10_labelled`, `b25_al_pool`, ...).
- **Active learning.** It starts from a subset of half the budget (5 %, 12.5 %, 25 % of the training fold; never less
  than 5 %), drawn in the same way, and adds the same number of images in each of 6 rounds until round(budget x
  training images) are labelled. `random` and every criterion share the starting subset and its model, so they hold
  the same number of labels after every round. A query is a single image: after the first round the labelled set of an
  active-learning run can hold some images of a lesion and not the others.
- **Counts.** `sup` and the semi-supervised conditions use the labelled subset of the budget (whole lesions, so a few
  images more than the budget); active learning and `random` end at exactly round(budget x training images). They are
  compared with their own reference only (`sup`, or `random`), never with each other.
- **Comparisons.** At each budget: `selftrain` and `fixmatch_da` against `sup`, and `al_entropy`, `al_bald`,
  `al_coreset` against `random`, always of the same budget. Family F2 is these 5 comparisons at the 3 budgets on the 3
  backbones (45), Holm-adjusted together. On the external sets the same 15 comparisons per backbone form one family
  per set: EB1 is ISIC 2019, EB2 is PH2, EB3 is Derm7pt (45 each). The three budgets are not three families.
- **Names.** In every table and file the run name (`sup_b10`, `fixmatch_da_b25`, `al_bald_b50`) is the "strategy";
  `values.json` uses the key of the condition followed by `_B<percent>` (`CMP_ALB_B10vsRND_B10_EFF`,
  `AL_ROUNDS_B25`, `TXT_FAM_SEMI_B50`).

## 4. Tests

```bash
python -m pytest tests            # unit tests, CPU, no downloads (a few minutes)
bash tests/smoke.sh               # whole pipeline on synthetic images, CPU, about an hour (numbers meaningless)
bash tests/smoke_sd.sh            # diffusion_sd with a tiny random pipeline, CPU, a few minutes (images are noise)
```

Unit tests: every loss against a hand-computed example; class priors and weights from the training fold only; the leakage
check; cRT leaves the backbone unchanged; the dropout before every head; the PanDerm checkpoint mapping; one configuration
file per process; Holm, the seed-noise floor and the decision rule; for `diffusion_sd` (on a tiny random pipeline with the
classes of the real one): the LoRA trainer receives and opens training-fold images only, sampling skips images that are
stored, synthetic images enter the training set only, training continues from its checkpoint with the same result, the
memorisation checks find copied images; the Holm families against the text of
ANALYSIS_PLAN.md and the pre-registered text against its tag; the clustered bootstrap (wider intervals than by image on
clustered data); EM prior adaptation (recovers known priors); lesion_id, site and the Derm7pt mapping of `external.py`;
Supplementary Table S6 from all process records; the whole analysis on a small made-up results folder that holds
`diffusion_sd` and label-budget results at the three budgets (`tests/test_analyze_end_to_end.py`); for the label
budgets (`tests/test_label_budget.py`): the labelled subsets hold whole lesions of the training fold only and are
nested, no validation or test image enters a labelled or unlabelled pool of any condition, active learning and random
sampling hold the same number of labels after every round, distribution alignment against a hand-computed example,
the budget in the run names and its reading by the analysis, each comparison against the reference of its own budget.
The smoke test runs the label-budget conditions at the three budgets and ends with
`tests/check_smoke_outputs.py`, which checks the families, sites, floors and tables of the analysis files; because
`diffusion_sd` is not trained in this smoke test, `tests/standin_diffusion_sd.py` copies the results of `diffusion` under
that name before the analysis.

## 5. Files

`config.py` settings (protocol v2 defaults) · `data.py` data, folds, augmentation, leakage check · `external.py` ISIC 2019
(lesion_id, site) / PH2 / Derm7pt · `models.py` architectures · `losses.py` class statistics and losses · `train.py` training, MC dropout, features ·
`diffusion_sd.py` Stable Diffusion + LoRA (settings in `SDConfig`) · `diffusion.py` DDPM from scratch (not in v2) ·
`gan.py` DCGAN (not in v2) · `quality.py` FID/KID, nearest-neighbour SSIM/LPIPS · `fixmatch.py` FixMatch, distribution alignment ·
`strategies.py` all conditions · `runinfo.py` per-process configuration records, selected hyper-parameters ·
`run_experiments.py` runner · `scripts/select_lr.py` hyper-parameter selection · `scripts/check_gpu_memory.py` GPU memory
check · `run_seed_noise.sh` extra seeds · `run_sensitivity.sh` sensitivity · `stats.py` paired comparisons, bootstrap, Holm,
decision rule, prior shift · `analyze.py` tables/figures from the saved predictions ·
`supplement.py` supplementary file from the analysis files · `fill_documents.py` fills the Word files · `kaggle_run.py` Kaggle launcher.

## 6. Licence

The code is released under the MIT License (see [LICENSE](LICENSE)). The data sets and the pretrained weights keep their
own licences.
