# Data-centric strategies for imbalanced skin lesion classification (HAM10000)

Code for the manuscript "Which data-centric strategies help imbalanced skin lesion classification? A leakage-controlled,
statistically tested benchmark with external validation". It reproduces every number, table and figure from the raw data.

This is **protocol v2**. What is run, what is compared with what, and when a difference counts was fixed in
[ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) (git tag `analysis-plan-v2`) before the code below was written. The defaults of
`config.py` are the protocol; `kaggle_run.py` and the shell scripts pass no protocol value.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                           # install the CUDA build of torch for your GPU first
```

Data (put each in its own folder; any sub-folder layout works):

| Dataset | Where to get it | Folder |
|---|---|---|
| HAM10000 | https://doi.org/10.7910/DVN/DBW86T (or Kaggle "skin-cancer-mnist-ham10000") | `data/HAM10000/` with `HAM10000_metadata.csv` + images |
| ISIC 2019 (external) | https://challenge.isic-archive.com/data/ → 2019 training images + ground truth (+ `ISIC_2019_Training_Metadata.csv`, used for lesion-clustered bootstrap) | `data/ISIC2019/` with `ISIC_2019_Training_GroundTruth.csv` + `ISIC_2019_Training_Input/` |
| PH2 (external) | https://www.fc.up.pt/addi/ph2%20database.html | `data/PH2/` with `PH2_dataset.txt` + `PH2 Dataset images/` |

Weights: EfficientNet-B0 and ConvNeXt-Tiny (torchvision) and DINOv2 ViT-B/14 (timm, from the Hugging Face hub) are
downloaded on first use. PanDerm is not: download `panderm_bb_data6_checkpoint-499.pth` (PanDerm_Base) from the table in
https://github.com/SiyuanYan1/PanDerm and put it in `weights/` (or pass `--set panderm_checkpoint=<path>`); see 3.1.

## 2. Run

```bash
# 0) once per GPU type: does full fine-tuning of PanDerm fit? (see 3.1)
python scripts/check_gpu_memory.py

# 1) hyper-parameter selection on fold 0, validation macro-F1 only -> results/lr_selection.json
python scripts/select_lr.py --data-dir data/HAM10000

# 2) main experiments (resumable: re-running skips finished runs); reads results/lr_selection.json
python run_experiments.py --data-dir data/HAM10000 --isic2019-dir data/ISIC2019 --ph2-dir data/PH2 --out-dir results/main

# 3) baseline with the 3 extra training seeds (seed-noise floor of the decision rule)
bash run_seed_noise.sh data/HAM10000 data/ISIC2019 data/PH2

# 4) sensitivity analysis on EfficientNet-B0 (Supplementary Table S5)
bash run_sensitivity.sh data/HAM10000

# 5) tables, statistics, figures (300 dpi), values.json and Supplementary_Material.docx
python analyze.py --results results/main --cache-dir cache --seed-noise results/seed_noise --sensitivity results/sens

# 6) fill the manuscript (and cover letter): writes *_FILLED.docx next to them
python fill_documents.py --values results/main/analysis/values.json \
    --docs Manuscript.docx Cover_Letter.docx --set CODE_URL=https://github.com/<user>/<repo> SUBMISSION_DATE="<date>"
```

**Several GPUs:** run one process per fold or per backbone (`CUDA_VISIBLE_DEVICES=k python run_experiments.py --folds k ...`),
all with the same `--out-dir`, after the image cache exists. Each process writes its own
`config_<hostname>_<pid>_<timestamp>.json` (git commit, models, budget models, strategies, folds, every setting, the selected
hyper-parameters); `analyze.py` reads all of them and reports any protocol setting that differs between processes.

**Size of protocol v2:** selection 4 backbones x 7 trainings on fold 0; full-label 4 backbones x 9 conditions x 5 folds
(`posthoc_la` trains nothing, `crt` trains one layer for 10 epochs); label-budget 3 backbones x 10 conditions x 5 folds;
seed noise 4 backbones x 3 seeds x 5 folds (baseline only); one diffusion model per fold. The time this takes has not been
measured for protocol v2: `python kaggle_run.py --stage test` prints images/s per backbone and the time per diffusion step
on the GPU at hand.

**Kaggle (GPU T4 x2):** `python kaggle_run.py --stage test`, then `--stage select`, `--stage full`, `--stage budget`,
`--stage seeds` (see the docstring; every stage is resumable with `--prev`).

## 3. Protocol

| Item | Setting |
|---|---|
| Splits | 5-fold CV, stratified and grouped by `lesion_id` (split seed 42); ~15 % lesion-grouped validation per training fold (early stopping and hyper-parameter selection only); every image tested once; splits saved in `results/main/splits/`; a leakage check stops the run if a lesion is in two of train / validation / test |
| Backbones | EfficientNet-B0 and ConvNeXt-Tiny (torchvision, ImageNet-1k), DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m` at 224 px), PanDerm_Base ViT-B/16 (public checkpoint, see 3.1); 224 x 224 input, ImageNet normalisation, dropout 0.2 before the 7-class output layer; full fine-tuning |
| Training | AdamW (weight decay 0.05 on all trained parameters), batch 16, mixed precision; linear warm-up over 1 epoch, then cosine decay to 0 at epoch 40; max 40 epochs, early stopping on validation macro-F1 (patience 8), best validation epoch kept; same initial weights for every condition of a backbone/fold |
| Selected on validation (fold 0, validation macro-F1 only; `scripts/select_lr.py`) | per backbone: learning rate in {1e-4, 3e-5, 1e-5} with the baseline; then focal γ in {1, 2} and LDAM largest margin in {0.3, 0.5} at the selected learning rate; ties go to the smaller value; the test fold is not predicted |
| Class statistics | every prior, class weight, margin and sampling weight comes from the training images of the fold only |
| Full-label conditions (4 backbones) | `baseline`; `cwl` class-weighted loss, w = N / (C n); `focal` (γ selected); `oversample` class-balanced sampling; `diffusion` class-conditional diffusion (DDPM 128 px, 40,000 steps, DDIM 50 steps, classifier-free guidance 2.0), top-up to 1500 images/class; `logit_adjusted_loss` (Menon et al., τ = 1); `ldam_drw` LDAM on a normalised output layer (scale 30, margin selected) with deferred re-weighting (effective number, β = 0.9999) from 60 % of the epochs, i.e. epoch 25, where the patience count also starts; `crt` frozen features of the trained baseline, output layer re-initialised and trained 10 epochs with class-balanced sampling (AdamW, lr 1e-3, network in inference mode); `posthoc_la` logit adjustment (τ = 1) of the saved baseline probabilities, no training |
| Label budgets | 50 % of the training fold labelled (whole lesions, drawn per class) for the semi-supervised conditions; active learning from 20 % to 50 % in 5 % steps (6 rounds) |
| Label-budget conditions (EfficientNet-B0, DINOv2 ViT-B/14, PanDerm) | `sup50` supervised 50 %; `selftrain` self-training (θ = 0.90, ≤ 5 iterations of 10 epochs); `st_cwl` self-training + CWL; `fixmatch` FixMatch (τ = 0.95, μ = 2, λ = 1, ≤ 50 epochs); `random` sampling and AL `al_lc` least confidence, `al_entropy` entropy, `al_bald` BALD (10 MC-dropout samples), `al_coreset` core-set k-centre, `al_cwl` least confidence + CWL; 10 epochs per round |
| External tests | ISIC 2019 non-HAM images (7 HAM classes, SCC/UNK excluded); PH2 melanoma vs nevus; never used for training, selection or tuning |
| Metrics | primary: macro-F1 on pooled out-of-fold predictions; secondary: accuracy, balanced accuracy, MCC, macro AUC, per-class F1, melanoma AUC / sensitivity at 80 % specificity / specificity at 90 % sensitivity, ECE, Brier |
| Statistics | paired bootstrap (2000 resamples, clustered by lesion) for Δ macro-F1: 95 % CI and two-sided p; exact McNemar as secondary; Holm within four fixed families: F1 full-label, each of the 8 conditions vs `baseline` (4 backbones, 32 comparisons); F2 label-budget vs the equal-budget reference (`selftrain`, `st_cwl`, `fixmatch` vs `sup50`; the four AL criteria vs `random`; `al_cwl` vs `al_lc`; `st_cwl` vs `selftrain`; 3 backbones, 27); E1 ISIC 2019 (the 8 comparisons of F1, Δ macro-F1, ensemble of the 5 fold models; 32); E2 PH2 (the same, Δ melanoma AUC; 32) |
| Seed-noise floor and decision rule | per backbone, the baseline is retrained with 3 extra training seeds on all 5 folds (same splits); floor = 2 × SD of its pooled macro-F1 (E1, E2: of the statistic on that external set). A gain (or loss) counts only if the Holm-adjusted bootstrap p < 0.05 AND \|Δ\| exceeds the floor; without the seed runs nothing counts |
| Sensitivity (descriptive) | EfficientNet-B0: self-training threshold 0.80 / 0.95; synthetic top-up 1000 / 2500 per class |
| Not part of protocol v2 (code kept) | backbones `cnn`, `resnet50`, `inceptionv3`, `mobilenetv2`, `vit_b16`; conditions `dcgan` and `balanced_softmax` (the same loss as `logit_adjusted_loss` at τ = 1) |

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

## 4. Tests

```bash
python -m pytest tests            # unit tests, CPU, no downloads (a few minutes)
bash tests/smoke.sh               # whole pipeline on synthetic images, CPU, about 45 minutes (numbers meaningless)
```

Unit tests: every loss against a hand-computed example; class priors and weights from the training fold only; the leakage
check; cRT leaves the backbone unchanged; the dropout before every head; the PanDerm checkpoint mapping; one configuration
file per process; Holm, the seed-noise floor and the decision rule.

## 5. Files

`config.py` settings (protocol v2 defaults) · `data.py` data, folds, augmentation, leakage check · `external.py` ISIC 2019 /
PH2 · `models.py` architectures · `losses.py` class statistics and losses · `train.py` training, MC dropout, features ·
`diffusion.py` diffusion model · `gan.py` DCGAN (not in v2) · `quality.py` FID/KID/SSIM · `fixmatch.py` FixMatch ·
`strategies.py` all conditions · `runinfo.py` per-process configuration records, selected hyper-parameters ·
`run_experiments.py` runner · `scripts/select_lr.py` hyper-parameter selection · `scripts/check_gpu_memory.py` GPU memory
check · `run_seed_noise.sh` extra seeds · `run_sensitivity.sh` sensitivity · `analyze.py` tables/stats/figures ·
`supplement.py` supplementary file · `fill_documents.py` fills the Word files · `kaggle_run.py` Kaggle launcher.

## 6. Licence

The code is released under the MIT License (see [LICENSE](LICENSE)). The data sets and the pretrained weights keep their
own licences.
