"""Experiment configuration: the defaults ARE protocol v2 (ANALYSIS_PLAN.md, README section 3).

config.py is the only place a protocol setting lives. kaggle_run.py and the shell scripts pass no
protocol overrides. Change a value only through the command line of run_experiments.py
(--set key=value); every process writes the settings it actually used to
<out-dir>/config_<hostname>_<pid>_<timestamp>.json.
"""
from dataclasses import dataclass, field, asdict
from typing import List

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]   # HAM10000 'dx' codes, fixed order

# Every architecture the code can build. The order is fixed (the position enters the model seed):
# new names are appended, never inserted.
MODELS = ["cnn", "resnet50", "inceptionv3", "mobilenetv2", "efficientnet_b0", "vit_b16",
          "convnext_tiny", "dinov2_vitb14", "panderm"]
DEFAULT_MODELS = ["efficientnet_b0", "convnext_tiny", "dinov2_vitb14", "panderm"]          # protocol v2
DEFAULT_BUDGET_MODELS = ["efficientnet_b0", "dinov2_vitb14", "panderm"]                    # protocol v2

# full-label regime: every model; label-budget regime: the budget models only
DEFAULT_FULL_STRATEGIES = ["baseline", "cwl", "focal", "oversample", "diffusion_sd", "logit_adjusted_loss",
                           "ldam_drw", "crt", "posthoc_la"]                                 # protocol v2
EXTRA_FULL_STRATEGIES = ["dcgan", "balanced_softmax", "diffusion"]   # kept in the code, not part of protocol v2
FULL_STRATEGIES = DEFAULT_FULL_STRATEGIES + EXTRA_FULL_STRATEGIES
# label-budget regime (ANALYSIS_PLAN.md, Deviation 2): every condition is run once per budget of
# Config.label_budget; the run of a condition at a budget is named <condition>_b<percent> (run_name)
DEFAULT_BUDGET_STRATEGIES = ["sup", "selftrain", "fixmatch_da",
                             "random", "al_entropy", "al_bald", "al_coreset"]               # protocol v2
EXTRA_BUDGET_STRATEGIES = ["st_cwl", "fixmatch", "al_lc", "al_cwl"]  # kept in the code, not part of protocol v2
BUDGET_STRATEGIES = DEFAULT_BUDGET_STRATEGIES + EXTRA_BUDGET_STRATEGIES
STRATEGIES = FULL_STRATEGIES + BUDGET_STRATEGIES           # every name the runner accepts
DEFAULT_STRATEGIES = DEFAULT_FULL_STRATEGIES + DEFAULT_BUDGET_STRATEGIES
AL_STRATEGIES = ["random", "al_lc", "al_entropy", "al_bald", "al_coreset", "al_cwl"]
# a condition that starts from the result of another one (the runner orders them; within one budget)
REQUIRES = {"crt": "baseline", "posthoc_la": "baseline", "selftrain": "sup", "st_cwl": "sup"}
DEFAULT_LABEL_BUDGETS = [0.10, 0.25, 0.50]                 # protocol v2: shares of the images of the training fold

# hyper-parameters selected on validation data of fold 0 (scripts/select_lr.py); ties go to the smaller value
LR_CANDIDATES = [1e-4, 3e-5, 1e-5]
FOCAL_GAMMA_CANDIDATES = [1.0, 2.0]
LDAM_MARGIN_CANDIDATES = [0.3, 0.5]
SELECTED_HPARAMS = ["lr", "focal_gamma", "ldam_max_margin"]
EXTRA_TRAIN_SEEDS = [1, 2, 3]                              # seed-noise floor (ANALYSIS_PLAN.md section 7)


# ---------------------------------------------------------------- names of the label-budget runs
def budget_tag(budget):
    """0.10 -> 'b10', 0.25 -> 'b25', 0.5 -> 'b50'. A budget is a whole percentage of the training fold."""
    pct = round(100 * float(budget))
    if not 0 < pct <= 100 or abs(100 * float(budget) - pct) > 1e-6:
        raise ValueError(f"label budget {budget!r}: must be a whole percentage above 0 and at most 1 (0.10, 0.25, ...)")
    return f"b{pct:02d}"


def run_name(strategy, budget=None):
    """Name of a run and of its result files: the condition, and for a label-budget condition the budget
    ('al_bald' at 0.10 -> 'al_bald_b10'). A full-label condition has no budget."""
    if strategy in BUDGET_STRATEGIES:
        if budget is None:
            raise ValueError(f"'{strategy}' is a label-budget condition: its run name needs the budget")
        return f"{strategy}_{budget_tag(budget)}"
    return strategy


def parse_run_name(name):
    """('al_bald_b10') -> ('al_bald', 0.10); a full-label condition -> (name, None). A name that is neither
    (also a label-budget condition without its budget, as written before the budgets existed) -> (None, None)."""
    if name in FULL_STRATEGIES:
        return name, None
    head, _, tag = str(name).rpartition("_b")
    if (head in BUDGET_STRATEGIES and tag.isdigit() and 2 <= len(tag) <= 3 and 0 < int(tag) <= 100
            and budget_tag(int(tag) / 100) == f"b{tag}"):
        return head, int(tag) / 100
    return None, None


@dataclass
class Config:
    # ---------------- data ----------------
    data_dir: str = "data/HAM10000"          # HAM10000_metadata.csv + image folders
    isic2019_dir: str = ""                   # external test 1: ISIC 2019 training set (non-HAM images are used)
    ph2_dir: str = ""                        # external test 2: PH2
    derm7pt_dir: str = ""                    # external test 3: Derm7pt ("" = the environment variable DERM7PT_DIR)
    cache_dir: str = "cache"
    image_size: int = 224
    n_folds: int = 5                         # lesion-grouped, stratified K-fold cross-validation
    val_fraction: float = 0.15               # of each training fold, lesion-grouped (early stopping, selection)
    seed: int = 42                           # splits; with train_seed = 0 also initial weights and batch order
    train_seed: int = 0                      # 1, 2, 3 = extra training seeds (same splits) for the seed-noise floor

    # ---------------- training ----------------
    lr: float = 3e-5                         # used only without results/lr_selection.json (--no-lr-selection)
    weight_decay: float = 0.05               # AdamW, all trained parameters
    warmup_epochs: int = 1                   # linear warm-up, then cosine decay to 0 at max_epochs
    batch_size: int = 16
    max_epochs: int = 40                     # identical cap for all architectures
    patience: int = 8                        # early stopping on validation macro-F1
    num_workers: int = 4
    amp: bool = True
    head_dropout: float = 0.2                # dropout before the output layer of the v2 backbones (BALD needs it)
    lr_selection: str = "results/lr_selection.json"   # written by scripts/select_lr.py, read by run_experiments.py

    # ---------------- backbones ----------------
    panderm_checkpoint: str = "weights/panderm_bb_data6_checkpoint-499.pth"   # PanDerm_Base (ViT-B/16)
    panderm_grad_checkpointing: bool = True
    panderm_trainable_blocks: int = 0        # 0 = full fine-tuning; 4 = last 4 blocks + norm + head (README 3.1)

    # ---------------- full-label loss conditions ----------------
    focal_gamma: float = 2.0                 # used only without the selection file
    la_tau: float = 1.0                      # logit_adjusted_loss and posthoc_la
    ldam_max_margin: float = 0.5             # used only without the selection file
    ldam_scale: float = 30.0                 # scale of the normalised output layer
    drw_start_fraction: float = 0.6          # deferred re-weighting from 60 % of max_epochs
    drw_beta: float = 0.9999                 # effective-number class weights
    crt_epochs: int = 10                     # classifier re-training on the frozen baseline
    crt_lr: float = 1e-3

    # ---------------- synthetic augmentation ----------------
    synth_target_per_class: int = 1500       # minority classes topped up to this many training images
    gan_epochs: int = 200                    # DCGAN (one per minority class); not part of protocol v2
    gan_min_steps: int = 5000
    gan_lr: float = 2e-4
    gan_beta1: float = 0.5
    gan_beta2: float = 0.999
    gan_nz: int = 100
    gan_batch_size: int = 32
    diff_resolution: int = 128               # class-conditional DDPM trained on all training classes jointly
    diff_channels: str = ""                  # U-Net widths, e.g. "64,128,128,256" ("" = default for the resolution)
    diff_train_steps: int = 40000
    diff_batch_size: int = 32
    diff_lr: float = 1e-4
    diff_sample_steps: int = 50              # DDIM steps
    diff_guidance: float = 2.0               # classifier-free guidance scale
    diff_cond_dropout: float = 0.1
    quality_samples: int = 200               # generated images per class for FID / KID / SSIM

    # ---------------- label-budget experiments ----------------
    # every label-budget condition is run at each budget (share of the images of the training fold)
    label_budget: List[float] = field(default_factory=lambda: list(DEFAULT_LABEL_BUDGETS))
    al_initial_share: float = 0.5            # active learning starts from this share of the budget ...
    al_min_initial_fraction: float = 0.05    # ... and not from less than this share of the training fold
    al_rounds: int = 6                       # equal query rounds from the start to the budget
    al_epochs_per_round: int = 10
    bald_mc_samples: int = 10
    st_threshold: float = 0.90
    st_iterations: int = 5
    st_epochs_per_round: int = 10
    fixmatch_threshold: float = 0.95
    fixmatch_mu: int = 2                     # unlabelled : labelled images per batch
    fixmatch_lambda: float = 1.0
    fixmatch_epochs: int = 50
    fixmatch_da_window: int = 128            # fixmatch_da: batches in the moving average of the model's predictions

    # ---------------- what to run ----------------
    models: List[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    budget_models: List[str] = field(default_factory=lambda: list(DEFAULT_BUDGET_MODELS))
    strategies: List[str] = field(default_factory=lambda: list(DEFAULT_STRATEGIES))
    folds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    out_dir: str = "results/main"
    device: str = "cuda"

    @property
    def run_seed(self):
        """Seed of everything except the splits: equals `seed` for the main runs (train_seed = 0)."""
        return self.seed + 100000 * self.train_seed

    def al_initial_fraction(self, budget):
        """Share of the training fold that active learning starts from at this budget."""
        return max(self.al_initial_share * budget, self.al_min_initial_fraction)

    def to_dict(self):
        return asdict(self)
