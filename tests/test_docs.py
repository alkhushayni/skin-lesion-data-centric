"""config.py, README, ANALYSIS_PLAN.md and kaggle_run.py state the same protocol (the v1 mismatch must not return)."""
import os
import re

from diffusion_sd import SDConfig
from config import (Config, DEFAULT_BUDGET_MODELS, DEFAULT_BUDGET_STRATEGIES, DEFAULT_FULL_STRATEGIES,
                    DEFAULT_LABEL_BUDGETS, DEFAULT_MODELS, EXTRA_BUDGET_STRATEGIES, EXTRA_TRAIN_SEEDS,
                    LR_CANDIDATES, FOCAL_GAMMA_CANDIDATES, LDAM_MARGIN_CANDIDATES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
read = lambda name: open(os.path.join(ROOT, name), encoding="utf-8").read()


def protocol_table(readme):
    return readme.split("## 3. Protocol")[1].split("### 3.1")[0]


def budgets_text(budgets):
    """'10 %, 25 % and 50 %' for [0.10, 0.25, 0.50]."""
    p = [f"{100 * b:g} %" for b in budgets]
    return ", ".join(p[:-1]) + " and " + p[-1]


def test_readme_protocol_table_states_the_config_defaults():
    cfg, sd, table = Config(), SDConfig(), protocol_table(read("README.md"))
    assert cfg.label_budget == DEFAULT_LABEL_BUDGETS and cfg.al_initial_share == 0.5        # "half the budget"
    for phrase in (f"weight decay {cfg.weight_decay:g}", f"batch {cfg.batch_size}", f"over {cfg.warmup_epochs} epoch",
                   f"max {cfg.max_epochs} epochs", f"at epoch {cfg.max_epochs}", f"patience {cfg.patience}",
                   f"dropout {cfg.head_dropout:g}", f"split seed {cfg.seed}", f"{cfg.n_folds}-fold",
                   f"DDPM {cfg.diff_resolution} px", f"{cfg.diff_train_steps:,} steps", f"DDIM {cfg.diff_sample_steps} steps",
                   f"guidance {cfg.diff_guidance:g}", f"top-up to {cfg.synth_target_per_class} images",
                   f"τ = {cfg.la_tau:g}", f"scale {cfg.ldam_scale:g}", f"β = {cfg.drw_beta:g}",
                   f"from {cfg.drw_start_fraction:.0%}".replace("%", " %"), f"trained {cfg.crt_epochs} epochs",
                   f"lr {cfg.crt_lr:g}".replace("0.001", "1e-3"), f"θ = {cfg.st_threshold:.2f}",
                   f"≤ {cfg.st_iterations} iterations of {cfg.st_epochs_per_round} epochs",
                   f"τ = {cfg.fixmatch_threshold:g}, μ = {cfg.fixmatch_mu}, λ = {cfg.fixmatch_lambda:g}, ≤ {cfg.fixmatch_epochs} epochs",
                   f"{cfg.bald_mc_samples} MC-dropout samples", f"{cfg.al_epochs_per_round} epochs per round",
                   f"three budgets: {budgets_text(cfg.label_budget)} of the images of the training fold",
                   f"from half the budget (at least {cfg.al_min_initial_fraction:.0%} of the training fold) to the budget "
                   f"in {cfg.al_rounds} equal rounds".replace("%", " %"),
                   f"over the last {cfg.fixmatch_da_window} batches", "whole lesions, class by class, from the training fold only",
                   "{1e-4, 3e-5, 1e-5}", "{1, 2}", "{0.3, 0.5}", "vit_base_patch14_dinov2.lvd142m",
                   f"LoRA rank {sd.lora_rank}, {sd.resolution} px, {sd.train_steps:,} steps",
                   f"LoRA batch {sd.train_batch_size}", f"DPM-Solver++ {sd.sample_steps} steps, guidance {sd.guidance_scale:g};",
                   sd.prompt.replace("{class_name}", "<class name>"), f"SSIM > {sd.ssim_threshold:g}"):
        assert phrase in table, phrase
    assert sd.base_model in read("README.md") and "diffusion_sd.py" in read("README.md")
    assert (LR_CANDIDATES, FOCAL_GAMMA_CANDIDATES, LDAM_MARGIN_CANDIDATES) == ([1e-4, 3e-5, 1e-5], [1.0, 2.0], [0.3, 0.5])
    for s in DEFAULT_FULL_STRATEGIES + DEFAULT_BUDGET_STRATEGIES:         # every protocol condition is named
        assert f"`{s}`" in table, s
    outside = next(l for l in table.splitlines() if l.startswith("| Not part of protocol v2"))
    for s in EXTRA_BUDGET_STRATEGIES:                                     # and those that left it, as not part of it
        assert f"`{s}`" in outside, s
    assert "`sup50`" not in table and "(27)" not in table and ", 27)" not in table
    assert "information-4236555" not in read("fill_documents.py")


def test_readme_run_count_table_is_computed_from_the_config():
    """Size of protocol v2: full-label + label-budget + seed-noise runs, from the defaults of config.py."""
    cfg, readme = Config(), read("README.md")
    rows = {}
    for line in readme.split("**Size of protocol v2**")[1].split("\n\n")[1].splitlines()[2:]:
        part, runs, count = (c.strip().strip("*") for c in line.strip("|").split("|"))
        rows[part] = (runs, int(count))
    n_full = len(DEFAULT_MODELS) * len(DEFAULT_FULL_STRATEGIES) * cfg.n_folds
    n_budget = len(DEFAULT_BUDGET_MODELS) * len(DEFAULT_BUDGET_STRATEGIES) * len(DEFAULT_LABEL_BUDGETS) * cfg.n_folds
    n_seeds = len(DEFAULT_MODELS) * len(EXTRA_TRAIN_SEEDS) * cfg.n_folds
    assert rows["Full-label"] == (f"{len(DEFAULT_MODELS)} backbones x {len(DEFAULT_FULL_STRATEGIES)} conditions x "
                                  f"{cfg.n_folds} folds", n_full)
    assert rows["Label-budget"] == (f"{len(DEFAULT_BUDGET_MODELS)} backbones x {len(DEFAULT_BUDGET_STRATEGIES)} conditions x "
                                    f"{len(DEFAULT_LABEL_BUDGETS)} budgets x {cfg.n_folds} folds", n_budget)
    assert rows["Seed noise"] == (f"{len(DEFAULT_MODELS)} backbones x {len(EXTRA_TRAIN_SEEDS)} extra seeds x {cfg.n_folds} "
                                  f"folds (`baseline` only)", n_seeds)
    assert rows["Total"][1] == n_full + n_budget + n_seeds == 555 and list(rows) == ["Full-label", "Label-budget", "Seed noise", "Total"]
    assert (n_full, n_budget, n_seeds) == (180, 315, 60)
    # the runner plans exactly these runs for the default configuration
    from run_experiments import planned_runs
    plan = planned_runs(cfg.strategies, cfg.label_budget)
    per_fold = sum(len(cfg.models) if b is None else len(cfg.budget_models) for _, _, b in plan)
    assert per_fold * cfg.n_folds == n_full + n_budget
    # the sensitivity script runs the self-training threshold at the 50 % budget only
    sens = read("run_sensitivity.sh")
    assert "--strategies sup selftrain --label-budget 0.50" in sens and "sup50" not in sens
    for script in ("run_seed_noise.sh", "tests/smoke.sh"):
        assert "--derm7pt-dir" in read(script), script
    assert "--derm7pt-dir data/Derm7pt" in readme and "### 3.3 Label budgets" in readme
    assert "EB1 is ISIC 2019, EB2 is PH2, EB3 is Derm7pt" in readme and "The three budgets are not three families" in readme


def test_analysis_plan_names_the_same_backbones_and_conditions():
    plan = read("ANALYSIS_PLAN.md")
    for name in DEFAULT_MODELS + DEFAULT_FULL_STRATEGIES + DEFAULT_BUDGET_STRATEGIES + EXTRA_BUDGET_STRATEGIES:
        assert f"`{name}`" in plan, name
    amendment_2 = plan.split("## Amendment 2")[1]            # the label budgets entered as an amendment
    for name in DEFAULT_BUDGET_STRATEGIES + EXTRA_BUDGET_STRATEGIES:
        assert f"`{name}`" in amendment_2, name
    cfg = Config()
    for phrase in (budgets_text(cfg.label_budget), f"in {cfg.al_rounds} query rounds of equal size",
                   f"not from less than {100 * cfg.al_min_initial_fraction:g} % of the training fold",
                   f"over the last {cfg.fixmatch_da_window} batches", f"threshold {cfg.fixmatch_threshold:g}, mu = {cfg.fixmatch_mu}"):
        assert phrase in " ".join(amendment_2.split()), phrase
    readme = read("README.md")
    assert "Amendment 2" in readme and "Deviation 2" not in readme and "Deviation 2" not in plan
    sd, deviation = SDConfig(), plan.split("## 10. Deviations")[1]       # diffusion_sd entered as a listed deviation
    for phrase in ("`diffusion_sd`", sd.base_model, f"rank {sd.lora_rank}", f"{sd.resolution} px", f"{sd.train_steps} steps",
                   f"batch {sd.train_batch_size}", f"({sd.sample_steps} steps), guidance {sd.guidance_scale:.1f}",
                   f"topped up to {Config().synth_target_per_class}", f"above {sd.ssim_threshold:g}"):
        assert phrase in deviation, phrase
    budget_line = next(l for l in plan.splitlines() if l.startswith("Backbones: "))
    assert re.findall(r"`(\w+)`", budget_line) == DEFAULT_BUDGET_MODELS
    assert "2 x the standard deviation" in plan and "Holm-adjusted bootstrap p is below 0.05 AND" in plan


def test_kaggle_launcher_sets_no_protocol_value():
    src = read("kaggle_run.py")
    cfg_fields = set(Config().to_dict())
    passed = set(re.findall(r'"(\w+)=', src)) | set(re.findall(r"f\"(\w+)=\{", src))
    assert passed <= {"num_workers", "panderm_checkpoint", "panderm_trainable_blocks", "train_seed"}, passed
    assert passed <= cfg_fields
    for stage_models in re.findall(r'\(\[("[\w", ]+)\], (?:FULL|BUDGET|\["baseline"\]|None)', src):
        for m in re.findall(r'"(\w+)"', stage_models):
            assert m in DEFAULT_MODELS, m
    assert (os.path.exists(os.path.join(ROOT, "LICENSE"))
            and read("LICENSE").startswith("MIT License"))
