"""config.py, README, ANALYSIS_PLAN.md and kaggle_run.py state the same protocol (the v1 mismatch must not return)."""
import os
import re

from diffusion_sd import SDConfig
from config import (Config, DEFAULT_BUDGET_MODELS, DEFAULT_FULL_STRATEGIES, DEFAULT_MODELS, BUDGET_STRATEGIES,
                    LR_CANDIDATES, FOCAL_GAMMA_CANDIDATES, LDAM_MARGIN_CANDIDATES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
read = lambda name: open(os.path.join(ROOT, name), encoding="utf-8").read()


def protocol_table(readme):
    return readme.split("## 3. Protocol")[1].split("### 3.1")[0]


def test_readme_protocol_table_states_the_config_defaults():
    cfg, sd, table = Config(), SDConfig(), protocol_table(read("README.md"))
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
                   f"from {cfg.al_initial_fraction:.0%} to {cfg.label_budget:.0%} in {cfg.al_query_fraction:.0%} steps".replace("%", " %"),
                   "{1e-4, 3e-5, 1e-5}", "{1, 2}", "{0.3, 0.5}", "vit_base_patch14_dinov2.lvd142m",
                   f"LoRA rank {sd.lora_rank}, {sd.resolution} px, {sd.train_steps:,} steps",
                   f"LoRA batch {sd.train_batch_size}", f"DPM-Solver++ {sd.sample_steps} steps, guidance {sd.guidance_scale:g};",
                   sd.prompt.replace("{class_name}", "<class name>"), f"SSIM > {sd.ssim_threshold:g}"):
        assert phrase in table, phrase
    assert sd.base_model in read("README.md") and "diffusion_sd.py" in read("README.md")
    assert (LR_CANDIDATES, FOCAL_GAMMA_CANDIDATES, LDAM_MARGIN_CANDIDATES) == ([1e-4, 3e-5, 1e-5], [1.0, 2.0], [0.3, 0.5])
    for s in DEFAULT_FULL_STRATEGIES + BUDGET_STRATEGIES:                 # every protocol condition is named
        assert f"`{s}`" in table, s
    assert "information-4236555" not in read("fill_documents.py")


def test_analysis_plan_names_the_same_backbones_and_conditions():
    plan = read("ANALYSIS_PLAN.md")
    for name in DEFAULT_MODELS + DEFAULT_FULL_STRATEGIES + BUDGET_STRATEGIES:
        assert f"`{name}`" in plan, name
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
