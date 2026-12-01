"""Condition "diffusion_sd": Stable Diffusion 1.5 fine-tuned with LoRA on the training fold, then sampled.

Per fold:
  1. LoRA (rank 16, U-Net attention layers) is trained on the TRAINING-FOLD images only, all seven classes
     jointly, each image with the prompt "a dermoscopic image of <class name>". 512 px, mixed precision,
     gradient checkpointing, batch 4 (fits a 16 GB T4), 4000 steps.
  2. Every minority class is topped up to cfg.synth_target_per_class training images: DPM-Solver++ (25 steps),
     guidance 3.0, 512 px, resized to cfg.image_size (224).
  3. quality.py compares the generated images with the training-fold images of the same class (FID, KID,
     nearest-neighbour SSIM and LPIPS as a memorisation check).

Leakage: training_fold_images() is the only source of the images the LoRA sees. It stops the run if a
training image is also a validation or test image, or shares a lesion with one. The external test sets are
never passed to this module. The cache of a fold stores a fingerprint of its training images and settings;
a cache made for other training images is refused instead of reused.

Cache (<cache-dir>/diffusion_sd_fold<k>/): manifest.json, lora/ (LoRA weights, list of the training images,
a checkpoint while training is unfinished), samples/<class>/<chunk>.npy, report.json, quality.json.
Training and sampling are resumable: an interrupted run continues from the checkpoint and generates only the
images that are not stored yet. Image j of a class always starts from the same noise, so the stored images do
not depend on how often the run was interrupted, and another top-up target reuses them.

All settings of this condition are in SDConfig below (not in config.py); --sd-set key=value changes one.

    python diffusion_sd.py --data-dir data/HAM10000 --folds 0 1 [--deadline-hours 10.5]   # LoRA + images only
"""
import contextlib
import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import CLASSES

C = len(CLASSES)
# class name used in the prompt (HAM10000 diagnostic categories)
CLASS_NAMES = {"akiec": "actinic keratosis", "bcc": "basal cell carcinoma", "bkl": "benign keratosis",
               "df": "dermatofibroma", "mel": "melanoma", "nv": "melanocytic nevus", "vasc": "vascular lesion"}
LORA_FILE = "pytorch_lora_weights.safetensors"
CHUNK = 32                      # images per sample file
LOCK_STALE_SECONDS = 2 * 3600   # a lock that was not refreshed for this long belongs to a dead process


@dataclass
class SDConfig:
    # ---------------- base model ----------------
    base_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"   # Hugging Face mirror of runwayml/stable-diffusion-v1-5
    revision: str = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"        # commit of that repository (checked 2026-12-01)
    prompt: str = "a dermoscopic image of {class_name}"
    resolution: int = 512
    # ---------------- LoRA training ----------------
    lora_rank: int = 16
    lora_alpha: int = 16
    train_steps: int = 4000
    train_batch_size: int = 4                # with fp16 + gradient checkpointing this fits a 16 GB T4
    lora_lr: float = 1e-4
    lr_warmup_steps: int = 100               # linear warm-up, then constant
    lora_weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    cond_dropout: float = 0.1                # share of prompts replaced by "" (needed for guidance)
    class_balanced: bool = True              # every class equally often in a batch (False: every image equally often)
    fp16: bool = True                        # on GPU only
    gradient_checkpointing: bool = True
    # ---------------- sampling ----------------
    sample_steps: int = 25                   # DPM-Solver++ (2M)
    guidance_scale: float = 3.0
    # ---------------- quality ----------------
    ssim_threshold: float = 0.9              # a generated image with nearest-neighbour SSIM above this counts as a copy
    # ---------------- machine settings (do not change the images) ----------------
    sample_batch_size: int = 8
    checkpoint_every: int = 250              # training steps between checkpoints

    def to_dict(self):
        return dataclasses.asdict(self)


MACHINE_FIELDS = {"sample_batch_size", "checkpoint_every"}
SAMPLE_FIELDS = {"sample_steps", "guidance_scale", "ssim_threshold"}


class GenerationIncomplete(Exception):
    """The deadline was reached before the LoRA or the images of the fold were finished. What exists is
    stored; the next run continues from there."""


def sd_config_from(pairs, sdcfg=None):
    """SDConfig with the KEY=VALUE pairs of --sd-set applied."""
    sdcfg = sdcfg or SDConfig()
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        old = getattr(sdcfg, k)
        setattr(sdcfg, k, v.lower() in ("1", "true", "yes") if isinstance(old, bool) else type(old)(v))
    return sdcfg


def prompts(sdcfg):
    """One prompt per class in the order of config.CLASSES, then the empty prompt (index C)."""
    return [sdcfg.prompt.format(class_name=CLASS_NAMES[c]) for c in CLASSES] + [""]


# ======================================================================= which images the LoRA may see
def training_fold_images(meta, splits):
    """(paths, labels, image ids, indices) of the training images of the fold, sorted by index.

    This is the only place where the images for the LoRA are chosen. It stops the run if one of them is a
    validation or test image, shares a lesion with one, or is the same file as one. Raised explicitly, so
    `python -O` cannot switch the check off."""
    train = np.sort(np.asarray(splits["train"], dtype=int))
    held = np.concatenate([np.asarray(splits[n], dtype=int) for n in ("val", "test")])
    both = set(train.tolist()) & set(held.tolist())
    if both:
        raise AssertionError(f"leakage: {len(both)} validation/test images are in the images for the LoRA")
    lesions = set(meta.lesion_id.values[train]) & set(meta.lesion_id.values[held])
    if lesions:
        raise AssertionError(f"leakage: {len(lesions)} lesions are in the images for the LoRA and in validation/test, "
                             f"e.g. {sorted(lesions)[:3]}")
    paths = [str(p) for p in meta.path.values[train]]
    files = set(paths) & {str(p) for p in meta.path.values[held]}
    if files:
        raise AssertionError(f"leakage: {len(files)} image files are used for the LoRA and for validation/test")
    return paths, meta.label.values[train].astype(int), [str(i) for i in meta.image_id.values[train]], train


def images_to_generate(labels, target):
    """{class index: number of synthetic images} for a training fold with these labels."""
    return {c: max(0, int(target) - int((np.asarray(labels) == c).sum())) for c in range(C)}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def fingerprints(sdcfg, image_ids, labels, seed_train, seed_sample, out_size):
    """(training fingerprint, sampling fingerprint): what the LoRA and the stored images depend on."""
    d = sdcfg.to_dict()
    train = {k: v for k, v in d.items() if k not in MACHINE_FIELDS | SAMPLE_FIELDS}
    train.update(prompts=prompts(sdcfg), seed=int(seed_train), images=_digest([list(image_ids), [int(y) for y in labels]]))
    ft = _digest(train)
    return ft, _digest(dict(train=ft, sample_steps=sdcfg.sample_steps, guidance_scale=sdcfg.guidance_scale,
                            seed=int(seed_sample), out_size=int(out_size), chunk=CHUNK))


def check_manifest(fold_dir, sdcfg, image_ids, labels, seed_train, seed_sample, out_size):
    """Write the manifest of a new fold cache, or stop if the cache was made for other training images or
    other settings (its LoRA could have seen images that are now validation or test images)."""
    ft, fs = fingerprints(sdcfg, image_ids, labels, seed_train, seed_sample, out_size)
    path = os.path.join(fold_dir, "manifest.json")
    if os.path.exists(path):
        old = json.load(open(path))
        if old.get("train_fingerprint") != ft or old.get("sample_fingerprint") != fs:
            what = "training images or LoRA settings" if old.get("train_fingerprint") != ft else "sampling settings"
            raise SystemExit(f"{fold_dir} was made with other {what} than this run (see {path}). It is not reused: "
                             f"delete the folder or use another --cache-dir.")
        return old
    os.makedirs(fold_dir, exist_ok=True)
    man = dict(train_fingerprint=ft, sample_fingerprint=fs, n_train_images=len(image_ids), seed_train=int(seed_train),
               seed_sample=int(seed_sample), out_size=int(out_size), prompts=prompts(sdcfg), sd_config=sdcfg.to_dict(),
               created_utc=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    _write_json(path, man)
    return man


def _write_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _read_json(path):
    return json.load(open(path)) if os.path.exists(path) else {}


# ======================================================================= pipeline
def use_fp16(sdcfg, device):
    return bool(sdcfg.fp16 and str(device).startswith("cuda"))


def load_pipeline(sdcfg, device):
    """The Stable Diffusion pipeline on `device` (downloaded from the Hugging Face hub on first use).

    The safety checker is not loaded: it blanks images it takes for nudity, and dermoscopic images are skin."""
    from diffusers import StableDiffusionPipeline
    half = use_fp16(sdcfg, device)
    kw = dict(safety_checker=None, requires_safety_checker=False)
    if not os.path.isdir(sdcfg.base_model):                 # a hub repository: fixed commit, half-precision files
        if sdcfg.revision:
            kw["revision"] = sdcfg.revision
        if half:
            kw["variant"] = "fp16"
    pipe = StableDiffusionPipeline.from_pretrained(sdcfg.base_model, **kw)
    pipe = pipe.to(device, torch.float16) if half else pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def prompt_embeddings(pipe, sdcfg, device):
    """Text-encoder output of the C class prompts and of the empty prompt: [C + 1, tokens, width]."""
    tok = pipe.tokenizer(prompts(sdcfg), padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt")
    return pipe.text_encoder(tok.input_ids.to(device))[0]


def load_image(path, size):
    """The whole image resized to size x size RGB (no crop: the geometry of data.build_cache)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))


def _empty_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ======================================================================= LoRA training
def _lora_named_parameters(unet):
    return [(n, p) for n, p in unet.named_parameters() if p.requires_grad]


def draw_batch(rng, by_class, n, batch_size, balanced):
    """Indices of one training batch: class-balanced (class first, then an image of it) or uniform."""
    if not balanced:
        return rng.integers(0, n, size=batch_size)
    classes = rng.choice(len(by_class), size=batch_size)
    return np.array([by_class[c][rng.integers(0, len(by_class[c]))] for c in classes])


def train_lora(paths, labels, sdcfg, lora_dir, seed, device, deadline=None, log="", heartbeat=None):
    """Train the LoRA on the images in `paths` (no other image is opened) and write it to lora_dir.

    Resumable: a checkpoint is written every sdcfg.checkpoint_every steps and when `deadline` (a time.time()
    value) is reached; the next call continues from it with the same batches. Returns a dict with
    finished, steps, seconds and steps_per_sec."""
    from diffusers import DDPMScheduler, StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    os.makedirs(lora_dir, exist_ok=True)
    paths, labels = list(paths), np.asarray(labels, dtype=int)
    if len(paths) != len(labels) or not len(paths):
        raise ValueError("train_lora needs one label per image and at least one image")
    half = use_fp16(sdcfg, device)
    pipe = load_pipeline(sdcfg, device)
    unet, vae = pipe.unet, pipe.vae
    noise_sched = DDPMScheduler.from_config(pipe.scheduler.config)
    emb = prompt_embeddings(pipe, sdcfg, device)
    pipe.text_encoder.to("cpu")                             # only its output is needed from here on
    for m in (unet, vae, pipe.text_encoder):
        m.requires_grad_(False)
    torch.manual_seed(int(seed))                            # the initial LoRA weights depend on the seed only
    unet.add_adapter(LoraConfig(r=sdcfg.lora_rank, lora_alpha=sdcfg.lora_alpha, init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    named = _lora_named_parameters(unet)
    params = [p for _, p in named]
    for p in params:                                        # the trained weights stay in single precision
        p.data = p.data.float()
    if sdcfg.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    unet.train()
    vae.eval()
    opt = torch.optim.AdamW(params, lr=sdcfg.lora_lr, weight_decay=sdcfg.lora_weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    ck_path = os.path.join(lora_dir, "checkpoint.pt")
    start, spent, losses = 0, 0.0, []
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu")
        for n, p in named:
            p.data.copy_(ck["lora"][n])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, spent, losses = int(ck["step"]), float(ck["seconds"]), list(ck["losses"])
        print(f"    diffusion_sd {log} LoRA training continues at step {start}/{sdcfg.train_steps}", flush=True)

    def checkpoint(step, seconds):
        tmp = f"{ck_path}.tmp{os.getpid()}"
        torch.save(dict(step=step, seconds=seconds, losses=losses, opt=opt.state_dict(), scaler=scaler.state_dict(),
                        lora={n: p.detach().cpu() for n, p in named}), tmp)
        os.replace(tmp, ck_path)

    by_class = [np.flatnonzero(labels == c) for c in range(C) if (labels == c).any()]
    R, bs, T = sdcfg.resolution, sdcfg.train_batch_size, noise_sched.config.num_train_timesteps
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if half else contextlib.nullcontext
    t0, t_timed, step, finished = time.time(), None, start, True
    for step in range(start, sdcfg.train_steps):
        if deadline and time.time() > deadline:
            finished = False
            break
        rng = np.random.default_rng([int(seed), step])     # the batch of a step does not depend on interruptions
        idx = draw_batch(rng, by_class, len(paths), bs, sdcfg.class_balanced)
        x = torch.from_numpy(np.stack([load_image(paths[i], R) for i in idx])).permute(0, 3, 1, 2).float() / 127.5 - 1
        for b in range(bs):                                 # dermoscopic images have no canonical orientation
            if rng.random() < 0.5:
                x[b] = x[b].flip(2)
            if rng.random() < 0.5:
                x[b] = x[b].flip(1)
        y = labels[idx].copy()
        y[rng.random(bs) < sdcfg.cond_dropout] = C          # the empty prompt
        g = torch.Generator().manual_seed(int(rng.integers(2 ** 62)))
        with torch.no_grad():
            lat = vae.encode(x.to(device, vae.dtype)).latent_dist
            lat = (lat.mean + lat.std * torch.randn(lat.mean.shape, generator=g).to(lat.mean)) * vae.config.scaling_factor
        noise = torch.randn(lat.shape, generator=g).to(lat)
        t = torch.randint(0, T, (bs,), generator=g).to(device)
        noisy = noise_sched.add_noise(lat, noise, t)
        target = noise if noise_sched.config.prediction_type == "epsilon" else noise_sched.get_velocity(lat, noise, t)
        for group in opt.param_groups:
            group["lr"] = sdcfg.lora_lr * min(1.0, (step + 1) / max(1, sdcfg.lr_warmup_steps))
        with amp():
            pred = unet(noisy, t, encoder_hidden_states=emb[torch.from_numpy(y).to(device)], return_dict=False)[0]
        loss = F.mse_loss(pred.float(), target.float())
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError(f"diffusion_sd {log}: the LoRA loss is not finite at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, sdcfg.max_grad_norm)
        scaler.step(opt)
        scaler.update()
        step += 1
        if step == start + 2:                               # the first steps include start-up costs: not timed
            _sync(device)
            t_timed = time.time()
        if heartbeat:
            heartbeat()
        if step % 100 == 0 or step == sdcfg.train_steps:
            losses.append([step, value])
            print(f"    diffusion_sd {log} LoRA step {step}/{sdcfg.train_steps}  loss {value:.4f}", flush=True)
        if step % sdcfg.checkpoint_every == 0 and step < sdcfg.train_steps:
            checkpoint(step, spent + time.time() - t0)
    _sync(device)
    seconds = spent + time.time() - t0
    timed = step - start - 2
    info = dict(finished=finished, steps=step, seconds=seconds, losses=losses,
                steps_per_sec=timed / (time.time() - t_timed) if t_timed and timed > 0 else None)
    if finished:
        state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        StableDiffusionPipeline.save_lora_weights(lora_dir, unet_lora_layers=state, weight_name=LORA_FILE,
                                                  safe_serialization=True)
        _write_json(os.path.join(lora_dir, "train.json"), dict(steps=step, seconds=seconds, losses=losses, seed=int(seed),
                                                               n_images=len(paths)))
        if os.path.exists(ck_path):
            os.remove(ck_path)
    else:
        checkpoint(step, seconds)
    del pipe, unet, vae, opt, params, named, emb
    _empty_gpu_cache()
    return info


# ======================================================================= sampling
def sampling_pipeline(sdcfg, lora_dir, device):
    """The base pipeline with the fold's LoRA merged into the U-Net and the DPM-Solver++ sampler."""
    from diffusers import DPMSolverMultistepScheduler
    pipe = load_pipeline(sdcfg, device)
    pipe.load_lora_weights(lora_dir, weight_name=LORA_FILE)
    pipe.fuse_lora()
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++",
                                                             solver_order=2)
    return pipe


def image_seed(seed, cls, j):
    return (int(seed) * 1_000_003 + int(cls) * 100_003 + int(j)) % (2 ** 63 - 1)


@torch.no_grad()
def generate(pipe, emb, cls, indices, sdcfg, seed, device, out_size):
    """Images `indices` of class `cls`: uint8 [n, out_size, out_size, 3].

    Image j starts from noise that depends on (seed, cls, j) only and the sampler adds no noise, so the
    image does not depend on which other images are generated with it (up to floating-point rounding)."""
    R, s = sdcfg.resolution, pipe.vae_scale_factor
    shape = (pipe.unet.config.in_channels, R // s, R // s)
    lat = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(image_seed(seed, cls, j)))
                       for j in indices])
    n = len(lat)
    out = pipe(prompt_embeds=emb[cls:cls + 1].expand(n, -1, -1), negative_prompt_embeds=emb[C:C + 1].expand(n, -1, -1),
               latents=lat.to(device, pipe.unet.dtype), height=R, width=R, num_inference_steps=sdcfg.sample_steps,
               guidance_scale=sdcfg.guidance_scale, output_type="np").images
    out = np.asarray(out, dtype=np.float32)
    if not np.isfinite(out).all():                          # would be stored as a black image otherwise
        raise RuntimeError(f"diffusion_sd: a generated image of class {CLASSES[cls]} is not finite (indices {list(indices)})")
    big = (out * 255).round().clip(0, 255).astype(np.uint8)
    return np.stack([np.asarray(Image.fromarray(a).resize((out_size, out_size), Image.BILINEAR)) for a in big])


def _chunk_file(class_dir, i):
    return os.path.join(class_dir, f"{i:05d}.npy")


def count_samples(class_dir):
    """Number of stored images of a class. They are stored in index order, CHUNK per file."""
    n, i = 0, 0
    while os.path.exists(_chunk_file(class_dir, i)):
        k = len(np.load(_chunk_file(class_dir, i), mmap_mode="r"))
        n += k
        if k < CHUNK:
            break
        i += 1
    return n


def read_samples(class_dir, n, out_size):
    """The first n stored images of a class."""
    parts = [np.load(_chunk_file(class_dir, i)) for i in range((n + CHUNK - 1) // CHUNK)]
    return np.concatenate(parts)[:n] if parts else np.zeros((0, out_size, out_size, 3), np.uint8)


def append_samples(class_dir, start, imgs):
    """Store images whose indices start at `start` (the number of images already stored)."""
    os.makedirs(class_dir, exist_ok=True)
    while len(imgs):
        i, off = divmod(start, CHUNK)
        path = _chunk_file(class_dir, i)
        old = np.load(path) if off else imgs[:0]
        if len(old) != off:
            raise RuntimeError(f"{path} holds {len(old)} images, expected {off}: the sample folder is damaged")
        take = imgs[:CHUNK - off]
        tmp = f"{path}.tmp{os.getpid()}.npy"
        np.save(tmp, np.concatenate([old, take]))
        os.replace(tmp, path)                               # a file is complete or absent, never half written
        start, imgs = start + len(take), imgs[len(take):]


def sample_class(pipe, emb, cls, need, sdcfg, seed, class_dir, device, out_size, deadline=None, heartbeat=None):
    """Top up the stored images of one class to `need`. Images that are stored are not generated again.
    Returns (number of images generated by this call, whether the class is complete)."""
    have, made = count_samples(class_dir), 0
    while have < need:
        if deadline and time.time() > deadline:
            return made, False
        idx = list(range(have, min(need, have + sdcfg.sample_batch_size)))
        append_samples(class_dir, have, generate(pipe, emb, cls, idx, sdcfg, seed, device, out_size))
        have, made = have + len(idx), made + len(idx)
        if heartbeat:
            heartbeat()
    return made, True


# ======================================================================= one fold
@contextlib.contextmanager
def fold_lock(fold_dir, deadline=None, poll=30):
    """One process at a time produces a fold. Yields a function that must be called now and then while
    working; a lock that was not refreshed for LOCK_STALE_SECONDS is taken over."""
    lock = os.path.join(fold_dir, "busy.lock")
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > LOCK_STALE_SECONDS:
                    os.remove(lock)
                    continue
            except OSError:
                continue                                    # the other process has just released it
            if deadline and time.time() > deadline:
                raise GenerationIncomplete(f"{fold_dir} is being produced by another process")
            time.sleep(poll)
    last = [time.time()]

    def beat():
        if time.time() - last[0] > 60:
            os.utime(lock)
            last[0] = time.time()
    try:
        yield beat
    finally:
        if os.path.exists(lock):
            os.remove(lock)


def diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, fold, cache_dir, sdcfg=None, compute_quality=True,
                                       deadline=None):
    """Synthetic images (uint8, cfg.image_size), their labels and the report of one fold.

    `splits` is the dict of data.fold_splits: the LoRA is trained on splits["train"], and validation and test
    are used only to check that none of their images is among them. Raises GenerationIncomplete if `deadline`
    (a time.time() value) is reached first; everything produced so far is kept."""
    sdcfg = sdcfg or SDConfig()
    paths, labels, ids, train_idx = training_fold_images(meta, splits)
    fold_dir = os.path.join(cache_dir, f"diffusion_sd_fold{fold}")
    size = cfg.image_size
    seed_train, seed_sample = cfg.seed + 1000 + fold, cfg.seed + 2000 + fold
    check_manifest(fold_dir, sdcfg, ids, labels, seed_train, seed_sample, size)
    needs = images_to_generate(labels, cfg.synth_target_per_class)
    class_dir = lambda c: os.path.join(fold_dir, "samples", CLASSES[c])
    missing = lambda: [c for c in range(C) if count_samples(class_dir(c)) < needs[c]]
    rp, qp = os.path.join(fold_dir, "report.json"), os.path.join(fold_dir, "quality.json")
    no_quality = lambda: [c for c in range(C) if needs[c] > 0 and
                          _read_json(qp).get(CLASSES[c], {}).get("n_generated") != needs[c]] if compute_quality else []
    if missing() or no_quality():
        with fold_lock(fold_dir, deadline) as beat:         # another process may be producing this fold: wait for it
            todo = missing()
            if todo:
                _produce(todo, paths, labels, ids, needs, class_dir, sdcfg, cfg, fold, fold_dir, rp, seed_train,
                         seed_sample, deadline, beat)
            for c in no_quality():
                from quality import generator_quality
                real = np.asarray(images[train_idx[labels == c]])            # training-fold images of the class
                q = generator_quality(real, read_samples(class_dir(c), needs[c], size), cfg.device,
                                      ssim_threshold=sdcfg.ssim_threshold)
                q.update(n_real=len(real), n_generated=needs[c])
                quality = _read_json(qp)
                quality[CLASSES[c]] = q
                _write_json(qp, quality)
                beat()
    report, quality = _read_json(rp), _read_json(qp)
    xs, ys = [], []
    for c in range(C):
        if needs[c] > 0:
            a = read_samples(class_dir(c), needs[c], size)
            xs.append(a)
            ys.append(np.full(len(a), c, dtype=int))
            entry = report.setdefault(CLASSES[c], {})
            entry.update(n_real=int((labels == c).sum()), n_generated=needs[c])
            if quality.get(CLASSES[c], {}).get("n_generated") == needs[c]:
                entry.update({k: v for k, v in quality[CLASSES[c]].items() if k not in ("n_real", "n_generated")})
            if fold == 0 and not os.path.exists(os.path.join(fold_dir, f"{CLASSES[c]}_examples.npy")):
                np.save(os.path.join(fold_dir, f"{CLASSES[c]}_examples.npy"), a[:8])
    if not xs:
        return np.zeros((0, size, size, 3), np.uint8), np.zeros(0, int), report
    return np.concatenate(xs), np.concatenate(ys), report


def _produce(todo, paths, labels, ids, needs, class_dir, sdcfg, cfg, fold, fold_dir, rp, seed_train, seed_sample,
             deadline, beat):
    lora_dir = os.path.join(fold_dir, "lora")
    log = f"fold{fold}"
    if not os.path.exists(os.path.join(lora_dir, LORA_FILE)):
        os.makedirs(lora_dir, exist_ok=True)
        _write_json(os.path.join(lora_dir, "train_images.json"), ids)        # the record of what the LoRA saw
        info = train_lora(paths, labels, sdcfg, lora_dir, seed_train, cfg.device, deadline, log, beat)
        if not info["finished"]:
            raise GenerationIncomplete(f"diffusion_sd {log}: LoRA training stopped at step {info['steps']} of "
                                       f"{sdcfg.train_steps} (deadline); run again to continue")
    train_sec = _read_json(os.path.join(lora_dir, "train.json")).get("seconds", 0.0)
    n_classes = max(1, sum(1 for c in range(C) if needs[c] > 0))
    pipe = sampling_pipeline(sdcfg, lora_dir, cfg.device)
    emb = prompt_embeddings(pipe, sdcfg, cfg.device)
    try:
        for c in todo:
            t1 = time.time()
            made, done = sample_class(pipe, emb, c, needs[c], sdcfg, seed_sample, class_dir(c), cfg.device,
                                      cfg.image_size, deadline, beat)
            report = _read_json(rp)
            entry = report.setdefault(CLASSES[c], {})
            entry.update(n_real=int((labels == c).sum()), n_generated=count_samples(class_dir(c)),
                         train_seconds=train_sec / n_classes,           # the LoRA is shared by the classes
                         sample_seconds=entry.get("sample_seconds", 0.0) + time.time() - t1)
            _write_json(rp, report)
            print(f"    diffusion_sd {log} {CLASSES[c]}: {made} images generated, "
                  f"{count_samples(class_dir(c))}/{needs[c]} stored", flush=True)
            if not done:
                raise GenerationIncomplete(f"diffusion_sd {log}: sampling stopped at the deadline "
                                           f"({CLASSES[c]} {count_samples(class_dir(c))}/{needs[c]}); run again to continue")
    finally:
        del pipe, emb
        _empty_gpu_cache()


# ======================================================================= timing
def benchmark(paths, labels, sdcfg, device, work_dir, train_steps=25, batches=3):
    """Measured speed on this device: LoRA training steps per second and sampled images per second
    (start-up excluded), and the peak GPU memory of both. Trains a throw-away LoRA in work_dir."""
    cuda = str(device).startswith("cuda")
    b = dataclasses.replace(sdcfg, train_steps=train_steps, checkpoint_every=10 ** 9)
    lora_dir = os.path.join(work_dir, "lora")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    info = train_lora(paths, labels, b, lora_dir, 0, device, log="benchmark")
    train_gb = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    pipe = sampling_pipeline(b, lora_dir, device)
    emb = prompt_embeddings(pipe, b, device)
    n = b.sample_batch_size
    generate(pipe, emb, 0, range(n), b, 0, device, 224)                      # start-up: not timed
    _sync(device)
    t = time.time()
    for i in range(1, batches + 1):
        generate(pipe, emb, i % C, range(i * n, (i + 1) * n), b, 0, device, 224)
    _sync(device)
    out = dict(train_steps_per_sec=info["steps_per_sec"], sample_images_per_sec=batches * n / (time.time() - t),
               train_peak_gb=train_gb, sample_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None)
    del pipe, emb
    _empty_gpu_cache()
    return out


def estimate_hours(n_images, sdcfg, train_steps_per_sec, sample_images_per_sec):
    """(LoRA hours, sampling hours) of one fold that needs n_images synthetic images."""
    return sdcfg.train_steps / train_steps_per_sec / 3600, n_images / sample_images_per_sec / 3600


# ======================================================================= command line
def main():
    """Train the LoRA and generate the images of the given folds, without training a classifier."""
    import argparse
    from config import Config
    from data import load_metadata, build_cache, make_folds, fold_splits
    cfg = Config()
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--data-dir", default=cfg.data_dir)
    ap.add_argument("--cache-dir", default=cfg.cache_dir)
    ap.add_argument("--folds", nargs="+", type=int, default=cfg.folds)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override a Config field")
    ap.add_argument("--sd-set", nargs="*", default=[], metavar="KEY=VALUE", help="override an SDConfig field")
    ap.add_argument("--no-quality", action="store_true", help="skip FID/KID/SSIM/LPIPS")
    ap.add_argument("--deadline-hours", type=float, default=0, help="stop (resumably) after this many hours (0 = none)")
    a = ap.parse_args()
    t_start = time.time()
    cfg.data_dir, cfg.cache_dir, cfg.device = a.data_dir, a.cache_dir, a.device
    for kv in a.set:
        k, v = kv.split("=", 1)
        old = getattr(cfg, k)
        setattr(cfg, k, v.lower() in ("1", "true", "yes") if isinstance(old, bool) else type(old)(v))
    sdcfg = sd_config_from(a.sd_set)
    meta = load_metadata(cfg.data_dir)
    images = build_cache(meta, cfg.cache_dir, cfg.image_size)
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    deadline = t_start + 3600 * a.deadline_hours if a.deadline_hours else None
    for k in a.folds:
        splits = fold_splits(meta, folds, k, cfg)
        try:
            x, y, _ = diffusion_sd_augmentation_for_fold(images, meta, splits, cfg, k, cfg.cache_dir, sdcfg,
                                                         compute_quality=not a.no_quality, deadline=deadline)
            from runinfo import code_digest
            _write_json(os.path.join(cfg.cache_dir, f"diffusion_sd_fold{k}", "ready.json"),    # read by pipeline.py
                        dict(fold=k, n_images=int(len(x)), synth_target_per_class=cfg.synth_target_per_class,
                             quality=not a.no_quality, code_sha256=code_digest(),
                             finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            print(f"fold {k}: {len(x)} synthetic images ready "
                  f"({ {CLASSES[c]: int((y == c).sum()) for c in range(C) if (y == c).any()} })", flush=True)
        except GenerationIncomplete as e:
            print(f"fold {k}: not finished: {e}", flush=True)
            break


if __name__ == "__main__":
    main()
