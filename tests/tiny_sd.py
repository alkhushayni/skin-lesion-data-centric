"""A tiny Stable-Diffusion-shaped pipeline with random weights, for tests only (no download, runs on CPU).

It has the classes of the real pipeline (UNet2DConditionModel with cross-attention, AutoencoderKL, CLIP text
encoder and tokenizer, the Stable Diffusion noise schedule), so diffusion_sd.py runs the same code on it as
on Stable Diffusion 1.5; only the sizes differ (32 px images, 16 x 16 latents). The images are noise.

    python tests/tiny_sd.py <folder>      # write the pipeline; use it with --sd-set base_model=<folder>
"""
import json
import os
import string
import sys
import tempfile

import torch

RESOLUTION = 32                      # the VAE below halves once: 16 x 16 latents


def make_tiny_pipeline(seed=0):
    from diffusers import AutoencoderKL, PNDMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        unet = UNet2DConditionModel(sample_size=RESOLUTION // 2, in_channels=4, out_channels=4, layers_per_block=1,
                                    block_out_channels=(32, 64), norm_num_groups=8, attention_head_dim=8,
                                    down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                    up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32)
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(16, 32),
                            down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                            norm_num_groups=8, sample_size=RESOLUTION)
        letters = list(string.ascii_lowercase)
        tokens = ["<|startoftext|>", "<|endoftext|>"] + letters + [c + "</w>" for c in letters]
        d = tempfile.mkdtemp()                              # vocabulary files: works with transformers 4 and 5
        json.dump({t: i for i, t in enumerate(tokens)}, open(os.path.join(d, "vocab.json"), "w"))
        open(os.path.join(d, "merges.txt"), "w").write("#version: 0.2\n")
        tokenizer = CLIPTokenizer(os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt"), model_max_length=24)
        text = CLIPTextModel(CLIPTextConfig(vocab_size=len(tokens), hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=24,
                                            bos_token_id=0, eos_token_id=1, pad_token_id=1, projection_dim=32))
    finally:
        torch.random.set_rng_state(state)
    scheduler = PNDMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                              num_train_timesteps=1000, skip_prk_steps=True, steps_offset=1)   # as Stable Diffusion 1.5
    return StableDiffusionPipeline(vae=vae, text_encoder=text, tokenizer=tokenizer, unet=unet, scheduler=scheduler,
                                   safety_checker=None, feature_extractor=None, requires_safety_checker=False)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "tiny_sd"
    make_tiny_pipeline().save_pretrained(out)
    print(f"tiny pipeline written to {out}")
