"""
Learn a new token (textual inversion) from a few photos, to use as a PROMPT in escher.main.

    python -m escher.train_textual_inversion \
        --data_dir photos/my_cat \
        --token "<my-cat>" --init_token cat \
        --output_dir textual_inversion/my_cat

Then:
    python -m escher.main TEXTUAL_INVERSION=True \
        TEXTUAL_INVERSION_PATH=textual_inversion/my_cat/learned_embeds.safetensors \
        PROMPT="A professional cartoon of a <my-cat>, a masterpiece" OUTPUT_DIR=output/my_cat

Only the embedding of the new token is trained; the rest of Stable Diffusion is frozen.
3-5 photos of the same subject (different angles/backgrounds) work best; 1 photo also works but overfits.
"""

import argparse
import os
import random

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from safetensors.torch import save_file
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

TEMPLATES = [
    "a photo of a {}",
    "a rendering of a {}",
    "a cropped photo of the {}",
    "the photo of a {}",
    "a photo of a clean {}",
    "a close-up photo of a {}",
    "a bright photo of the {}",
    "a good photo of a {}",
    "a photo of one {}",
    "a rendition of the {}",
    "an illustration of a {}",
    "a drawing of a {}",
]
STYLE_TEMPLATES = [
    "a painting in the style of {}",
    "a rendering in the style of {}",
    "an illustration in the style of {}",
    "a picture in the style of {}",
    "a drawing in the style of {}",
]


def load_images(data_dir, resolution):
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    paths = sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(exts))
    assert paths, f"No images found in {data_dir}"
    tf = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(resolution),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    images = [Image.open(p).convert("RGB") for p in paths]
    print(f"Loaded {len(images)} images from {data_dir}")
    return images, tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="folder with 1-10 photos of the subject")
    parser.add_argument("--token", required=True, help='new placeholder token, e.g. "<my-cat>"')
    parser.add_argument("--init_token", required=True, help="existing single word close to the subject, e.g. cat")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", default="sd2-community/stable-diffusion-2-1-base")
    parser.add_argument("--style", action="store_true", help="learn a style instead of an object")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda"
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float16).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.model, subfolder="unet", torch_dtype=torch.float16).to(device)
    scheduler = DDPMScheduler.from_pretrained(args.model, subfolder="scheduler")
    unet.enable_gradient_checkpointing()
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    # Add the new token, initialised from init_token.
    assert tokenizer.add_tokens(args.token) == 1, f"Token {args.token} already exists, pick another one"
    init_ids = tokenizer.encode(args.init_token, add_special_tokens=False)
    assert len(init_ids) == 1, f"--init_token must be a single token, got {len(init_ids)} for {args.init_token!r}"
    token_id = tokenizer.convert_tokens_to_ids(args.token)
    text_encoder.resize_token_embeddings(len(tokenizer))
    embeddings = text_encoder.get_input_embeddings().weight
    with torch.no_grad():
        embeddings[token_id] = embeddings[init_ids[0]].clone()
    original_embeddings = embeddings.detach().clone()

    # Freeze everything in the text encoder except the token embedding table.
    text_encoder.requires_grad_(False)
    text_encoder.get_input_embeddings().requires_grad_(True)
    text_encoder.gradient_checkpointing_enable()
    text_encoder.train()
    optimizer = torch.optim.AdamW(text_encoder.get_input_embeddings().parameters(), lr=args.lr, weight_decay=0.0)

    images, tf = load_images(args.data_dir, args.resolution)
    templates = STYLE_TEMPLATES if args.style else TEMPLATES
    keep = torch.ones(len(tokenizer), dtype=torch.bool, device=device)
    keep[token_id] = False

    def save(name):
        learned = text_encoder.get_input_embeddings().weight[token_id].detach().float().cpu()
        save_file({args.token: learned.unsqueeze(0)}, os.path.join(args.output_dir, name))

    for step in tqdm(range(args.steps)):
        batch = torch.stack([tf(random.choice(images)) for _ in range(args.batch_size)]).to(device, torch.float16)
        prompts = [random.choice(templates).format(args.token) for _ in range(args.batch_size)]
        ids = tokenizer(
            prompts, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt"
        ).input_ids.to(device)

        with torch.no_grad():
            latents = vae.encode(batch).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device)
        noisy = scheduler.add_noise(latents, noise, t)

        with torch.autocast("cuda", dtype=torch.float16):
            enc = text_encoder(ids)[0]
            pred = unet(noisy, t, enc).sample
        if scheduler.config.prediction_type == "v_prediction":
            target = scheduler.get_velocity(latents, noise, t)
        else:
            target = noise
        loss = F.mse_loss(pred.float(), target.float())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():  # only the new token is allowed to change
            text_encoder.get_input_embeddings().weight[keep] = original_embeddings[keep]

        if step % 100 == 0:
            tqdm.write(f"step {step} loss {loss.item():.4f}")
        if (step + 1) % 500 == 0:
            save(f"learned_embeds-{step + 1}.safetensors")

    save("learned_embeds.safetensors")
    print(f"Saved {os.path.join(args.output_dir, 'learned_embeds.safetensors')} (token {args.token})")


if __name__ == "__main__":
    main()
