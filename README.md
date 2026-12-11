# Generative Escher Meshes, in colour

This is a fork of [**Generative Escher Meshes**](https://github.com/ThibaultGROUEIX/GenerativeEscherMeshes)
(Noam Aigerman and Thibault Groueix, SIGGRAPH 2024, [paper](https://arxiv.org/abs/2309.14564),
[website](https://imagine.enpc.fr/~groueixt/escher)). All credit for the method and the original code goes to
the authors. The original README, with installation and usage, is in [README_original.md](README_original.md).

The paper produces **greyscale** tiles: Score Distillation Sampling (SDS) at the very high guidance scale it needs
(CFG 100) over-saturates colours (§3.4 and Fig. 12 of the paper). This fork adds a few options to get **colour
tiles**, and the results of a small study made as a student project for the course *Geometry Processing and
Geometric Deep Learning* (MVA master, ENS Paris-Saclay, 2026-2027).

**Main finding: freeze the shape, then colour.** Changing the distillation loss or bounding the chroma is not
enough when shape and colour are optimised together. Colourising a finished greyscale tile with its geometry
frozen works, even with the original SDS loss at CFG 100, and takes about 4 times less compute than a full run.

![Colourisations of a greyscale flower tile](docs/figures/colourisations.jpg)

*Colourisations of the greyscale flower tile (frozen geometry, 2000 steps). Rows: SDS (s=100), NFSD, SDS-Bridge,
APG (s=100), SDS (s=7.5). Columns: rendered tile, texture in UV space, 5×5 tiling.*

## What this fork adds

All new options are OmegaConf keys in [`escher/configs/base.yaml`](escher/configs/base.yaml) and can be set on the
command line. **With the default values, the behaviour is the same as the original code.**

| Key | Values | Role |
|---|---|---|
| `LOSS` | `sds` (default), `csd`, `nfsd`, `bridge`, `apg` | distillation loss |
| `LOSS_COLOR`, `GUIDANCE_SCALE_COLOR` | loss name, float | loss and guidance scale used from `COLOR_FROM_STEP` on |
| `TEXTURE_PARAM` | `rgb` (default), `lumchroma` | texture parametrisation (see below) |
| `CHROMA_RES`, `CHROMA_MAX`, `LR_CHROMA` | 128, 0.3, 1e-2 | chroma map resolution, bound and learning rate |
| `COLOR_FROM_STEP` | int | with `lumchroma`, chroma is forced to 0 before this step |
| `INIT_FROM_PKL` | path to a `results.pkl` | colourise a finished run: geometry frozen from step 0, texture only |
| `SRC_PROMPT_NFSD`, `SRC_PROMPT_BRIDGE` | text | negative / source prompts of NFSD and SDS-Bridge |
| `APG_ETA`, `APG_NORM_THRESHOLD` | 0, 0 | APG parameters |
| `CHECKPOINT_FREQ` | 200 | checkpoint every N steps; relaunching the same command resumes the run (0 disables) |
| `TEXTUAL_INVERSION_PATH` | path | learned embedding for `TEXTUAL_INVERSION=True` (was hard-coded) |

**Distillation losses** ([`escher/guidance/sd.py`](escher/guidance/sd.py), `compute_grad_variant`). All keep the
SDS weighting w(t) = 1 − ᾱ_t. With ε_c, ε_u the conditional and unconditional noise predictions and s the guidance scale:

| Loss | Gradient (up to w(t)) | Reference |
|---|---|---|
| SDS | ε_c + s(ε_c − ε_u) − ε | Poole et al., DreamFusion (2022) |
| CSD | s(ε_c − ε_u) | Yu et al., *Classifier Score Distillation* (2023) |
| NFSD | δ_D + s(ε_c − ε_u), δ_D = ε_u if t < 200, else ε_u − ε_neg | Katzir et al., *Noise-Free Score Distillation*, ICLR 2024 |
| SDS-Bridge | s(ε_c − ε_src) | McAllister et al., *Score Distillation as a Bridge*, NeurIPS 2024 |
| APG | SDS whose CFG update, in x₀ space, loses its component parallel to the conditional prediction | Sadat et al., *APG*, ICLR 2025 |

**Luminance/chroma texture** (`TEXTURE_PARAM=lumchroma`, in [`escher/main.py`](escher/main.py)). The texture is a
full-resolution luminance Y (exactly the greyscale parameter of the paper) plus a low-resolution chroma (Cb, Cr),
bounded by `CHROMA_MAX · tanh(θ)` and upsampled bilinearly, converted to RGB with full-range BT.601 YCbCr. The chroma
cannot add high-frequency colour noise, and θ = 0 gives back the greyscale texture.

**Two-stage colourisation** (`INIT_FROM_PKL`). Stage 1 is the paper's recipe (greyscale, SDS, CFG 100, 7000 steps).
Stage 2 loads the geometry and texture of the finished run, freezes the geometry and optimises only the texture.

**Small changes to the original code**
- The texture is now clipped to [0, 1] in the texture-only phase too (the clip was inside the
  `iter < ONLY_TEXTURE_FROM_THIS_POINT` block).
- Texture drop is disabled once the geometry is frozen (`NO_TEXTURE_DROP_WHEN_FROZEN`): it only trains the silhouette.
- A colour tiling is rendered as is, instead of tinting each copy of the tile (`color_strategy="PERIODIC"`).
- `stabilityai/stable-diffusion-2-1-base` can no longer be downloaded from the Hugging Face Hub: the default model is
  now the [`sd2-community/stable-diffusion-2-1-base`](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) mirror.
- Runs can be resumed from checkpoints, and a finished run writes a `DONE` file and is skipped when relaunched.
- [`escher/train_textual_inversion.py`](escher/train_textual_inversion.py) learns a token from a few photos, to use with
  `TEXTUAL_INVERSION_PATH`.
- [`tools/rerender_tiling.py`](tools/rerender_tiling.py) re-renders a colour tiling from a `results.pkl`.

## Usage

Install as in [README_original.md](README_original.md) (Linux, NVIDIA GPU, CUDA and nvdiffrast). Then, for example:

```bash
# 1. Greyscale run, as in the paper
python -m escher.main OUTPUT_DIR=out/flower TILING_TYPE=OrbifoldIII \
  PROMPT="A beautiful illustration of a flower, a masterpiece"

# 2. Colourisation of that run with SDS-Bridge (geometry frozen, 2000 steps)
python -m escher.main OUTPUT_DIR=out/flower_bridge TILING_TYPE=OrbifoldIII \
  PROMPT="A beautiful illustration of a flower, a masterpiece" \
  INIT_FROM_PKL=out/flower/results.pkl TEXTURE_PARAM=lumchroma N_STEPS=2000 \
  LOSS=bridge GUIDANCE_SCALE=7.5
```

`TILING_TYPE` must match the greyscale run (the mesh is checked); the prompt is usually the same. For the original SDS loss in stage 2,
drop `LOSS` and `GUIDANCE_SCALE`.

## Results

16 new runs on school GPUs (RTX 4000 Ada, A4000, RTX 2000 Ada): 3 full runs of 7000 steps (about 2 h 15 each) and
13 colourisations of 2000 steps (about 30 min each), on 4 subjects. One seed per setting: small differences between
losses are not significant.

### Full runs: the paper's failure is reproduced, and colour changes the shape

![Full runs](docs/figures/full_runs.jpg)

*Full runs, same prompt and seed. Rows: greyscale reference, RGB + SDS, RGB + APG, lum/chroma + SDS.
Columns: rendered tile, texture in UV space, 5×5 tiling.*

- **RGB + SDS** reproduces Fig. 12 of the paper: fluorescent magenta and yellow-green, mean HSV saturation 0.81,
  65 % of texels above 0.8.
- **APG**, a guidance designed against over-saturation, changes almost nothing.
- **Bounding the chroma** makes it less garish, but the chroma sticks to its bound: the push towards saturation is
  still there, it is only cut by the `tanh`.
- **Colour changes the geometry.** All three colour runs converge to the same round "clipart" flower, while the
  greyscale run gives a drawn magnolia. The shape is decided in the first 200 steps:

![Evolution of full runs](docs/figures/evolution_full_runs.jpg)

*Rendered tile at steps 0, 200, 400, 1000, 2000, 4000 and 6600 (same rows as above).*

### Colourisation: freezing the shape is what matters

![Final colourfulness](docs/figures/colourfulness_bars.png)

*Final colourfulness of the texture (Hasler and Süsstrunk, 2003; above 109 is "extremely colourful"). All full runs
are above all colourisations, whatever the loss.*

- **The original SDS loss at CFG 100 is enough** once the shape is frozen (colourfulness 110, chroma inside its bound).
- **SDS-Bridge** gives the most realistic colours and is the only variant that really changes the drawing.
  **NFSD** changes almost nothing. **APG** surprisingly *increases* saturation in colourisation.
  A **low CFG** (s = 7.5) gives a flat, blurry pastel image.
- Even a **free RGB** texture stays in a reasonable range once the geometry is frozen (colourfulness 147 versus 189
  for the full RGB run): the bounded chroma only tunes the intensity.

![Ablations](docs/figures/ablations.jpg)

*SDS colourisation of the flower. Rows: lum/chroma with c_max = 0.3, lum/chroma with c_max = 0.5, free RGB.*

![Colourfulness during optimisation](docs/figures/colourfulness_curves.png)

*Colourfulness of the texture during optimisation (every 200 steps). Colourisations rise fast during the first
600 steps, then slowly: 2000 steps also act as early stopping.*

### Other subjects

| Soldier (greyscale, SDS, Bridge) | Christ (greyscale, SDS, Bridge) | Mammoth (greyscale, SDS) |
|:-:|:-:|:-:|
| ![Soldier](docs/figures/soldier.jpg) | ![Christ](docs/figures/christ.jpg) | ![Mammoth](docs/figures/mammoth.jpg) |

The greyscale tilings of the first row are rendered as in the paper, with one tint per copy.

### Limits

- One seed per setting, and ablations on a single prompt.
- The metrics measure colour, not plausibility: no CLIP score or user study.
- Colourisations are not fully converged after 2000 steps.
- CSD and `COLOR_FROM_STEP` are implemented but were not tested on their own.

## License

The original code is released under the **Adobe Research License** ([license.txt](license.txt)): noncommercial
research and teaching use only. This fork and its modifications are distributed under the same terms.

## Citation

Please cite the original paper:

```bibtex
@inproceedings{aigerman2024escher,
  title     = {Generative Escher Meshes},
  author    = {Aigerman, Noam and Groueix, Thibault},
  booktitle = {SIGGRAPH Conference Papers},
  year      = {2024}
}
```
