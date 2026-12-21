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

![A zoo of colour Escher tilings](docs/figures/zoo/zoo_grid.jpg)

*14 animals, each a greyscale run of the paper (7000 steps) colourised with its shape frozen (2000 steps, SDS at
CFG 100, rebaked texture and zoomed views). See [Benchmark zoo](#benchmark-zoo).*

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
| `REBAKE_AT_FREEZE`, `REBAKE_RES`, `REBAKE_MARGIN` | False, null (2048), 0.02 | re-parametrise the texture on the frozen tile (see below): before step 0 with `INIT_FROM_PKL`, else at `ONLY_TEXTURE_FROM_THIS_POINT` |
| `REBAKE_STRETCH`, `REBAKE_MAX` | 0 (off), 2 | also rebake while the shape moves, when the fixed UVs make the tile this much blurrier than uniform UVs |
| `TEXTURE_RES` | null | side of the texture map (null = original size) |
| `SPARSE_SOLVER` | False | sparse LU for the OTE system instead of the dense solve (same result, needed for fine meshes) |
| `REMESH_AT`, `REMESH_RES`, `REMESH_FIT_ITERS` | [], [], 100 | coarse-to-fine: refine the square mesh at these steps (see below) |
| `ZOOM_VIEWS`, `ZOOM_RANGE`, `ZOOM_FROM_STEP`, `ZOOM_PROMPT` | 0, [2, 4], null, null | zoomed views of the tile for the guidance (see below) |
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

**Texture rebake on the frozen tile** (`REBAKE_AT_FREEZE`, [`escher/geometry/rebake.py`](escher/geometry/rebake.py)).
The original code keeps the UVs of the reference square: when the Tutte embedding stretches a triangle, its share of
the texture is stretched too, so dilated parts of the tile are blurry and compressed parts waste texels (the
*"continuously remesh"* item of the original README). Once the geometry is frozen, the UVs are set proportional to the
rendered tile (one scale for both axes, so the texel density is uniform) and the texture of the finished run is
resampled onto them (2× supersampling, padding grown around the tile). The mesh, the orbifold constraints and the
Tutte weights are untouched. The texel density before and after is written to `rebake.json`, and
[`tools/stretch_stats.py`](tools/stretch_stats.py) measures it for any `results.pkl` without a GPU.
In a full run, `REBAKE_AT_FREEZE=True` rebakes at `ONLY_TEXTURE_FROM_THIS_POINT` (set it below `N_STEPS`, e.g. 5000 of
7000), and `REBAKE_STRETCH=2` adds rebakes during the geometry phase when the blur exceeds 2 (`rebake.jsonl` logs them).
On the four greyscale runs of this repository, the fixed UVs make the most stretched part of the tile about 10× blurrier
than a uniform parametrisation, and 66 to 83 % of the tile area more than 1.5× blurrier.

**Coarse-to-fine remeshing** (`REMESH_AT`, [`escher/geometry/remesh.py`](escher/geometry/remesh.py)). At the given
steps the square reference mesh is rebuilt at a finer resolution (the orbifold constraints are rebuilt by the same code,
so the sides stay paired), the current tile and its UVs are transferred to the new vertices by barycentric interpolation,
and new edge weights are fitted so that the new Tutte embedding reproduces the tile: cotangent weights of the tile as a
start (exact for interior vertices when positive), then `REMESH_FIT_ITERS` Adam steps on the position error. 50 → 100
reproduces the tile within 3·10⁻⁴ of its size in 100 steps. The global affine map and its optimiser state are kept; the
new weights start a fresh Adam state. A colourisation (`INIT_FROM_PKL`) of a remeshed run rebuilds the mesh at the
resolution of the `results.pkl`.

**Zoomed views** (`ZOOM_VIEWS`, [`escher/geometry/zoom.py`](escher/geometry/zoom.py)). Stable Diffusion sees every
rendering at 512×512, with the whole tile in the window (`CROP_RENDERINGS`), so texture detail finer than about 512
texels across the tile gets no coherent gradient: once the texel density is uniform, a larger texture alone does not
make the tile sharper. With `ZOOM_VIEWS=k`, the last k renderings of the batch show a sub-window of the tile magnified
by a factor drawn in `ZOOM_RANGE`, centred on a random vertex. The zoom is an affine map of the clip-space vertices
before rasterisation, so the texture is sampled at the full rendering resolution and the guidance sees z² more pixels
per unit of tile area. The other renderings keep the whole tile for global coherence. Zoomed views start at
`ZOOM_FROM_STEP` (by default the geometry freeze, i.e. from the start of a colourisation), and can use their own prompt
(`ZOOM_PROMPT`, e.g. `"close-up detail of ..."`). Only single-prompt runs are supported.

**Sparse OTE solver** (`SPARSE_SOLVER`, [`escher/OTE/core/sparse_solve.py`](escher/OTE/core/sparse_solve.py)). The
original code solves the KKT system densely (O(n³)): fine at 50×50, too slow beyond. The sparse path factorises it
with SuperLU and back-propagates with the adjoint method; it matches the dense solve to 10⁻¹⁵ (values and gradients)
and takes 0.2 s instead of 0.6 s at 50×50 on CPU, 0.3 s at 100×100.

**Tests.** `python -m pytest tests/` runs the CPU-only unit tests (`test_core_*.py` for the original code,
`test_rebake.py`, `test_remesh.py`, `test_sparse_solve.py`, `test_main_remesh_rebake.py`, `test_stretch_stats.py` and `test_zoom.py` for the
rebake, remeshing and zoomed views). GPU-only dependencies such as nvdiffrast or diffusers are stubbed when missing (see
[`tests/conftest.py`](tests/conftest.py) and [`tests/_core_helpers.py`](tests/_core_helpers.py)); they also run on
every push ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)). On a GPU machine,
[`tools/smoke_gpu.sh`](tools/smoke_gpu.sh) runs a few real optimisation steps per tiling.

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

To colourise on a rebaked texture (uniform texel density, 2048²), add `REBAKE_AT_FREEZE=True` to command 2.
A full run with remeshing and rebake:

```bash
python -m escher.main OUTPUT_DIR=out/flower_fine TILING_TYPE=OrbifoldIII \
  PROMPT="A beautiful illustration of a flower, a masterpiece" \
  SPARSE_SOLVER=True REMESH_AT=[2000] REMESH_RES=[100] \
  REBAKE_STRETCH=2 REBAKE_AT_FREEZE=True ONLY_TEXTURE_FROM_THIS_POINT=5000
```

`TILING_TYPE` must match the greyscale run (the mesh is checked); the prompt is usually the same. For the original SDS loss in stage 2,
drop `LOSS` and `GUIDANCE_SCALE`.

## Results

### Benchmark zoo

14 animals, one seed each, prompt `"A beautiful illustration of {animal}, cartoon like"`. Each one is a greyscale run
with the paper's recipe (SDS, CFG 100, 7000 steps), then a colourisation of that run with the shape frozen
(`INIT_FROM_PKL`, lum/chroma texture, SDS at CFG 100, 2000 steps, `REBAKE_AT_FREEZE=True`, `ZOOM_VIEWS=3` with
`ZOOM_PROMPT="close-up detail of ..."`). Tilings: OrbifoldIII (cat, owl, lizard, turtle, lion, penguin, rabbit, octopus,
butterfly), OrbifoldIIHybrid (elephant, giraffe, frog), Torus (fish, horse). 32 runs in total on RTX 4000 Ada GPUs,
all of which converged; the grid at the top of this page shows every result, with no selection.

**Six of the best, step by step.** The geometry is the tile mesh found by the greyscale run. The texture is
stored in UV space: after the rebake, its UVs are proportional to the tile, so every texel covers the same area.
The single tile is rendered from that texture at 2048², and the tiling repeats it with the symmetries of the orbifold.

![Geometry, texture, tile and tiling for six animals](docs/figures/zoo/showcase.jpg)

**How a tiling is made.** The paper's run finds the shape in greyscale (each copy gets a random tint, as in the
paper), then the colourisation keeps the shape and paints it. One frame every 1000 steps of the greyscale run, then
every 500 steps of the colourisation.

| Lion | Penguin | Fish |
|:-:|:-:|:-:|
| ![Lion](docs/figures/zoo/evolution_lion.gif) | ![Penguin](docs/figures/zoo/evolution_penguin.gif) | ![Fish](docs/figures/zoo/evolution_fish.gif) |
| **Lizard** | **Turtle** | **Frog** |
| ![Lizard](docs/figures/zoo/evolution_lizard.gif) | ![Turtle](docs/figures/zoo/evolution_turtle.gif) | ![Frog](docs/figures/zoo/evolution_frog.gif) |

**One tile, several views.** From left to right: the greyscale tiling of the paper's run, the colour tile alone,
the 5×5 tiling and the 20×20 tiling.

![Representations of the lion tile](docs/figures/zoo/representations_lion.jpg)

**Building the plane.** Copies of the tile are placed one by one with the orbifold's symmetries.

| Lion (OrbifoldIII) | Fish (Torus) | Frog (OrbifoldIIHybrid) |
|:-:|:-:|:-:|
| ![Lion](docs/figures/zoo/build_lion.gif) | ![Fish](docs/figures/zoo/build_fish.gif) | ![Frog](docs/figures/zoo/build_frog.gif) |

**Rebake and zoomed views make the tile sharper.** Four animals were also colourised without them (same recipe
otherwise). Sharpness is the mean gradient of the 5×5 tiling, colourfulness is Hasler and Süsstrunk's metric.

| Animal | Sharpness, plain → rebake + zoom | HSV saturation | Colourfulness |
|:-|:-:|:-:|:-:|
| Butterfly | 0.050 → 0.087 (+74 %) | 0.70 → 0.58 | 117 → 105 |
| Elephant | 0.065 → 0.138 (+112 %) | 0.45 → 0.41 | 83 → 71 |
| Giraffe | 0.060 → 0.100 (+67 %) | 0.56 → 0.56 | 90 → 89 |
| Octopus | 0.070 → 0.108 (+54 %) | 0.55 → 0.50 | 100 → 91 |

The details get much sharper, and the colours become about 10 % less vivid. Each comes from one seed.

### Colourisation study

The rest of this section is the study that led to the recipe above.

16 new runs on school GPUs (RTX 4000 Ada, A4000, RTX 2000 Ada): 3 full runs of 7000 steps (about 2 h 15 each) and
13 colourisations of 2000 steps (about 30 min each), on 4 subjects. One seed per setting: small differences between
losses are not significant.

#### Full runs: the paper's failure is reproduced, and colour changes the shape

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

#### Colourisation: freezing the shape is what matters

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

#### Other subjects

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
