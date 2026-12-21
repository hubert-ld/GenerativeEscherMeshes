"""Zoomed views of the tile for the guidance model (texture fine-tuning at higher effective resolution).

Every rendering is seen by Stable Diffusion at RENDERER_IMAGE_DIM (512) pixels, and CROP_RENDERINGS fits the whole
tile in that window. A texture finer than ~512 texels across the tile therefore gets no coherent gradient, whatever
TEXTURE_RES is. Rendering sub-windows of the tile, magnified by a factor z, gives the guidance z^2 times more pixels
per unit of tile area. The views are made by an affine map of the vertices in clip space before rasterisation (the
renderer uses identity mv/proj matrices), so the texture is sampled at the full rendering resolution: this is a real
zoom, not an upsampled crop.
"""
from typing import Optional, Sequence, Tuple

import torch

CROP_MARGIN = 1.1  # same margin as escher/rendering/crop_rendering.py


def fit_to_view(xy: torch.Tensor) -> torch.Tensor:
    """Map 2D points so that their bounding square (with the crop margin) is [-1, 1]^2, like CROP_RENDERINGS."""
    lo = xy.min(dim=0).values
    hi = xy.max(dim=0).values
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo).max() * CROP_MARGIN
    return (xy - center) / half


def zoom_views(
    batch_vertices: torch.Tensor,
    n_zoom: int,
    zoom_range: Sequence[float] = (2.0, 4.0),
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace the last n_zoom views of the batch by zoomed views.

    batch_vertices: (B, V, 3) clip-space vertices from vertex_augmentation (z = 1).
    Each zoomed view is first fitted to the window (as the crop does), then magnified by a factor drawn uniformly
    in zoom_range around a random vertex, so that the window always shows part of the tile.
    Returns (new batch, zoom factors (n_zoom,)). The first B - n_zoom views are unchanged.
    """
    B, V, _ = batch_vertices.shape
    if n_zoom <= 0:
        return batch_vertices, batch_vertices.new_zeros(0)
    assert n_zoom < B, "keep at least one full view of the tile"
    zmin, zmax = float(zoom_range[0]), float(zoom_range[1])
    assert 1.0 <= zmin <= zmax, "zoom factors must be >= 1"
    gen_device = generator.device if generator is not None else "cpu"
    u = torch.rand(n_zoom, generator=generator, device=gen_device).to(batch_vertices.device)
    factors = zmin + (zmax - zmin) * u
    idx = torch.randint(V, (n_zoom,), generator=generator, device=gen_device).to(batch_vertices.device)
    out = [batch_vertices[: B - n_zoom]]
    for k in range(n_zoom):
        v = batch_vertices[B - n_zoom + k]
        xy = fit_to_view(v[:, :2])
        xy = (xy - xy[idx[k]].detach()) * factors[k]
        out.append(torch.cat([xy, v[:, 2:]], dim=1).unsqueeze(0))
    return torch.cat(out, dim=0), factors
