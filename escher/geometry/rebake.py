"""Texture re-parametrisation ("rebake") once the tile geometry is frozen.

The original code keeps the UVs of the reference square forever (UV: "FIXED"): when the
Orbifold Tutte Embedding stretches a triangle, its share of the texture is stretched with it,
so dilated areas of the tile get blurry and compressed areas waste texels.

Once the geometry is frozen, `rebake_texture` builds new UVs proportional to the tile's
positions (uniform texel density over the rendered tile) and resamples the current texture
onto them. The mesh, its constraints and the Tutte weights are untouched: only `uv` and the
texture map change, and the rendered image is the same up to resampling.

Pure torch + matplotlib (no nvdiffrast), so it runs and is tested on CPU.
"""

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.tri import Triangulation


def isotropic_uv(positions, margin=0.02):
    """Map 2D positions (V,2) to [0,1]^2 with one scale for both axes (no anisotropic stretch),
    centred, with a margin so that the mip pyramid does not mix the tile with the border."""
    positions = torch.as_tensor(positions, dtype=torch.float64)
    lo = positions.min(0).values
    hi = positions.max(0).values
    centre = (lo + hi) / 2
    span = (hi - lo).max()
    return (positions - centre) / span * (1 - 2 * margin) + 0.5


def triangle_stretch(uv, positions, faces, texture_res):
    """Per-triangle singular values of the Jacobian texel-space -> tile-space.

    Returns (smax, smin, area): tile length per texel along the most / least stretched direction,
    and the tile area of each triangle. smax / median(smax) > 1 means fewer texels than average
    along some direction (blur); < 1 means wasted texels."""
    uv = np.asarray(uv, dtype=np.float64) * texture_res
    P = np.asarray(positions, dtype=np.float64)
    T = np.asarray(faces)
    du = np.stack([uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]], axis=-1)  # F,2,2 (columns = edges)
    dp = np.stack([P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]], axis=-1)
    J = dp @ np.linalg.inv(du)  # tile = J @ texel
    s = np.linalg.svd(J, compute_uv=False)
    area = 0.5 * np.abs(np.linalg.det(dp))
    return s[:, 0], s[:, 1], area


def _dilate(tex, mask, iterations):
    """Fill texels outside the mask with the mean of their filled neighbours, ring by ring.
    tex: (1,C,H,W), mask: (1,1,H,W) float. Avoids dark seams through bilinear/mip filtering."""
    kernel = torch.ones(1, 1, 3, 3, dtype=tex.dtype)
    C = tex.shape[1]
    for _ in range(iterations):
        if bool(mask.all()):
            break
        num = F.conv2d(tex * mask, kernel.expand(C, 1, 3, 3), padding=1, groups=C)
        den = F.conv2d(mask, kernel, padding=1)
        grow = (den > 0) & (mask == 0)
        tex = torch.where(grow, num / den.clamp(min=1), tex)
        mask = torch.where(grow, torch.ones_like(mask), mask)
    if not bool(mask.all()):
        # whatever is left (far from the tile) gets the mean colour of the tile
        mean = (tex * mask).sum((2, 3), keepdim=True) / mask.sum().clamp(min=1)
        tex = torch.where(mask > 0, tex, mean.expand_as(tex))
    return tex


@torch.no_grad()
def rebake_texture(texture, old_uv, faces, positions, resolution, margin=0.02, supersample=2, dilate=32):
    """Resample `texture` from the old UVs onto UVs proportional to `positions`.

    Args:
        texture: (1,H,W,C) texture map, in the layout used by nvdiffrast (u -> width, v -> height).
        old_uv: (V,2) current UVs in [0,1].
        faces: (F,3) triangles.
        positions: (V,2) tile positions the texture density should be uniform over
            (the mapped vertices, after the global affine map, i.e. what is rendered).
        resolution: side of the new square texture map.
        supersample: computes at supersample*resolution then average-pools (anti-aliasing where the
            old texture was compressed, i.e. where it had more texels than the new map).
        dilate: rings of padding grown around the tile.

    Returns:
        new_texture: (1,resolution,resolution,C), new_uv: (V,2) float32, coverage: fraction of the
        new map covered by the tile.
    """
    device = texture.device
    old_uv = torch.as_tensor(old_uv).detach().cpu().double().reshape(-1, 2)
    faces_np = np.asarray(torch.as_tensor(faces).cpu(), dtype=np.int64)
    new_uv = isotropic_uv(torch.as_tensor(positions).detach().cpu().reshape(-1, 2)[:, :2], margin)

    R = resolution * supersample
    centres = (np.arange(R) + 0.5) / R
    gu, gv = np.meshgrid(centres, centres)  # gu varies along width (u), gv along height (v)

    # Locate every texel centre of the new map in the mesh laid out at new_uv, and get its
    # barycentric coordinates there: linear interpolation of the old UVs.
    tri = Triangulation(new_uv[:, 0].numpy(), new_uv[:, 1].numpy(), faces_np)
    finder = tri.get_trifinder()
    face_id = finder(gu.ravel(), gv.ravel())
    inside = face_id >= 0
    fi = face_id[inside]
    a, b, c = (new_uv.numpy()[faces_np[fi, k]] for k in range(3))
    p = np.stack([gu.ravel()[inside], gv.ravel()[inside]], axis=1)
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    l1 = (d11 * d20 - d01 * d21) / den
    l2 = (d00 * d21 - d01 * d20) / den
    l0 = 1 - l1 - l2
    ouv = old_uv.numpy()
    src = l0[:, None] * ouv[faces_np[fi, 0]] + l1[:, None] * ouv[faces_np[fi, 1]] + l2[:, None] * ouv[faces_np[fi, 2]]

    # Sample the old texture at those UVs (bilinear). grid_sample: x -> width, y -> height, in [-1,1].
    tex = texture.detach().float().cpu().permute(0, 3, 1, 2)  # 1,C,H,W
    grid = torch.from_numpy(src * 2 - 1).float().view(1, 1, -1, 2)
    samples = F.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]  # C,N

    C = tex.shape[1]
    out = torch.zeros(1, C, R * R)
    mask = torch.zeros(1, 1, R * R)
    idx = torch.from_numpy(np.nonzero(inside)[0])
    out[0, :, idx] = samples
    mask[0, 0, idx] = 1
    out = out.view(1, C, R, R)
    mask = mask.view(1, 1, R, R)

    if supersample > 1:
        # mask-weighted average, so border texels are not darkened by the empty outside
        out = F.avg_pool2d(out * mask, supersample) / F.avg_pool2d(mask, supersample).clamp(min=1e-8)
        mask = (F.avg_pool2d(mask, supersample) > 0).float()
    coverage = mask.mean().item()
    out = _dilate(out, mask, dilate)

    new_texture = out.permute(0, 2, 3, 1).contiguous().to(device=device, dtype=texture.dtype)
    return new_texture, new_uv.float(), coverage
