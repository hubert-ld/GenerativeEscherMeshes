"""Texel density of finished runs: how much the frozen UVs stretch the texture over the rendered tile.

For each triangle, the Jacobian texel-space -> tile-space (after the global affine map) gives the tile length
covered by one texel (largest singular value). A uniform parametrisation has the same value everywhere; the
original code (UVs of the reference square) does not, which blurs the dilated parts of the tile.
This is what REBAKE_AT_FREEZE fixes. No GPU needed (torch, numpy, matplotlib).

Usage (from the repository root):
    python tools/stretch_stats.py <results.pkl> [<results.pkl> ...]
"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from escher.geometry.rebake import isotropic_uv, triangle_stretch  # noqa: E402

for pkl in sys.argv[1:]:
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    V = np.asarray(d["V"], dtype=np.float64)[:, :2]
    R = np.asarray(d["R"], dtype=np.float64)
    P = V @ R.T  # GlobalDeformation.map: what is rendered
    T = np.asarray(d["T"])
    res = np.asarray(d["texture"]).shape[-1]
    s_old, s_old_min, area = triangle_stretch(np.asarray(d["UV"]), P, T, res)
    s_new, _, _ = triangle_stretch(isotropic_uv(P).numpy(), P, T, res)
    w = area / area.sum()
    blurry = (w * (s_old > 1.5 * s_new[0])).sum()
    print(f"{pkl}\n  texture {res}^2, tile length per texel (fixed UV): median {np.median(s_old):.2e}, "
          f"p95 {np.percentile(s_old, 95):.2e}, max {s_old.max():.2e}; max/min {s_old.max() / s_old.min():.1f}, "
          f"anisotropy max {(s_old / s_old_min).max():.1f}\n"
          f"  rebaked at the same resolution: {s_new[0]:.2e} everywhere; "
          f"worst triangle {s_old.max() / s_new[0]:.1f}x blurrier than rebaked; "
          f"{100 * blurry:.0f}% of the tile area more than 1.5x blurrier")
