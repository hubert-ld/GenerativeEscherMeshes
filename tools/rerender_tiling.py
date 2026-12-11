"""Re-render the tiling of a finished run from its results.pkl, showing the texture as is (no per-copy tint).

The original renderer tints every copy of the tile (color_strategy="PERIODIC"), which hides a learned colour
texture; this script uses "ALREADY_HAS_COLOR" instead.

Usage (from the repository root, CUDA + nvdiffrast needed):
    python tools/rerender_tiling.py <results.pkl> <out_prefix> [grid sizes...]
Writes <out_prefix>_<grid>.png (default grid size: 5).
"""
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from escher.rendering.render_tiling_core import render_tiling  # noqa: E402

pkl, prefix = sys.argv[1], sys.argv[2]
grids = [int(g) for g in sys.argv[3:]] or [5]
with open(pkl, "rb") as f:
    d = pickle.load(f)
V = torch.as_tensor(np.asarray(d["V"])).float()
UV = torch.as_tensor(np.asarray(d["UV"])).float()
T = torch.as_tensor(np.asarray(d["T"]))
tex = torch.as_tensor(np.asarray(d["texture"])).float().permute(1, 2, 0).contiguous()  # (H, W, 3)
R = torch.as_tensor(np.asarray(d["R"])).float()
faces_split = [torch.as_tensor(f).cuda().int() for f in d["faces_split"]]
render_tiling(V, UV, T, tex, d["bdry"], d["constraint_data"], R, [prefix + ".png"], grid_sizes=grids,
              color_strategy="ALREADY_HAS_COLOR", num_labels=len(faces_split), faces_split=faces_split)
print("ok", [f"{prefix}_{g}.png" for g in grids])
