"""tools/stretch_stats.py runs on a results.pkl without GPU and reports the blur of the fixed UVs."""
import os
import pickle
import subprocess
import sys

import numpy as np

from test_rebake import grid, warp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_stretch_stats_on_a_fake_run(tmp_path):
    P, faces = grid(10)
    pkl = tmp_path / "results.pkl"
    with open(pkl, "wb") as f:
        pickle.dump({"V": warp(P), "R": np.eye(2), "T": faces, "UV": (P + 1) / 2, "texture": np.zeros((3, 128, 128))}, f)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "stretch_stats.py"), str(pkl)],
                         capture_output=True, text=True, check=True).stdout
    assert "texture 128^2" in out and "blurrier than rebaked" in out
    worst = float(out.split("worst triangle ")[1].split("x")[0])
    assert worst > 1.3  # the dilated half of the tile is blurrier than a uniform parametrisation
