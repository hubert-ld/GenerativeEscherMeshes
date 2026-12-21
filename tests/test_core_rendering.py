"""CPU-only parts of the rendering: crop of the rendered views, matplotlib mesh plots."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from _core_helpers import square_mesh  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402


def test_crop_zooms_on_the_object():
    torchvision = pytest.importorskip("torchvision")
    if getattr(torchvision, "__file__", None) is None:
        pytest.skip("torchvision replaced by a stub module")
    from escher.rendering.crop_rendering import crop

    views = torch.zeros(2, 64, 64, 4)
    views[0, 24:40, 20:36] = 1.0  # 16x16 object, off-centre
    views[1, 5:60, 5:60, 3] = 1.0  # almost fills the image
    views[1, 5:60, 5:60, :3] = 0.5
    out = crop(views.clone())
    assert out.shape == (2, 64, 64, 4)
    coverage = out[..., 3].mean(dim=(1, 2))
    # object of 1/16 of the image -> after a 1.1x square crop it covers ~ 1/1.21 of it
    assert coverage[0].item() == pytest.approx(1 / 1.21, abs=0.08)
    assert coverage[1].item() >= (55 / 64) ** 2 - 0.02
    # centred: the object touches neither border after cropping
    assert out[0, 0, :, 3].max() < 0.5 and out[0, -1, :, 3].max() < 0.5


def test_render_mesh_matplotlib(tmp_path):
    from escher.rendering.render_mesh_matplotlib import render_mesh_matplotlib, render_points_matplotlib

    points, faces, sides = square_mesh(5)
    render_mesh_matplotlib(points, faces, sides, [str(tmp_path / "a.png"), str(tmp_path / "b.png")])
    render_mesh_matplotlib(points, faces, None, str(tmp_path / "c.png"), optional_target=points[:3])
    render_points_matplotlib(points, str(tmp_path / "d.png"))
    for name in "abcd":
        assert (tmp_path / f"{name}.png").stat().st_size > 0
