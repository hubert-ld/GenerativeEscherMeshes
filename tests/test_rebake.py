"""Step 1: texture rebake (escher/geometry/rebake.py) and the stretch measure."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from escher.geometry.rebake import isotropic_uv, rebake_texture, triangle_stretch


def grid(n=12):
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    return P, np.array(faces)


def warp(P):
    """Left half dilated x3, right half compressed x0.5, plus a bend: a strongly non-uniform tile."""
    u = (P[:, 0] + 1) / 2
    x = np.where(u < 0.5, 3 * u, 1.5 + (u - 0.5) * 0.5)
    y = P[:, 1] + 0.3 * np.sin(np.pi * P[:, 0])
    return np.stack([x, 0.7 * y], 1)


def sample(tex, uv):
    g = torch.as_tensor(uv * 2 - 1, dtype=torch.float32).view(1, 1, -1, 2)
    return F.grid_sample(tex.permute(0, 3, 1, 2), g, align_corners=False, padding_mode="border")[0, :, 0].T.numpy()


def test_isotropic_uv_keeps_aspect_and_margin():
    P = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]])
    uv = isotropic_uv(P, margin=0.1).numpy()
    assert uv.min() >= 0.1 - 1e-12 and uv.max() <= 0.9 + 1e-12
    w, h = np.ptp(uv[:, 0]), np.ptp(uv[:, 1])
    assert w == pytest.approx(0.8) and h / w == pytest.approx(0.25)  # same scale on both axes
    assert uv[:, 1].mean() == pytest.approx(0.5)  # centred


def test_triangle_stretch_uniform_for_isotropic_uv():
    P, faces = grid()
    Q = warp(P)
    smax, smin, area = triangle_stretch(isotropic_uv(Q).numpy(), Q, faces, 256)
    assert np.allclose(smax, smax[0]) and np.allclose(smin, smax)  # conformal, same density everywhere
    e1, e2 = Q[faces[:, 1]] - Q[faces[:, 0]], Q[faces[:, 2]] - Q[faces[:, 0]]
    assert area.sum() == pytest.approx(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())


def test_triangle_stretch_detects_distortion():
    P, faces = grid()
    smax, smin, _ = triangle_stretch((P + 1) / 2, warp(P), faces, 256)
    assert smax.max() / smax.min() > 2  # dilated half vs compressed half
    assert (smax / smin).max() > 2.5  # anisotropic stretch


def test_rebake_preserves_image():
    """A point of the tile shows the same colour before (old UV) and after (new UV) the rebake."""
    P, faces = grid()
    Q = warp(P)
    old_uv = (P + 1) / 2
    c = (np.arange(256) + 0.5) / 256
    U, V = np.meshgrid(c, c)
    tex = torch.from_numpy(np.stack([0.5 + 0.5 * np.sin(8 * U) * np.cos(5 * V), U, V], -1)).float()[None]
    new_tex, new_uv, coverage = rebake_texture(tex, old_uv, faces, Q, 256, supersample=2)
    assert new_tex.shape == (1, 256, 256, 3) and new_uv.shape == (len(P), 2)
    assert 0.3 < coverage < 0.9
    rng = np.random.default_rng(0)
    fi = rng.integers(0, len(faces), 3000)
    w = rng.dirichlet([1, 1, 1], 3000)
    w = 0.05 + 0.85 * w  # stay half a texel away from the tile border
    w /= w.sum(1, keepdims=True)
    ouv = (w[:, :, None] * old_uv[faces[fi]]).sum(1)
    nuv = (w[:, :, None] * new_uv.numpy()[faces[fi]]).sum(1)
    a, b = sample(tex, ouv), sample(new_tex, nuv)
    assert np.abs(b[:, 1:] - ouv).max() < 2.5 / 256  # the old UV is recovered, within ~2 texels
    assert np.abs(a[:, 0] - b[:, 0]).mean() < 5e-3


def test_rebake_makes_density_uniform():
    P, faces = grid()
    Q = warp(P)
    tex = torch.rand(1, 64, 64, 3)
    _, new_uv, _ = rebake_texture(tex, (P + 1) / 2, faces, Q, 64)
    smax, _, _ = triangle_stretch(new_uv.numpy(), Q, faces, 64)
    assert smax.max() / smax.min() == pytest.approx(1.0, abs=1e-4)


def test_rebake_padding_and_channels():
    """Outside the tile the map is padded (no black border); any channel count works (chroma has 2)."""
    P, faces = grid(6)
    tex = torch.full((1, 32, 32, 2), 0.7)
    new_tex, _, coverage = rebake_texture(tex, (P + 1) / 2, faces, warp(P), 48)
    assert new_tex.shape == (1, 48, 48, 2) and coverage < 1
    assert torch.allclose(new_tex, torch.full_like(new_tex, 0.7), atol=1e-5)


def test_rebake_keeps_dtype_and_device():
    P, faces = grid(6)
    tex = torch.rand(1, 16, 16, 3, dtype=torch.float64)
    new_tex, new_uv, _ = rebake_texture(tex, (P + 1) / 2, faces, warp(P), 16)
    assert new_tex.dtype == torch.float64 and new_tex.device == tex.device and new_uv.dtype == torch.float32
