"""Zoomed views for the guidance (escher/geometry/zoom.py) and their wiring in escher.main."""
import pytest
import torch

from escher.geometry.zoom import CROP_MARGIN, fit_to_view, zoom_views


def tile_batch(B=4, V=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(V, 2, generator=g) * torch.tensor([0.6, 0.3]) + torch.tensor([0.2, -0.1])
    v = torch.cat([xy, torch.ones(V, 1)], dim=1)
    return v.unsqueeze(0).repeat(B, 1, 1)


def test_fit_to_view_matches_the_crop_window():
    xy = tile_batch(1)[0, :, :2]
    f = fit_to_view(xy)
    ext = f.max(0).values - f.min(0).values
    assert ext.max() == pytest.approx(2 / CROP_MARGIN, rel=1e-5)
    assert (f.max(0).values + f.min(0).values).abs().max() < 1e-5  # centred


def test_zoom_views_keeps_full_views_and_z():
    b = tile_batch(5)
    out, z = zoom_views(b, 2, (2, 4), torch.Generator().manual_seed(1))
    assert out.shape == b.shape and z.shape == (2,)
    assert torch.equal(out[:3], b[:3])
    assert torch.equal(out[3:, :, 2], b[3:, :, 2])
    assert ((z >= 2) & (z <= 4)).all()


def test_zoom_magnifies_and_centres_on_a_vertex():
    b = tile_batch(3)
    out, z = zoom_views(b, 2, (3, 3), torch.Generator().manual_seed(2))
    f = fit_to_view(b[0, :, :2])
    for k in range(2):
        xy = out[1 + k, :, :2]
        # distances are scaled by exactly z
        assert torch.allclose(torch.cdist(xy[:20], xy[:20]), 3 * torch.cdist(f[:20], f[:20]), atol=1e-4)
        # some vertex sits at the window centre, so the view shows part of the tile
        assert xy.norm(dim=1).min() < 1e-5
        # a 3x window shows about 1/9 of the full view: many vertices fall outside [-1, 1]^2
        inside = (xy.abs() <= 1).all(1).float().mean()
        assert 0 < inside < 0.6


def test_zoom_no_views_and_gradient():
    b = tile_batch(3).requires_grad_(True)
    out, z = zoom_views(b, 0)
    assert out is b and z.numel() == 0
    out, _ = zoom_views(b, 1, (2, 2), torch.Generator().manual_seed(0))
    out[2, :, :2].sum().backward()
    assert b.grad is not None and b.grad[2].abs().sum() > 0 and b.grad[:2].abs().sum() == 0


def test_zoom_rejects_bad_arguments():
    b = tile_batch(3)
    with pytest.raises(AssertionError):
        zoom_views(b, 3)
    with pytest.raises(AssertionError):
        zoom_views(b, 1, (0.5, 2))


def test_zoom_setup_in_main(escher_factory):
    e = escher_factory(ZOOM_VIEWS=2, ZOOM_FROM_STEP=10)
    e.text_embeds = torch.zeros(4)
    e.text_embeds_zoom = torch.ones(4)
    n, t = e.zoom_setup(5)
    assert n == 0 and t is e.text_embeds
    n, t = e.zoom_setup(10)
    assert n == 2 and t is e.text_embeds_zoom


def test_zoom_defaults_to_the_freeze_step(escher_factory):
    e = escher_factory(ZOOM_VIEWS=1, ONLY_TEXTURE_FROM_THIS_POINT=7)
    e.text_embeds = torch.zeros(4)
    assert e.zoom_setup(6)[0] == 0 and e.zoom_setup(7)[0] == 1
    off = escher_factory()
    off.text_embeds = torch.zeros(4)
    assert off.zoom_setup(10**6)[0] == 0


@pytest.mark.parametrize("bad", [dict(ZOOM_VIEWS=6), dict(ZOOM_VIEWS=1, ZOOM_RANGE=[0.5, 2]), dict(ZOOM_VIEWS=1, PROMPT=["a", "b"])])
def test_zoom_config_validation(escher_main, bad):
    from omegaconf import OmegaConf

    base = dict(IMAGE_BATCH_SIZE=6, PROMPT="a tile", ZOOM_VIEWS=0, ZOOM_RANGE=[2, 4], USE_TARGET_IMAGE=False)
    escher_main.check_zoom_args(OmegaConf.create(base))
    escher_main.check_zoom_args(OmegaConf.create({**base, "ZOOM_VIEWS": 3}))
    with pytest.raises(AssertionError):
        escher_main.check_zoom_args(OmegaConf.create({**base, **bad}))
