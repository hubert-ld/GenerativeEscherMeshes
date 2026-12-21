"""Colour conversions, per-copy tile colours, LR schedules, seeding, and the scalar schedule helper of the guidance."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import _core_helpers  # noqa: E402,F401

import pytest  # noqa: E402
import torch  # noqa: E402

from escher.misc import color_conversion as cc  # noqa: E402
from escher.misc.misc import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup, seed_everything  # noqa: E402
from escher.rendering.get_colors import ColorIndex  # noqa: E402


@pytest.fixture
def rgb():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 16, 16)
    x[0, :, 0, 0] = torch.tensor([0.5, 0.5, 0.5])  # grey: delta = 0
    x[0, :, 0, 1] = torch.tensor([1.0, 0.0, 0.0])  # pure red
    x[0, :, 0, 2] = torch.tensor([0.0, 0.0, 1.0])  # pure blue
    x[0, :, 0, 3] = torch.tensor([0.0, 0.0, 0.0])  # black
    x[0, :, 0, 4] = torch.tensor([1.0, 1.0, 1.0])  # white
    return x


def test_rgb_hsv_round_trip(rgb):
    torch.testing.assert_close(cc.hsv2rgb_torch(cc.rgb2hsv_torch(rgb)), rgb, atol=1e-5, rtol=0)


def test_rgb_hsl_round_trip(rgb):
    torch.testing.assert_close(cc.hsl2rgb_torch(cc.rgb2hsl_torch(rgb)), rgb, atol=1e-5, rtol=0)


def test_hsv_known_values(rgb):
    hsv = cc.rgb2hsv_torch(rgb)
    assert hsv.min() >= 0 and hsv.max() <= 1
    torch.testing.assert_close(hsv[0, :, 0, 1], torch.tensor([0.0, 1.0, 1.0]))  # red
    torch.testing.assert_close(hsv[0, :, 0, 2], torch.tensor([2 / 3, 1.0, 1.0]))  # blue
    torch.testing.assert_close(hsv[0, :, 0, 0], torch.tensor([0.0, 0.0, 0.5]))  # grey
    torch.testing.assert_close(hsv[0, :, 0, 3], torch.tensor([0.0, 0.0, 0.0]))  # black


def test_hsl_known_values(rgb):
    hsl = cc.rgb2hsl_torch(rgb)
    torch.testing.assert_close(hsl[0, :, 0, 1], torch.tensor([0.0, 1.0, 0.5]))  # red
    torch.testing.assert_close(hsl[0, :, 0, 4], torch.tensor([0.0, 0.0, 1.0]))  # white


# ----------------------------------------------------------------------------- ColorIndex


def test_color_index_strategies():
    ci = ColorIndex(n_orientation_index=8, n_sub_tile_index=1, color_strategy="PERIODIC")
    c0, c1 = ci.get_color(0), ci.get_color(1)
    assert c0.shape == (1, 1, 3)
    assert not torch.equal(c0, c1)
    assert torch.equal(ci.get_color(0), c0)  # deterministic
    # more orientations than the palette has columns: falls back to the flattened palette
    assert ci.get_color(9).numel() > 0
    same = ColorIndex(4, 1, color_strategy="ALREADY_HAS_COLOR")
    torch.testing.assert_close(same.get_color(3), torch.ones(1, 1, 1, 3))
    with pytest.raises(NotImplementedError):
        ColorIndex(4, 1, color_strategy="NOPE").get_color(0)
    assert ci.get_index(orientation_index=3, sub_tile_index=0) == 3
    assert ColorIndex(4, 2).get_index(1, 1) == 3


def test_color_index_palette_values_in_range():
    ci = ColorIndex(8, 4)
    assert ci.list_fixed_colors.min() >= 0 and ci.list_fixed_colors.max() <= 1
    for sub in range(4):
        assert ci.get_color(2, sub_tile_index=sub).shape == (1, 1, 3)


# ----------------------------------------------------------------------------- schedules / seed


def _lrs(scheduler, optimizer, steps):
    out = []
    for _ in range(steps):
        out.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return out


def test_linear_schedule_with_warmup():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    lrs = _lrs(get_linear_schedule_with_warmup(opt, num_warmup_steps=10, num_training_steps=30), opt, 32)
    assert lrs[0] == 0.0
    assert lrs[5] == pytest.approx(0.5)
    assert lrs[10] == pytest.approx(1.0)
    assert lrs[20] == pytest.approx(0.5)
    assert lrs[30] == 0.0 and lrs[31] == 0.0


def test_cosine_schedule_with_warmup():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=2.0)
    lrs = _lrs(get_cosine_schedule_with_warmup(opt, num_warmup_steps=4, num_training_steps=24), opt, 25)
    assert lrs[2] == pytest.approx(1.0)
    assert lrs[4] == pytest.approx(2.0)
    assert lrs[14] == pytest.approx(1.0)  # half-way through the cosine
    assert lrs[24] == pytest.approx(0.0, abs=1e-12)
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:]))


def test_seed_everything_is_reproducible():
    seed_everything(123)
    a = torch.rand(5)
    seed_everything(123)
    torch.testing.assert_close(torch.rand(5), a)


# ----------------------------------------------------------------------------- guidance scalar schedule


def test_guidance_scalar_schedule_C():
    from escher.guidance.sd import C

    assert C(0.5, epoch=3, global_step=100) == 0.5
    assert C(7, 0, 0) == 7
    # [start_step, start_value, end_value, end_step] with an int end step: interpolated on global_step
    assert C([0, 1.0, 3.0, 100], epoch=0, global_step=50) == pytest.approx(2.0)
    assert C([0, 1.0, 3.0, 100], epoch=0, global_step=500) == pytest.approx(3.0)
    assert C([10, 1.0, 3.0, 100], epoch=0, global_step=0) == pytest.approx(1.0)
    # 3 values: start step 0
    assert C([1.0, 3.0, 100], epoch=0, global_step=25) == pytest.approx(1.5)
    # float end step: interpolated on the epoch
    assert C([0, 0.0, 1.0, 4.0], epoch=1, global_step=1000) == pytest.approx(0.25)
    with pytest.raises(TypeError):
        C("bad", 0, 0)
