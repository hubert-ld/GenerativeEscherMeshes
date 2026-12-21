"""AffineTrans (copies of the tile) and GlobalDeformation (learned global linear map A = R2 D R1)."""
import math
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import _core_helpers  # noqa: E402,F401

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from escher.OTE.core import GlobalDeformation as GD  # noqa: E402
from escher.OTE.core.AffineTrans import AffineTrans  # noqa: E402


def rot(theta):
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])


@pytest.fixture
def pts():
    return np.random.default_rng(0).normal(size=(20, 2))


def test_map_numpy(pts):
    A = AffineTrans(rot(0.3), np.array([1.0, -2.0]))
    np.testing.assert_allclose(A.map(pts), pts @ rot(0.3).T + [1.0, -2.0])


def test_compose_is_function_composition(pts):
    a = AffineTrans(rot(0.7), np.array([0.5, 1.0]))
    b = AffineTrans(np.diag([1.0, -1.0]), np.array([-2.0, 3.0]))
    c = a.compose(b, orientation_index=5, translation_index=(1, 2))
    np.testing.assert_allclose(c.map(pts), a.map(b.map(pts)))
    assert c.orientation_index == 5 and c.translation_index == (1, 2)


def test_accepts_torch_inputs():
    a = AffineTrans(torch.eye(2), torch.tensor([1.0, 2.0]))
    assert isinstance(a.A, np.ndarray) and isinstance(a.b, np.ndarray)


def test_is_identity_and_equal():
    assert AffineTrans(np.eye(2), np.zeros(2)).is_identity()
    assert not AffineTrans(np.eye(2), np.array([0.0, 1.0])).is_identity()
    a = AffineTrans(rot(0.1), np.array([1.0, 0.0]))
    assert a.equal(AffineTrans(rot(0.1) + 1e-3, np.array([1.0, 0.001])))
    assert not a.equal(AffineTrans(rot(math.pi), np.array([1.0, 0.0])))


def test_map_torch_matches_numpy(monkeypatch, pts):
    """The torch path moves the offset to CUDA (GPU-only code). On CPU we neutralise .cuda() to check the maths."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    a = AffineTrans(rot(1.1), np.array([0.25, -1.0]))
    t = torch.from_numpy(pts).float()
    out = a.map(t.to("cuda") if torch.cuda.is_available() else t).cpu()
    np.testing.assert_allclose(out.numpy(), a.map(pts), atol=1e-5)
    batched = a.map(t[None].to("cuda") if torch.cuda.is_available() else t[None]).cpu()
    np.testing.assert_allclose(batched[0].numpy(), a.map(pts), atol=1e-5)


# ----------------------------------------------------------------------------- GlobalDeformation


def test_rotation_from_angle():
    """Rows are stacked as columns, so the matrix is the rotation by -theta (harmless: theta is learned)."""
    R = GD._rotation_from_angle(torch.tensor([0.4]))
    np.testing.assert_allclose(R.numpy(), rot(-0.4), atol=1e-6)


def test_map_function():
    A = torch.tensor([[2.0, 0.0], [1.0, 1.0]])
    v = torch.randn(7, 2)
    torch.testing.assert_close(GD.map(v, A), v @ A.T)


def test_initial_matrix_is_init_rotation():
    R0 = torch.tensor(rot(math.pi / 4), dtype=torch.float32)
    g = GD.GlobalDeformation(init_rotation=R0)
    for map_type in (GD.MapType.IDENTITY, GD.MapType.NON_ISOTROPIC_SCALE, GD.MapType.SKEW):
        M = g.get_matrix(global_rotation=True, map_type=map_type)
        if map_type == GD.MapType.IDENTITY:
            torch.testing.assert_close(M, R0)
        else:
            # singular value parameter 1 -> sigmoid(1) is not the neutral value: D != I
            assert torch.det(M).item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("map_type", [GD.MapType.NON_ISOTROPIC_SCALE, GD.MapType.SKEW])
@pytest.mark.parametrize("sv_param", [-50.0, -1.0, 0.0, 3.0, 50.0])
def test_matrix_is_area_preserving_with_bounded_stretch(map_type, sv_param):
    K = 2.0
    g = GD.GlobalDeformation(singular_value_bound=K)
    with torch.no_grad():
        g.theta1.fill_(0.8)
        g.singular_value.fill_(sv_param)
    M = g.get_matrix(global_rotation=True, map_type=map_type).detach()
    assert torch.det(M).item() == pytest.approx(1.0, abs=1e-5)
    s = torch.linalg.svdvals(M)
    assert s.max().item() <= K + 1e-5
    assert s.min().item() >= 1 / K - 1e-5


def test_identity_type_without_rotation_is_identity():
    g = GD.GlobalDeformation()
    with torch.no_grad():
        g.theta1.fill_(1.0)
        g.singular_value.fill_(5.0)
    M = g.get_matrix(global_rotation=False, map_type=GD.MapType.IDENTITY)
    torch.testing.assert_close(M, torch.eye(2))


def test_skew_uses_theta1_twice():
    """Note: R1 and R2 are both built from theta1 (theta2 is optimised but never used)."""
    g = GD.GlobalDeformation()
    with torch.no_grad():
        g.theta2.fill_(1.234)
    M1 = g.get_matrix(True, GD.MapType.SKEW).detach().clone()
    with torch.no_grad():
        g.theta2.fill_(-0.5)
    M2 = g.get_matrix(True, GD.MapType.SKEW).detach()
    torch.testing.assert_close(M1, M2)


def test_gradients_reach_parameters():
    g = GD.GlobalDeformation()
    with torch.no_grad():
        g.singular_value.fill_(0.3)
        g.theta1.fill_(0.2)
    M = g.get_matrix(True, GD.MapType.SKEW)
    (M[0, 0] + 2 * M[1, 0]).backward()
    assert g.theta1.grad is not None and g.theta1.grad.abs() > 0
    assert g.singular_value.grad is not None and g.singular_value.grad.abs() > 0


def test_random_init_is_finite():
    torch.manual_seed(0)
    g = GD.GlobalDeformation(random_init=True)
    M = g.get_matrix(True, GD.MapType.SKEW)
    assert torch.isfinite(M).all()
