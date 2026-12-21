"""Step 3b: coarse-to-fine remeshing of the OTE tile (escher/geometry/remesh.py)."""
import numpy as np
import pytest
import torch

from escher.geometry import remesh
from escher.geometry.get_base_mesh import get_2d_square_mesh


def test_transfer_is_exact_for_affine_functions():
    P, F, _, _ = get_2d_square_mesh(6)
    Q, _, _, _ = get_2d_square_mesh(14)  # includes boundary points and points on coarse edges
    values = np.stack([2 * P[:, 0] - P[:, 1] + 0.3, P[:, 1] * 5], 1)
    out = remesh.transfer(P, F, values, Q)
    assert np.allclose(out, np.stack([2 * Q[:, 0] - Q[:, 1] + 0.3, Q[:, 1] * 5], 1), atol=1e-12)


def test_transfer_of_vertices_is_identity():
    P, F, _, _ = get_2d_square_mesh(8)
    vals = np.random.default_rng(0).standard_normal((len(P), 3))
    assert np.allclose(remesh.transfer(P, F, vals, P), vals, atol=1e-12)


def test_transfer_outside_points_are_clamped():
    P, F, _, _ = get_2d_square_mesh(4)
    out = remesh.transfer(P, F, P, np.array([[1.0 + 1e-9, 0.2], [-1 - 1e-9, -1 - 1e-9]]))
    assert np.all(np.abs(out) <= 1 + 1e-12)


def test_cotan_weights_reproduce_interior_positions():
    """Linear precision: sum_j w_ij (x_j - x_i) = 0 at interior vertices of a planar mesh."""
    P, F, _, _ = get_2d_square_mesh(9)
    rng = np.random.default_rng(1)
    interior = np.all(np.abs(P) < 1 - 1e-9, axis=1)
    Q = P.copy()
    Q[interior] += 0.03 * rng.standard_normal((interior.sum(), 2))
    import igl
    E = np.asarray([(i, j) for i, r in enumerate(igl.adjacency_list(F)) for j in r if i < j])
    w = remesh.cotan_edge_weights(Q, F, E)
    res = np.zeros_like(Q)
    for (i, j), wij in zip(E, w):
        res[i] += wij * (Q[j] - Q[i])
        res[j] += wij * (Q[i] - Q[j])
    assert np.abs(res[interior]).max() < 1e-10


@pytest.mark.parametrize("sigmoid", [True, False])
def test_parameter_weight_roundtrip(sigmoid):
    w = np.linspace(0.03, 0.97, 20)
    W = torch.as_tensor(remesh.weights_to_parameters(w, 0.95, sigmoid))
    assert np.allclose(remesh.parameters_to_weights(W, 0.95, sigmoid).numpy(), w, atol=1e-6)


@pytest.mark.parametrize("tiling", ["OrbifoldIII", "Torus"])
def test_fit_reproduces_a_coarse_tile(ote_square, tiling):
    torch.manual_seed(0)
    coarse = ote_square(6, tiling, sparse=True)
    W0 = torch.randn(len(coarse.edge_pairs), 1, dtype=torch.float64)
    shape, _, _ = coarse.solver.solve(remesh.parameters_to_weights(W0, 0.95))
    fine = ote_square(12, tiling, sparse=True)
    target = remesh.transfer(coarse.points, coarse.faces, shape.numpy(), fine.points)
    W, info = remesh.fit_weights(fine.solver, target, fine.faces, fine.edge_pairs, 0.95, iters=40, lr=0.05)
    assert W.shape == (len(fine.edge_pairs), 1)
    assert info["rms_final"] < 0.7 * info["rms_init"]
    assert info["rms_final"] < 1e-2  # relative to the tile size
    fitted, _, _ = fine.solver.solve(remesh.parameters_to_weights(W.double(), 0.95))
    V, T = fitted.double().numpy(), fine.faces
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(det > 0) or np.all(det < 0)  # Tutte: still no flipped triangle
