"""OTESolver (Orbifold Tutte Embedding): KKT assembly, solution, invariances and gradients, on small meshes."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from _core_helpers import build_solver, random_weights, signed_areas  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402


@pytest.fixture(scope="module")
def torus():
    return build_solver("Torus", resolution=8)


def test_kkt_matrix_structure(torus):
    points, faces, sides, constraints, edges, solver = torus
    n = len(points)
    w = random_weights(len(edges))
    K = solver.build_KKT_matrix(w).to_dense()[0].double()
    m = constraints.b.shape[0]
    assert K.shape == (2 * n + m, 2 * n + m)
    # symmetric saddle-point matrix [[L, C^T], [C, 0]]
    torch.testing.assert_close(K, K.T)
    L = K[: 2 * n, : 2 * n]
    # block diagonal Laplacian (x and y decoupled), identical blocks
    assert torch.count_nonzero(L[:n, n:]) == 0
    torch.testing.assert_close(L[:n, :n], L[n:, n:])
    # graph Laplacian: rows sum to 0, off-diagonal entries are the edge weights, diagonal negative
    torch.testing.assert_close(L[:n, :n].sum(1), torch.zeros(n, dtype=L.dtype), atol=1e-6, rtol=0)
    i, j = edges[0]
    assert L[i, j].item() == pytest.approx(w[0].item(), rel=1e-6)
    assert (torch.diagonal(L) < 0).all()
    # zero block for the multipliers
    assert torch.count_nonzero(K[2 * n :, 2 * n :]) == 0
    # constraint block matches the constraint data
    C = np.zeros((m, 2 * n))
    np.add.at(C, (constraints.cIJ[:, 0], constraints.cIJ[:, 1]), constraints.cV)
    np.testing.assert_allclose(K[2 * n :, : 2 * n].numpy(), C)


def test_rhs_is_zero_on_vertices_and_b_on_constraints(torus):
    points, _, _, constraints, _, solver = torus
    n = len(points)
    np.testing.assert_array_equal(solver.b[: 2 * n], 0)
    np.testing.assert_array_equal(solver.b[2 * n :], constraints.b)


def test_solve_satisfies_constraints(torus):
    points, faces, sides, constraints, edges, solver = torus
    n = len(points)
    mapped, X, success = solver.solve(random_weights(len(edges)))
    assert success
    assert mapped.shape == (n, 2)
    assert torch.isfinite(mapped).all()
    m = constraints.b.shape[0]
    C = np.zeros((m, 2 * n))
    np.add.at(C, (constraints.cIJ[:, 0], constraints.cIJ[:, 1]), constraints.cV)
    np.testing.assert_allclose(C @ X[: 2 * n].double().numpy(), constraints.b, atol=1e-8)
    # the four corners of the torus tile are pinned at (+-1, +-1)
    np.testing.assert_allclose(mapped[sides["top"][0]].numpy(), [-1, 1], atol=1e-6)
    np.testing.assert_allclose(mapped[sides["bottom"][0]].numpy(), [1, -1], atol=1e-6)


def test_interior_vertices_are_weighted_averages_of_their_neighbours(torus):
    """Tutte property: away from the boundary every vertex is the w-weighted mean of its neighbours."""
    points, faces, sides, constraints, edges, solver = torus
    w = random_weights(len(edges), seed=3)
    mapped = solver.solve(w)[0].double().numpy()
    boundary = set(np.concatenate(list(sides.values())).tolist())
    num = np.zeros_like(mapped)
    den = np.zeros(len(mapped))
    for (i, j), wij in zip(edges, w[:, 0].double().numpy()):
        num[i] += wij * mapped[j]
        num[j] += wij * mapped[i]
        den[i] += wij
        den[j] += wij
    interior = [v for v in range(len(mapped)) if v not in boundary]
    np.testing.assert_allclose(mapped[interior], num[interior] / den[interior, None], atol=1e-5)


def test_solution_invariant_to_weight_scaling(torus):
    *_, edges, solver = torus
    w = random_weights(len(edges), seed=1)
    a = solver.solve(w)[0]
    b = solver.solve(7.0 * w)[0]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_positive_weights_give_no_flipped_triangle(torus):
    points, faces, *_, edges, solver = torus
    for seed in range(3):
        mapped = solver.solve(random_weights(len(edges), seed=seed, w_range=0.999))[0].numpy()
        area = signed_areas(mapped, faces)
        assert (area > 0).all() or (area < 0).all()


def test_tile_area_is_preserved(torus):
    """Torus tile with corners pinned at (+-1, +-1) and opposite sides translated: area is always 4."""
    points, faces, *_, edges, solver = torus
    mapped = solver.solve(random_weights(len(edges), seed=5))[0].numpy()
    assert abs(signed_areas(mapped, faces).sum()) == pytest.approx(4.0, rel=1e-5)


def test_gradient_flows_to_weights(torus):
    *_, edges, solver = torus
    w = random_weights(len(edges)).requires_grad_(True)
    mapped = solver.solve(w)[0]
    (mapped[:, 0] ** 2).sum().backward()
    assert w.grad is not None
    assert torch.isfinite(w.grad).all()
    assert w.grad.abs().sum() > 0


def test_gradient_matches_finite_differences(torus):
    *_, edges, solver = torus
    w0 = random_weights(len(edges), seed=2).double()
    k = 4  # one edge
    w = w0.clone().requires_grad_(True)
    loss = (solver.solve(w)[0] ** 2).sum()
    loss.backward()
    eps = 1e-3
    wp, wm = w0.clone(), w0.clone()
    wp[k] += eps
    wm[k] -= eps
    fd = ((solver.solve(wp)[0] ** 2).sum() - (solver.solve(wm)[0] ** 2).sum()) / (2 * eps)
    assert w.grad[k].item() == pytest.approx(fd.item(), rel=2e-2, abs=1e-4)


def test_failed_solve_is_reported(torus):
    """Zero weights make the Laplacian singular: the solver must flag it (success False) or raise,
    never silently return garbage as a success."""
    *_, edges, solver = torus
    try:
        mapped, X, success = solver.solve(torch.zeros(len(edges), 1))
    except RuntimeError:
        return
    assert not success or not torch.isfinite(mapped).all()
