"""Step 3a: sparse KKT solve (escher/OTE/core/sparse_solve.py) == the original dense solve, values and gradients."""
import numpy as np
import pytest
import torch

from escher.OTE.core.sparse_solve import sparse_solve


def test_gradcheck_small_system():
    torch.manual_seed(0)
    n = 6
    rows, cols = np.nonzero(np.ones((n, n)))
    A = torch.randn(n, n, dtype=torch.float64) + 4 * torch.eye(n, dtype=torch.float64)
    vals = A[rows, cols].clone().requires_grad_(True)
    b = np.random.default_rng(0).standard_normal(n)
    x, residual = sparse_solve(vals, rows, cols, n, b)
    assert residual < 1e-10
    assert torch.allclose(x, torch.linalg.solve(A, torch.from_numpy(b)))
    torch.autograd.gradcheck(lambda v: sparse_solve(v, rows, cols, n, b)[0], (vals,))


def test_duplicate_entries_are_summed():
    rows, cols = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])
    vals = torch.tensor([1.0, 1.0, 2.0, 2.0], dtype=torch.float64, requires_grad=True)
    x, _ = sparse_solve(vals, rows, cols, 2, np.array([2.0, 8.0]))
    assert torch.allclose(x, torch.tensor([1.0, 2.0], dtype=torch.float64))
    x.sum().backward()
    # d x0 / d a00 = -x0 / a00 = -0.5, for each duplicate
    assert torch.allclose(vals.grad, torch.tensor([-0.5, -0.5, -0.5, -0.5], dtype=torch.float64))


@pytest.mark.parametrize("tiling", ["OrbifoldIII", "KleinBottle", "Torus"])
def test_sparse_matches_dense_ote(ote_square, tiling):
    dense = ote_square(8, tiling, sparse=False)
    sparse = ote_square(8, tiling, sparse=True)
    torch.manual_seed(1)
    W = torch.randn(len(dense.edge_pairs), 1, dtype=torch.float64, requires_grad=True)
    target = torch.randn(len(dense.points), 2)
    grads, outs = [], []
    for s in (dense, sparse):
        W.grad = None
        mapped, _, ok = s.solver.solve(torch.sigmoid(W) * 0.95 + 0.025)
        assert ok
        ((mapped - target) ** 2).sum().backward()
        outs.append(mapped.detach())
        grads.append(W.grad.clone())
    assert torch.allclose(outs[0], outs[1], atol=1e-6)
    assert torch.allclose(grads[0], grads[1], rtol=1e-6, atol=1e-8)
