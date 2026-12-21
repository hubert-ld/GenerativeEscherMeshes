"""Sparse solve of the OTE KKT system, differentiable with respect to its non-zero values.

`OTESolver.solve` assembles the KKT matrix and solves it densely (torch.linalg.solve): O(n^3) time and
O(n^2) memory, which is fine for the 50x50 mesh of the paper (~5000 unknowns) but not for finer meshes
(100x100 is ~20000 unknowns: ~64x slower, 3.2 GB in float64). This module factorises the sparse matrix
with SuperLU (scipy) instead.

Backward (adjoint method): for A x = b with A given by its non-zero values a_k at (i_k, j_k),
    dL/da_k = -lambda[i_k] * x[j_k],   where A^T lambda = dL/dx.
Duplicated (i, j) entries are summed by scipy, as by torch's coalesce in the dense path, and each one
gets the gradient of the summed entry, which is what the chain rule gives.
"""

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch


class _SparseSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vals, rows, cols, n, b):
        A = scipy.sparse.csc_matrix((vals.detach().cpu().numpy().astype(np.float64), (rows, cols)), shape=(n, n))
        lu = scipy.sparse.linalg.splu(A)
        x = lu.solve(b)
        ctx.lu = lu
        ctx.rows, ctx.cols = rows, cols
        ctx.x = x
        return torch.from_numpy(x).to(device=vals.device, dtype=torch.float64)

    @staticmethod
    def backward(ctx, grad_x):
        g = grad_x.detach().cpu().numpy().astype(np.float64)
        lam = ctx.lu.solve(g, trans="T")
        grad_vals = -lam[ctx.rows] * ctx.x[ctx.cols]
        return torch.from_numpy(grad_vals).to(device=grad_x.device, dtype=grad_x.dtype), None, None, None, None


def sparse_solve(vals, rows, cols, n, b):
    """Solve A x = b, A = coo(vals, (rows, cols)) of size n x n. Differentiable in `vals` (torch, any dtype).

    Returns (x as float64 tensor, residual norm ||A x - b||)."""
    b = np.asarray(b, dtype=np.float64)
    x = _SparseSolve.apply(vals, np.asarray(rows), np.asarray(cols), int(n), b)
    A = scipy.sparse.csr_matrix((vals.detach().cpu().numpy().astype(np.float64), (rows, cols)), shape=(n, n))
    residual = float(np.linalg.norm(A @ x.detach().cpu().numpy() - b))
    return x, residual
