"""Coarse-to-fine remeshing of the OTE tile (step 3 of notes/remeshing.md).

The tile is the Orbifold Tutte Embedding of a reference square mesh: its vertex positions are not free
parameters but the solution of a KKT system built from the mesh connectivity, one weight per edge and
orbifold constraints indexed on the four sides of the square. Remeshing therefore means:

1. build a finer square grid (same construction, so the orbifold constraints are rebuilt the same way:
   the sides keep their pairing);
2. transfer the current tile positions and UVs to the new vertices, by barycentric interpolation in the
   reference square (`transfer`);
3. find edge weights for the new mesh whose Tutte embedding reproduces that shape (`fit_weights`):
   cotangent weights of the target shape as a start (they reproduce interior vertices exactly when they
   are positive), then a few hundred Adam steps on the squared position error.

The finer mesh has more boundary vertices, so the silhouette can carry more detail afterwards.
Use it with the sparse KKT solver: the dense one is O(n^3).
"""

import numpy as np
import torch
from matplotlib.tri import Triangulation


def barycentric(points, faces, query):
    """Face index and barycentric coordinates of each query point in the triangle mesh (points, faces).
    Points outside every triangle (rounding on the boundary) are snapped to the closest triangle."""
    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    query = np.asarray(query, dtype=np.float64)
    tri = Triangulation(points[:, 0], points[:, 1], faces)
    fid = tri.get_trifinder()(query[:, 0], query[:, 1])
    missing = np.nonzero(fid < 0)[0]
    if len(missing):
        # nearest triangle by centroid, then clamp the barycentric coordinates to it
        centroids = points[faces].mean(1)
        d = ((query[missing, None, :] - centroids[None]) ** 2).sum(-1)
        fid[missing] = d.argmin(1)
    a, b, c = (points[faces[fid, k]] for k in range(3))
    v0, v1, v2 = b - a, c - a, query - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    l1 = (d11 * d20 - d01 * d21) / den
    l2 = (d00 * d21 - d01 * d20) / den
    lam = np.stack([1 - l1 - l2, l1, l2], 1)
    if len(missing):
        lam[missing] = np.clip(lam[missing], 0, None)
        lam[missing] /= lam[missing].sum(1, keepdims=True)
    return fid, lam


def transfer(points, faces, values, query):
    """Values (V, k) defined on the vertices of (points, faces), interpolated linearly at `query`."""
    fid, lam = barycentric(points, faces, query)
    values = np.asarray(values, dtype=np.float64)
    return (lam[:, :, None] * values[np.asarray(faces)[fid]]).sum(1)


def cotan_edge_weights(positions, faces, edge_pairs):
    """Symmetric cotangent weight 0.5 (cot alpha + cot beta) of each edge (i, j) of `edge_pairs`, computed on
    the 2D `positions` (one cotangent for boundary edges)."""
    P = np.asarray(positions, dtype=np.float64)[:, :2]
    F = np.asarray(faces, dtype=np.int64)
    acc = {}
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]  # edge (i, j) opposite to vertex o
        u, v = P[i] - P[o], P[j] - P[o]
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        cot = (u * v).sum(1) / np.where(np.abs(cross) > 1e-300, np.abs(cross), 1e-300)
        for a, b, c in zip(np.minimum(i, j), np.maximum(i, j), cot):
            acc[(a, b)] = acc.get((a, b), 0.0) + 0.5 * c
    return np.array([acc.get((min(a, b), max(a, b)), 0.0) for a, b in np.asarray(edge_pairs)])


def weights_to_parameters(w_solver, w_range, sigmoid=True):
    """Inverse of main.py's w_solver = f(W) * W_RANGE + (1 - W_RANGE) / 2, with f = sigmoid or clip(0, 1)."""
    r = (1 - w_range) / 2
    u = (np.asarray(w_solver, dtype=np.float64) - r) / w_range
    u = np.clip(u, 1e-4, 1 - 1e-4)
    return np.log(u / (1 - u)) if sigmoid else u


def parameters_to_weights(W, w_range, sigmoid=True):
    w = torch.special.expit(W) if sigmoid else W.clamp(0, 1)
    return w * w_range + (1 - w_range) / 2


def initial_parameters(positions, faces, edge_pairs, w_range, sigmoid=True):
    """Cotangent weights of the target shape, rescaled (the Tutte embedding does not depend on a global
    scale of the weights) so that their median is mid-range, then clipped into the admissible range."""
    c = cotan_edge_weights(positions, faces, edge_pairs)
    pos = c[c > 0]
    scale = 0.5 / np.median(pos) if len(pos) else 1.0
    r = (1 - w_range) / 2
    w = np.clip(c * scale, r + 1e-3, 1 - r - 1e-3)
    return weights_to_parameters(w, w_range, sigmoid)


def fit_weights(solver, target, faces, edge_pairs, w_range, sigmoid=True, iters=300, lr=0.05, init=None, verbose=False):
    """Edge parameters W (as in main.py) such that solver.solve(w(W)) ~ target (V, 2).

    Returns (W as a (E, 1) float32 tensor, dict with the RMS error before / after, relative to the tile size)."""
    target_t = torch.as_tensor(np.asarray(target)[:, :2], dtype=torch.float64)
    if init is None:
        init = initial_parameters(target_t.numpy(), faces, edge_pairs, w_range, sigmoid)
    W = torch.nn.Parameter(torch.as_tensor(np.asarray(init), dtype=torch.float64).reshape(-1, 1).clone())
    opt = torch.optim.Adam([W], lr=lr)
    size = float((target_t.max(0).values - target_t.min(0).values).max())

    def rms():
        with torch.no_grad():
            mapped, _, _ = solver.solve(parameters_to_weights(W, w_range, sigmoid))
            return float(((mapped.double() - target_t) ** 2).sum(1).mean().sqrt()) / size

    info = {"rms_init": rms()}
    for it in range(iters):
        opt.zero_grad()
        mapped, _, _ = solver.solve(parameters_to_weights(W, w_range, sigmoid))
        loss = ((mapped.double() - target_t) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
        if verbose and it % 50 == 0:
            print(f"fit_weights {it}: rms {float(loss.detach().sqrt()) / size:.2e}")
    info["rms_final"] = rms()
    info["iters"] = iters
    return W.detach().float(), info
