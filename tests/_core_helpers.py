"""Shared helpers for the tests/test_core_*.py files (CPU only, small meshes, no GPU / Stable Diffusion).

Importing this module:
  * puts the repository root on sys.path (so `import escher...` works without installing the package);
  * selects the non-interactive matplotlib backend;
  * replaces the GPU / network-only dependencies that are *missing* (nvdiffrast, diffusers) by inert stub
    modules, so that escher.main and escher.guidance.sd can be imported on a laptop. When the real packages
    are installed (cluster conda env), they are used as is.
"""
import importlib.util
import os
import sys
import types
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402


class _StubModule(types.ModuleType):
    """Module whose every attribute is a MagicMock (decorators, classes, constants...)."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = mock.MagicMock(name=f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


def _stub_if_missing(top_level, submodules=()):
    try:
        found = importlib.util.find_spec(top_level) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return
    for name in (top_level, *submodules):
        if name not in sys.modules:
            module = _StubModule(name)
            module.__path__ = []  # behaves as a package
            sys.modules[name] = module


def install_stubs():
    _stub_if_missing("nvdiffrast", ["nvdiffrast.torch"])
    _stub_if_missing("diffusers", ["diffusers.utils", "diffusers.utils.import_utils"])
    _stub_if_missing("jaxtyping")


install_stubs()

# --------------------------------------------------------------------------- tilings

# TILING_TYPE (as accepted by Escher.constraints_from_args) -> (module, class)
TILINGS = {
    "Cylinder": ("Cylinder", "CylinderConstraints"),
    "KleinBottle": ("KleinBottle", "KleinBottleConstraints"),
    "MobiusStrip": ("MobiusStrip", "MobiusStripConstraints"),
    "OrbifoldI": ("OrbifoldI", "OrbifoldIConstraints"),
    "OrbifoldIHybrid": ("OrbifoldIHybrid", "OrbifoldIHybridConstraints"),
    "OrbifoldII": ("OrbifoldII", "OrbifoldIIConstraints"),
    "OrbifoldIIHexagon": ("OrbifoldII_hexagon", "OrbifoldIIHexagonConstraints"),
    "OrbifoldIIHybrid": ("OrbifoldIIHybrid", "OrbifoldIIHybridConstraints"),
    "OrbifoldIII": ("OrbifoldIII", "OrbifoldIIIConstraints"),
    "OrbifoldIV": ("OrbifoldIV", "OrbifoldIVConstraints"),
    "OrbifoldIVHybrid": ("OrbifoldIVHybrid", "OrbifoldIVHybridConstraints"),
    "ProjectivePlane": ("ProjectivePlane", "ProjectivePlaneConstraints"),
    "ReflectSquare": ("ReflectSquare", "ReflectSquareConstraints"),
    "Reflect442": ("Reflect442", "Reflect442Constraints"),
    "Reflect333": ("Reflect333", "Reflect333Constraints"),
    "Reflect632": ("Reflect632", "Reflect632Constraints"),
    "RightAngleHybrid": ("RightAngleHybrid", "RightAngleHybridConstraints"),
    "Torus": ("Torus", "TorusConstraints"),
    "TorusHexagon": ("Torus_hexagon", "TorusHexagonConstraints"),
}


def constraints_class(tiling_type):
    module, cls = TILINGS[tiling_type]
    return getattr(importlib.import_module(f"escher.OTE.tilings.{module}"), cls)


def square_mesh(resolution=10, num_labels=1):
    """Square [-1,1]^2 mesh and its 4 boundary sides, as built in Escher.init_mesh_and_solver."""
    import igl
    from escher.geometry.get_base_mesh import get_2d_square_mesh
    from escher.geometry.split_square_boundary import split_square_boundary

    points, faces, faces_split, mask = get_2d_square_mesh(resolution, num_labels=num_labels)
    sides = split_square_boundary(points, igl.boundary_loop(faces))
    return points, faces, sides


def hexagon_mesh(vertices_per_edge=9):
    from escher.geometry.get_base_mesh import get_hexagonal_mesh

    return get_hexagonal_mesh(vertices_per_edge=vertices_per_edge)


def mesh_for(tiling_type, resolution=10):
    if "Hexagon" in tiling_type:
        return hexagon_mesh(9)  # 2^3 + 1 vertices per edge, 217 vertices
    return square_mesh(resolution)


def edge_pairs(faces):
    """Same construction as Escher.init_mesh_and_solver."""
    import igl

    adjacency = igl.adjacency_list(faces)
    return np.asarray([(i, j) for i, row in enumerate(adjacency) for j in row if i < j])


def random_weights(n_edges, seed=0, w_range=0.95):
    """Positive Tutte weights in [r, 1-r] as in Escher.run (sigmoid then W_RANGE)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.sigmoid(torch.randn(n_edges, 1, generator=g))
    return w * w_range + (1 - w_range) / 2


def build_solver(tiling_type, resolution=10):
    from escher.OTE.core.OTESolver import OTESolver

    points, faces, sides = mesh_for(tiling_type, resolution)
    constraints = constraints_class(tiling_type)(points, sides)
    edges = edge_pairs(faces)
    return points, faces, sides, constraints, edges, OTESolver(edges, points, constraints)


def signed_areas(P, T):
    P = np.asarray(P, dtype=np.float64)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def coverage_counts(P, T, points, eps=1e-12):
    """For each query point, number of (non-degenerate) triangles of (P, T) that contain it."""
    P = np.asarray(P, dtype=np.float64)
    area = signed_areas(P, T)
    keep = np.abs(area) > eps
    a, b, c = P[T[keep, 0]], P[T[keep, 1]], P[T[keep, 2]]
    sign = np.sign(area[keep])[None]

    def edge(u, v):
        return (v[None, :, 0] - u[None, :, 0]) * (points[:, None, 1] - u[None, :, 1]) - (
            v[None, :, 1] - u[None, :, 1]
        ) * (points[:, None, 0] - u[None, :, 0])

    inside = (edge(b, c) * sign >= 0) & (edge(c, a) * sign >= 0) & (edge(a, b) * sign >= 0)
    return inside.sum(1)
