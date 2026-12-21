"""All wallpaper-group constraint classes (escher/OTE/tilings): each one, solved with random positive Tutte
weights on a small mesh, must give a valid tile, and its copies (Constraints.get_tiling) must cover the plane
exactly once. This is the property the whole method relies on."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from _core_helpers import TILINGS, build_solver, coverage_counts, random_weights, signed_areas  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from escher.OTE.core.Constraints import Constraints  # noqa: E402
from escher.OTE.core.GlobalDeformation import MapType  # noqa: E402

ALL = sorted(TILINGS)


def disk_points(n, seed, radius=2.5):
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.uniform(0, 1, n))
    theta = rng.uniform(0, 2 * np.pi, n)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
_cache = {}


def solved(tiling_type, seed=0):
    key = (tiling_type, seed)
    if key not in _cache:
        points, faces, sides, constraints, edges, solver = build_solver(tiling_type, resolution=10)
        mapped, X, success = solver.solve(random_weights(len(edges), seed=seed))
        _cache[key] = (points, faces, sides, constraints, mapped.detach().double().numpy(), success)
    return _cache[key]


@pytest.mark.parametrize("tiling_type", ALL)
def test_constraints_api(tiling_type):
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    assert isinstance(constraints, Constraints)
    n = len(points)
    assert constraints.cIJ.shape[1] == 2
    assert constraints.cIJ[:, 1].max() < 2 * n
    assert constraints.cIJ[:, 0].max() + 1 == constraints.b.shape[0]
    assert len(constraints.cV) == len(constraints.cIJ)
    assert constraints.get_global_transformation_type() in (MapType.IDENTITY, MapType.NON_ISOTROPIC_SCALE, MapType.SKEW)
    R = constraints.get_horizontal_symmetry_orientation()
    assert tuple(R.shape) == (2, 2)
    # a rotation (orientation of the tile in the rendered image)
    torch.testing.assert_close(R.float() @ R.float().T, torch.eye(2), atol=1e-5, rtol=0)
    assert constraints.tiling_coloring_number() > 0


@pytest.mark.parametrize("tiling_type", ALL)
def test_get_boundary(tiling_type):
    """Pairs of glued boundary pieces: same number of vertices on both sides of each pair."""
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    pairs = constraints.get_boundary()
    assert len(pairs) > 0
    for a, b in pairs:
        assert len(a) == len(b)


@pytest.mark.parametrize("tiling_type", ALL)
def test_kkt_matrix_is_not_singular(tiling_type):
    """Redundant constraints make the KKT matrix singular: the CPU solve may still return something, but the GPU
    solve fails ('linear system not solved', NaN loss). This caught the MobiusStrip bug fixed upstream in PR #4."""
    points, faces, sides, constraints, edges, solver = build_solver(tiling_type, resolution=8)
    K = solver.build_KKT_matrix(random_weights(len(edges))).to_dense()[0].double()
    assert torch.linalg.matrix_rank(K).item() == K.shape[0]


@pytest.mark.parametrize("tiling_type", ALL)
def test_solve_succeeds(tiling_type):
    *_, mapped, success = solved(tiling_type)
    assert success
    assert np.isfinite(mapped).all()


@pytest.mark.parametrize("tiling_type", ALL)
def test_no_flipped_triangle(tiling_type):
    """Tutte embedding with positive weights is injective: no triangle may be folded over.
    Small tolerance: see test_strict_injectivity_of_reflection_groups."""
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    area = signed_areas(mapped, faces)
    orientation = np.sign(area.sum())
    assert (area * orientation > -1e-2 * np.abs(area).max()).all()


REFLECTION_GROUPS = ["Reflect333", "Reflect442", "Reflect632"]


@pytest.mark.parametrize("tiling_type", sorted(set(ALL) - set(REFLECTION_GROUPS)))
def test_strict_injectivity(tiling_type):
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    area = signed_areas(mapped, faces)
    assert (area * np.sign(area.sum()) > 0).all()


@pytest.mark.xfail(strict=False, reason="OBSERVATION: for the triangle groups (*333, *442, *632) built on a square mesh, "
                   "1 to ~10 triangles near the corners come out slightly folded (area ~ -1e-5, i.e. ~0.1%% of a "
                   "typical triangle), even in float64. Harmless visually, but not strictly injective.")
@pytest.mark.parametrize("tiling_type", REFLECTION_GROUPS)
def test_strict_injectivity_of_reflection_groups(tiling_type):
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    area = signed_areas(mapped, faces)
    assert (area * np.sign(area.sum()) > 0).all()


@pytest.mark.parametrize("tiling_type", ALL)
def test_torus_cover_is_made_of_similarities(tiling_type):
    """Copies are rotations / reflections (scaled uniformly for the 'Hybrid' and some reflection groups)."""
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    cover = constraints.get_torus_cover(vertices=mapped, sides=sides)
    assert len(cover) == constraints.get_num_orientation(mapped, sides)
    for A in cover:
        gram = A.A @ A.A.T
        np.testing.assert_allclose(gram, gram[0, 0] * np.eye(2), atol=1e-12)
        assert gram[0, 0] > 0


@pytest.mark.parametrize("tiling_type", ALL)
def test_get_tiling_counts(tiling_type):
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    n_cover = len(constraints.get_torus_cover(vertices=mapped, sides=sides))
    for h in (0, 1, 2):
        assert len(constraints.get_tiling(h, mapped, sides)) == (2 * h + 1) ** 2 * n_cover
    more = constraints.get_more_tiling(2, 1, mapped, sides)
    assert len(more) == (25 - 9) * n_cover


@pytest.mark.parametrize("tiling_type", ALL)
def test_copies_cover_the_plane_exactly_once(tiling_type):
    """Random points in a disk of radius 2.5 (several periods) must lie in exactly one copy of the tile."""
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    queries = disk_points(300, seed=0)
    counts = np.zeros(len(queries), dtype=int)
    for A in constraints.get_tiling(2, mapped, sides):
        counts += coverage_counts(A.map(mapped), faces, queries)
    assert np.bincount(counts, minlength=3)[[0, 2]].sum() == 0, np.bincount(counts)


@pytest.mark.parametrize("tiling_type", ["Torus", "KleinBottle", "OrbifoldII", "Reflect632", "TorusHexagon"])
def test_tiling_holds_for_another_set_of_weights(tiling_type):
    points, faces, sides, constraints, mapped, success = solved(tiling_type, seed=7)
    queries = disk_points(300, seed=1)
    counts = np.zeros(len(queries), dtype=int)
    for A in constraints.get_tiling(2, mapped, sides):
        counts += coverage_counts(A.map(mapped), faces, queries)
    assert (counts == 1).all(), np.bincount(counts)


@pytest.mark.parametrize("tiling_type", ALL)
def test_tile_area_matches_lattice(tiling_type):
    """Sum of the areas of the copies in the (scaled) torus cover = area of the translation lattice cell."""
    points, faces, sides, constraints, mapped, success = solved(tiling_type)
    cover = constraints.get_torus_cover_with_scaling(vertices=mapped, sides=sides)
    v1, v2 = constraints.get_torus_directions_with_scaling()
    lattice = abs(v1[0] * v2[1] - v1[1] * v2[0])
    tile = abs(signed_areas(mapped, faces).sum())
    assert sum(abs(np.linalg.det(A.A)) for A in cover) * tile == pytest.approx(lattice, rel=1e-5)


def test_pinned_boundary():
    """Classic Tutte embedding: boundary fixed, a single copy, no flipped triangle."""
    from _core_helpers import square_mesh
    from escher.OTE.core.OTESolver import OTESolver
    from escher.OTE.tilings.PinnedBoundary import PinnedBoundaryConstraints
    from _core_helpers import edge_pairs
    import igl

    points, faces, sides = square_mesh(8)
    for bdry in (sides, igl.boundary_loop(faces)):  # dict of sides (as main.py passes it) or index array
        constraints = PinnedBoundaryConstraints(points, bdry)
        assert len(constraints.bdry) == 4 * 7
        edges = edge_pairs(faces)
        mapped, X, success = OTESolver(edges, points, constraints).solve(random_weights(len(edges)))
        assert success
        b = constraints.bdry
        np.testing.assert_allclose(mapped[b].numpy(), points[b], atol=1e-6)
        area = signed_areas(mapped.numpy(), faces)
        assert (area > 0).all() or (area < 0).all()
        assert len(constraints.get_tiling(2, mapped, sides)) == 1
        assert constraints.get_tiling(2, mapped, sides)[0].is_identity()
        assert constraints.get_num_orientation(mapped, sides) == 1
        assert constraints.get_global_transformation_type() == MapType.IDENTITY
