"""SparseSystem: each constraint generator must encode exactly the equation stated in its comment.

Unknowns are laid out as X = [x_0..x_{n-1}, y_0..y_{n-1}]. For each generator we build a vector that satisfies
the stated equation (residual 0) and one that violates it (residual > 0).
"""
import math
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import _core_helpers  # noqa: E402,F401

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from escher.OTE.core.SparseSystem import SparseSystem  # noqa: E402

N = 12


def dense(sp):
    I, J, V, b = sp.aggregate()
    A = np.zeros((I.max() + 1, 2 * sp.n_vertices))
    np.add.at(A, (I, J), V)
    return A, b


def residual(sp, xy):
    A, b = dense(sp)
    X = np.concatenate([xy[:, 0], xy[:, 1]])
    return np.abs(A @ X - b).max()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_aggregate_stacks_blocks_without_overlap():
    sp = SparseSystem(N)
    sp.generate_fixed_constraints(np.array([0, 1]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    sp.generate_translation_constraint(np.array([2, 3]), np.array([4, 5]), np.array([1.0, -1.0]))
    I, J, V, b = sp.aggregate()
    assert len(I) == len(J) == len(V)
    # 2 fixed points (x and y) = 4 rows, then 2 pairs x 2 coords = 4 rows
    assert I.max() + 1 == len(b) == 8
    assert set(np.unique(I)) == set(range(8))


def test_fixed_constraints(rng):
    sp = SparseSystem(N)
    idx = np.array([3, 7])
    pts = np.array([[0.5, -1.0], [2.0, 0.25]])
    sp.generate_fixed_constraints(idx, pts)
    xy = rng.normal(size=(N, 2))
    xy[idx] = pts
    assert residual(sp, xy) < 1e-12
    xy[3, 1] += 0.1
    assert residual(sp, xy) == pytest.approx(0.1)


def test_fixed_constraints_x_and_y_only_touch_one_coordinate(rng):
    sp = SparseSystem(N)
    sp.generate_fixed_constraints_x(np.array([1]), np.array([5.0]))
    sp.generate_fixed_constraints_y(np.array([2]), np.array([-5.0]))
    xy = rng.normal(size=(N, 2))
    xy[1, 0] = 5.0
    xy[2, 1] = -5.0
    assert residual(sp, xy) < 1e-12
    xy[1, 1] += 3  # y of vertex 1 is free
    xy[2, 0] += 3  # x of vertex 2 is free
    assert residual(sp, xy) < 1e-12


@pytest.mark.parametrize("reflect_x", [False, True])
def test_translation_constraint(rng, reflect_x):
    sp = SparseSystem(N)
    s1, s2 = np.array([0, 1, 2]), np.array([5, 6, 7])
    delta = np.array([2.0, -0.5])
    sp.generate_translation_constraint(s1, s2, delta, reflect_x=reflect_x)
    xy = rng.normal(size=(N, 2))
    # side2_x * sgn - side1_x = delta_x ; side2_y - side1_y = delta_y
    sgn = -1 if reflect_x else 1
    xy[s2, 0] = (xy[s1, 0] + delta[0]) * sgn
    xy[s2, 1] = xy[s1, 1] + delta[1]
    assert residual(sp, xy) < 1e-12
    xy[6, 1] += 1
    assert residual(sp, xy) > 0.5


def test_translation_constraint_y(rng):
    sp = SparseSystem(N)
    s1, s2 = np.array([0, 1]), np.array([4, 5])
    sp.generate_translation_constraint_y(s1, s2, np.array([3.0]))
    xy = rng.normal(size=(N, 2))
    xy[s2, 1] = xy[s1, 1] + 3.0
    assert residual(sp, xy) < 1e-12


@pytest.mark.parametrize("angle", [math.pi / 2, 2 * math.pi / 3, math.pi])
def test_rotation_constraints(rng, angle):
    sp = SparseSystem(N)
    side1, side2 = np.array([0, 1, 2, 3]), np.array([8, 9, 10, 11])
    centre = np.array([-1.0, 1.0])
    sp.generate_rotation_constraints(side1, side2, angle, centre.copy())
    xy = rng.normal(size=(N, 2))
    R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    # R (side1 - centre) = side2 - centre
    xy[side2] = (xy[side1] - centre) @ R.T + centre
    assert residual(sp, xy) < 1e-12
    xy[9] += 0.3
    assert residual(sp, xy) > 0.1


def test_rotation_constraints_leaves_centre_unchanged():
    """The generator must not modify the caller's centre array (tilings reuse their corner coordinates)."""
    sp = SparseSystem(N)
    centre = np.array([1.0, -1.0])
    sp.generate_rotation_constraints(np.array([0]), np.array([1]), math.pi / 2, centre)
    np.testing.assert_array_equal(centre, [1.0, -1.0])


def test_straight_line_constraint(rng):
    sp = SparseSystem(N)
    side = np.array([2, 3, 4, 5])
    normal = np.array([-1.0, 0.0])  # vertical line: all x equal
    sp.generate_straight_line_constraint(side, normal)
    xy = rng.normal(size=(N, 2))
    xy[side, 0] = 0.7
    assert residual(sp, xy) < 1e-12
    xy[4, 0] = 0.8
    assert residual(sp, xy) > 0.05


@pytest.mark.parametrize("x_axis", [True, False])
@pytest.mark.parametrize("reflect", [False, True])
def test_relative_translation_constraint(rng, x_axis, reflect):
    sp = SparseSystem(N)
    side1, side2 = np.array([1, 2, 3]), np.array([7, 8, 9])
    p1, p2 = 0, 6
    shift = 0.25
    sp.generate_relative_translation_constraint(side1, p1, side2, p2, x_axis, reflect=reflect, shift=shift)
    c = 0 if x_axis else 1
    sign = -1 if reflect else 1
    xy = rng.normal(size=(N, 2))
    # (side2_i - p2) = sign * (side1_i - p1) + shift, on the chosen coordinate only
    xy[side2, c] = xy[p2, c] + sign * (xy[side1, c] - xy[p1, c]) + shift
    assert residual(sp, xy) < 1e-12
    xy[side2, 1 - c] += 5  # other coordinate is free
    assert residual(sp, xy) < 1e-12


@pytest.mark.parametrize("x_axis", [True, False])
def test_relative_sum_constraint(rng, x_axis):
    sp = SparseSystem(N)
    side1, side2 = np.array([1, 2]), np.array([7, 8])
    sp.generate_relative_sum_constraint(side1, 0, side2, 6, x_axis, sum=1.5)
    c = 0 if x_axis else 1
    xy = rng.normal(size=(N, 2))
    xy[side2, c] = 1.5 - (xy[side1, c] - xy[0, c]) + xy[6, c]
    assert residual(sp, xy) < 1e-12


def test_sum_along_line_constraint(rng):
    sp = SparseSystem(N)
    normal = np.array([0.6, 0.8])
    sp.generate_sum_along_line_constraints(2, 5, normal, 1.0)
    xy = rng.normal(size=(N, 2))
    # (p1 + p2) . n = val  -> solve for p2_x
    xy[5, 0] = (1.0 - (xy[2, 1] + xy[5, 1]) * normal[1]) / normal[0] - xy[2, 0]
    assert residual(sp, xy) < 1e-12
