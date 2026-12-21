"""Base meshes (square, hexagon), boundary splitting, area loss, orientation check, vertex augmentation, OBJ export."""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from _core_helpers import signed_areas, square_mesh  # noqa: E402

import igl  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from escher.geometry.equal_area_loss import EqualAreaLoss  # noqa: E402
from escher.geometry.get_base_mesh import (  # noqa: E402
    get_2d_square_mesh,
    get_empty_2d_square_mesh,
    get_hexagonal_mesh,
    get_unit_test_target,
)
from escher.geometry.sanity_checks import check_triangle_orientation  # noqa: E402
from escher.geometry.split_square_boundary import split_square_boundary  # noqa: E402
from escher.geometry.split_tris import split_tris  # noqa: E402

# ----------------------------------------------------------------------------- square mesh


@pytest.mark.parametrize("res", [4, 8, 11])
def test_square_mesh_is_a_valid_triangulation_of_the_square(res):
    points, faces, faces_split, mask = get_2d_square_mesh(res)
    assert points.shape == (res * res, 2)
    assert faces.shape == (2 * (res - 1) ** 2, 3)
    assert points.min() == -1 and points.max() == 1
    area = signed_areas(points, faces)
    assert (area > 0).all() or (area < 0).all()  # consistently oriented, none degenerate
    assert abs(area.sum()) == pytest.approx(4.0)
    # manifold disk: Euler characteristic 1, every vertex used, one boundary loop of 4(res-1) vertices
    edges = igl.edges(faces)
    assert len(points) - len(edges) + len(faces) == 1
    assert len(np.unique(faces)) == len(points)
    assert len(igl.boundary_loop(faces)) == 4 * (res - 1)


def test_square_mesh_corner_triangles_do_not_span_the_corner():
    """The code flips the diagonal of two corner quads so that no triangle has its three vertices on the boundary
    (such a triangle would be degenerate once the boundary is constrained to a straight line)."""
    res = 6
    points, faces, *_ = get_2d_square_mesh(res)
    boundary = set(igl.boundary_loop(faces).tolist())
    all_on_boundary = [f for f in faces if all(v in boundary for v in f)]
    assert all_on_boundary == []


@pytest.mark.parametrize("num_labels", [1, 2, 4, 9])
def test_square_mesh_labels_partition_the_faces(num_labels):
    points, faces, faces_split, mask = get_2d_square_mesh(8, num_labels=num_labels)
    assert len(faces_split) == num_labels
    stacked = np.concatenate(faces_split)
    assert len(stacked) == len(faces)
    assert {tuple(f) for f in stacked} == {tuple(f) for f in faces}
    assert all(len(part) > 0 for part in faces_split)


def test_split_square_boundary_sides_and_corners():
    res = 7
    points, faces, sides = square_mesh(res)
    assert set(sides) == {"left", "top", "right", "bottom"}
    for name, side in sides.items():
        assert len(side) == res, name
    P = lambda i: tuple(points[i])  # noqa: E731
    # orientation used by all the tilings: top left->right, right top->bottom, bottom right->left, left bottom->top
    assert P(sides["top"][0]) == (-1, 1) and P(sides["top"][-1]) == (1, 1)
    assert P(sides["right"][0]) == (1, 1) and P(sides["right"][-1]) == (1, -1)
    assert P(sides["bottom"][0]) == (1, -1) and P(sides["bottom"][-1]) == (-1, -1)
    assert P(sides["left"][0]) == (-1, -1) and P(sides["left"][-1]) == (-1, 1)
    assert np.all(points[sides["top"], 1] == 1)
    assert np.all(np.diff(points[sides["top"], 0]) > 0)


def test_split_square_boundary_on_any_rectangle():
    points = np.array([[0, 0], [2, 0], [2, 1], [0, 1], [1, 0], [1, 1]], dtype=float)
    bdry = np.array([0, 4, 1, 2, 5, 3])
    sides = split_square_boundary(points, bdry)
    assert list(sides["bottom"]) == [1, 4, 0]
    assert list(sides["top"]) == [3, 5, 2]


# ----------------------------------------------------------------------------- hexagon


def test_hexagonal_mesh():
    vertices, faces, sides = get_hexagonal_mesh(vertices_per_edge=9)
    assert vertices.shape == (217, 2)  # 1 + 3 n (n + 1) with n = 8 rings
    area = signed_areas(vertices, faces)
    assert (area > 0).all() or (area < 0).all()
    assert abs(area.sum()) == pytest.approx(3 * np.sqrt(3) / 2, rel=1e-6)  # unit-circumradius hexagon
    assert sorted(sides) == list(range(6))
    for i in range(6):
        assert len(sides[i]) == 9
        assert sides[i][-1] == sides[(i + 1) % 6][0]  # consecutive sides share their corner
    np.testing.assert_allclose(vertices[sides[0][0]], [1, 0])


def test_hexagonal_mesh_rounds_down_to_power_of_two_plus_one():
    vertices, faces, sides = get_hexagonal_mesh(vertices_per_edge=12)
    assert len(sides[0]) == 9


def test_empty_square_and_unit_test_target():
    pts, faces, *_ = get_empty_2d_square_mesh(6)
    assert len(pts) == 4 * 6 - 4
    assert abs(signed_areas(pts, faces).sum()) == pytest.approx(4.0)
    pts, faces, *_ = get_unit_test_target(10)
    assert np.isfinite(pts).all() and len(faces) > 0


# ----------------------------------------------------------------------------- helpers


def test_split_tris_left_half():
    points, faces, *_ = get_2d_square_mesh(6)
    left = split_tris(points, faces)
    assert left.dtype == bool and left.any() and not left.all()
    assert (points[faces[left]][..., 0] < 0).all()


def test_equal_area_loss():
    points, faces, *_ = get_2d_square_mesh(6)
    V = torch.from_numpy(points).float()
    F = torch.from_numpy(faces).long()
    assert EqualAreaLoss.compute_area(V, F).item() == pytest.approx(4.0, rel=1e-5)
    loss = EqualAreaLoss()
    assert loss.equal_area_loss(V, [F, F]).item() == pytest.approx(0.0, abs=1e-8)
    Vg = V.clone().requires_grad_(True)
    value = loss.equal_area_loss(Vg, [F, F[: len(F) // 4]])
    assert value.item() > 0
    value.backward()
    assert torch.isfinite(Vg.grad).all() and Vg.grad.abs().sum() > 0
    assert len(loss.vals) == 2


def test_equal_area_loss_save_curves(tmp_path):
    points, faces, *_ = get_2d_square_mesh(4)
    loss = EqualAreaLoss()
    loss.save_curves(tmp_path / "empty.png")  # no values: nothing written
    assert not (tmp_path / "empty.png").exists()
    loss.equal_area_loss(torch.from_numpy(points).float(), [torch.from_numpy(faces)] * 2)
    loss.save_curves(tmp_path / "curves.png")
    assert (tmp_path / "curves.png").exists()


def test_check_triangle_orientation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    points, faces, *_ = get_2d_square_mesh(5)
    check_triangle_orientation(points, faces)
    check_triangle_orientation(points, faces[:, ::-1].copy())  # all reversed is still consistent
    check_triangle_orientation(torch.from_numpy(points), torch.from_numpy(faces))
    assert not (tmp_path / "triangle_orientation_error.pkl").exists()
    bad = faces.copy()
    bad[0] = bad[0, ::-1]
    check_triangle_orientation(points, bad)
    assert (tmp_path / "triangle_orientation_error.pkl").exists()


def test_vertex_augmentation(monkeypatch):
    from escher.geometry.vertex_augmentation import vertex_augmentation

    if not torch.cuda.is_available():  # GPU-only code: neutralise .cuda() to check the maths on CPU
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    torch.manual_seed(0)
    mapped = torch.randn(30, 2)
    R = torch.eye(2)
    out = vertex_augmentation(mapped, R, RANDOM_RIGID=True, IMAGE_BATCH_SIZE=3).cpu()
    assert out.shape == (3, 30, 3)
    torch.testing.assert_close(out[..., 2], torch.ones(3, 30))
    radii = out[..., :2].norm(dim=-1).max(dim=1).values
    torch.testing.assert_close(radii, torch.full((3,), 0.9))
    # the first element of the batch is never augmented: plain rescaling of the input
    torch.testing.assert_close(out[0, :, :2], 0.9 * mapped / mapped.norm(dim=1).max())
    assert not torch.allclose(out[1], out[0])
    same = vertex_augmentation(mapped, R, NO_DEFORMATION=True, IMAGE_BATCH_SIZE=2).cpu()
    torch.testing.assert_close(same[0], same[1])


def test_save_mesh(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    torchvision = pytest.importorskip("torchvision")
    if getattr(trimesh, "__file__", None) is None or getattr(torchvision, "__file__", None) is None:
        pytest.skip("trimesh / torchvision replaced by a stub module")
    from escher.geometry.save_mesh import save_mesh

    points, faces, *_ = get_2d_square_mesh(4)
    V = np.concatenate([points, np.zeros((len(points), 1))], axis=1)
    uv = (points + 1) / 2
    texture = torch.rand(1, 8, 8, 3)
    save_mesh(str(tmp_path / "tile.obj"), V, faces, uv, texture)
    assert (tmp_path / "tile.obj").exists()
    assert (tmp_path / "material_0.png").exists()
    loaded = trimesh.load(tmp_path / "tile.obj", process=False, force="mesh")
    assert len(loaded.faces) == len(faces)
