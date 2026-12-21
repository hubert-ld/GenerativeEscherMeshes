"""Steps 2 and 3 inside escher.main.Escher: parameter swap, rebake, remesh and checkpoint resume.

The Escher object is built on CPU without renderer nor Stable Diffusion (conftest.make_escher)."""
import json

import numpy as np
import pytest
import torch

from escher.geometry.rebake import triangle_stretch


def solve(e):
    w = torch.special.expit(e.W) * e.args.W_RANGE + (1 - e.args.W_RANGE) / 2
    return e.solver.solve(w)[0]


def deform(e, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        e.W.copy_(torch.randn_like(e.W) * 1.5)
    return solve(e)


def has(params, x):
    return any(p is x for p in params)


def adam_step(e):
    """One optimizer step on every parameter, so that Adam has a state for each."""
    e.optimizer.zero_grad()
    loss = solve(e).pow(2).sum() + e.color_parameters.sum()
    if e.chroma_parameters is not None:
        loss = loss + e.chroma_parameters.sum()
    loss.backward()
    e.optimizer.step()


def test_swap_parameter_keeps_other_optimizer_states(escher_factory):
    e = escher_factory()
    adam_step(e)
    old_color, W = e.color_parameters, e.W
    assert old_color in e.optimizer.state and W in e.optimizer.state
    e.swap_parameter("color_parameters", torch.zeros(1, 32, 32, 3))
    params = [p for g in e.optimizer.param_groups for p in g["params"]]
    assert has(params, e.color_parameters) and not has(params, old_color)
    assert e.color_parameters.shape == (1, 32, 32, 3) and e.color_parameters.requires_grad
    assert old_color not in e.optimizer.state and W in e.optimizer.state
    adam_step(e)  # the optimizer works with the new parameter


@pytest.mark.parametrize("param", ["rgb", "lumchroma"])
def test_rebake_method(escher_factory, param):
    e = escher_factory(TEXTURE_PARAM=param, CHROMA_RES=16)
    mapped = deform(e)
    blur = e.texel_blur(mapped)
    assert blur > 1.2  # random weights stretch the reference-square UVs
    e.rebake(mapped, resolution=96, tag="test")
    assert e.color_parameters.shape == (1, 96, 96, 3)
    if param == "lumchroma":
        assert e.chroma_parameters.shape == (1, 16, 16, 2)
    assert e.uv.shape == (1, len(e.points), 2)
    assert e.texel_blur(mapped) == pytest.approx(1.0, abs=1e-3)
    smax, _, _ = triangle_stretch(e.uv[0].numpy(), mapped.detach().numpy(), e.faces_npy, 96)
    assert smax.max() / smax.min() == pytest.approx(1.0, abs=1e-3)
    stats = [json.loads(l) for l in open(e.args.OUTPUT_DIR + "/rebake.jsonl")]
    assert stats[-1]["tag"] == "test" and stats[-1]["blur_before"] == pytest.approx(blur)
    assert e.rebake_count == 1
    adam_step(e)


def test_remesh_method(escher_factory):
    e = escher_factory(SPARSE_SOLVER=True, REMESH_FIT_ITERS=30)
    mapped = deform(e)
    adam_step(e)
    theta1 = e.global_map.theta1
    old_W = e.W
    n_old = len(e.points)
    e.remesh(12, mapped.detach())
    assert e.mesh_resolution == 12 and len(e.points) == 144 and e.uv.shape == (1, 144, 2)
    assert e.W.shape == (len(e.edge_pairs), 1)
    params = [p for g in e.optimizer.param_groups for p in g["params"]]
    assert has(params, e.W) and not has(params, old_W)
    assert e.global_map.theta1 is theta1 and has(params, theta1)  # global map kept, still optimised
    info = json.loads(open(e.args.OUTPUT_DIR + "/remesh.jsonl").read().splitlines()[-1])
    assert info["from"] == 6 and info["to"] == 12 and info["rms_final"] < 1e-2
    # same tile: same bounding box, and the UVs of the corners are unchanged
    new = solve(e).detach()
    assert torch.allclose(new.min(0).values, mapped.detach().min(0).values, atol=0.05)
    assert torch.allclose(new.max(0).values, mapped.detach().max(0).values, atol=0.05)
    corners = [int(np.argmin(((e.points - np.array(c)) ** 2).sum(1))) for c in [(-1, -1), (1, -1), (-1, 1), (1, 1)]]
    assert np.allclose(e.uv[0, corners].numpy(), [[0, 0], [1, 0], [0, 1], [1, 1]])
    assert n_old == 36
    adam_step(e)


def test_checkpoint_resume_after_remesh_and_rebake(escher_factory):
    e = escher_factory(SPARSE_SOLVER=True, REMESH_FIT_ITERS=10, TEXTURE_PARAM="lumchroma", CHROMA_RES=16)
    mapped = deform(e)
    adam_step(e)
    e.remesh(10, mapped.detach())
    mapped = solve(e).detach()
    e.rebake(mapped, resolution=80)
    adam_step(e)
    mapped = solve(e).detach()
    e.save_checkpoint(5, {"mapped": mapped})

    f = escher_factory(SPARSE_SOLVER=True, TEXTURE_PARAM="lumchroma", CHROMA_RES=16)  # fresh run, 6x6 mesh, 64^2 texture
    next_iter, loop_state = f.load_checkpoint()
    assert next_iter == 5 and f.mesh_resolution == 10 and f.rebake_count == 1
    for name in ["W", "color_parameters", "chroma_parameters"]:
        assert torch.equal(getattr(f, name).data, getattr(e, name).data)
    assert torch.equal(f.uv, e.uv)
    assert torch.allclose(solve(f), mapped, atol=1e-6)
    params = [p for g in f.optimizer.param_groups for p in g["params"]]
    assert has(params, f.W) and has(params, f.color_parameters) and has(params, f.chroma_parameters)
    adam_step(f)


def test_colorisation_of_a_remeshed_run_with_rebake(escher_factory, tmp_path):
    """INIT_FROM_PKL on a results.pkl written after a remesh: the mesh is rebuilt at the pkl's resolution,
    and REBAKE_AT_FREEZE resamples its texture on uniform UVs."""
    import pickle

    e = escher_factory(SPARSE_SOLVER=True, REMESH_FIT_ITERS=10)
    mapped = deform(e)
    e.remesh(10, mapped.detach())
    V = solve(e).detach()
    pkl = tmp_path / "results.pkl"
    with open(pkl, "wb") as fh:
        pickle.dump({"V": V.numpy(), "T": e.faces_npy, "UV": e.uv[0].numpy(), "R": np.eye(2, dtype=np.float32),
                     "texture": torch.rand(3, 64, 64).numpy(), "w_solver_input": torch.rand(len(e.edge_pairs), 1)}, fh)

    f = escher_factory(INIT_FROM_PKL=str(pkl), REBAKE_AT_FREEZE=True, TEXTURE_RES=96, SPARSE_SOLVER=True)
    assert f.mesh_resolution == 6
    mapped_f, V_f, A, w = f.init_from_pkl()
    assert f.mesh_resolution == 10 and f.faces_npy.shape == e.faces_npy.shape
    assert torch.allclose(mapped_f, V, atol=1e-6)
    assert f.color_parameters.shape == (1, 96, 96, 3)
    assert f.texel_blur(mapped_f) == pytest.approx(1.0, abs=1e-3)
    assert json.load(open(f.args.OUTPUT_DIR + "/rebake.json"))["new"]["density_spread_max_over_min"] < 1.01
