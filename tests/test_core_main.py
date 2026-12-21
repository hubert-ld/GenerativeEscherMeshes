"""escher/main.py on CPU, without renderer nor guidance: configuration handling, mesh / solver / optimizer set-up,
texture parametrisations, schedulers and checkpoints. (Rebake / INIT_FROM_PKL are tested in test_main_remesh_rebake.py.)"""
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from _core_helpers import REPO_ROOT, TILINGS, signed_areas  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

main = pytest.importorskip("escher.main")
Escher = main.Escher
BASE_YAML = os.path.join(REPO_ROOT, "escher", "configs", "base.yaml")


def make(tmp_path, init=("mesh", "optimizer"), **overrides):
    """Escher object on CPU, built step by step (Escher.__init__ would load Stable Diffusion)."""
    args = OmegaConf.merge(
        OmegaConf.load(BASE_YAML),
        OmegaConf.create(
            {"OUTPUT_DIR": str(tmp_path), "DEVICE": "cpu", "TILING_TYPE": "Torus", "MESH_RESOLUTION": 6,
             "PROMPT": ["a test tile"], "TEXTURE_RES": 16, "N_STEPS": 100, "ONLY_TEXTURE_FROM_THIS_POINT": 100}
        ),
        OmegaConf.create(overrides),
    )
    e = object.__new__(Escher)
    e.args = args
    e.device = torch.device("cpu")
    if "mesh" in init:
        e.init_mesh_and_solver()
    if "optimizer" in init:
        e.init_optimizer()
    return e


# ----------------------------------------------------------------------------- configuration


def test_base_config_is_consistent():
    args = OmegaConf.load(BASE_YAML)
    assert args.MESH_RESOLUTION % 2 == 0
    assert args.ONLY_TEXTURE_FROM_THIS_POINT <= args.N_STEPS
    assert args.SCHEDULER in ("step", "cosine", "linear")
    assert args.LOSS in ("sds", "csd", "nfsd", "bridge", "apg")
    assert args.LOSS_COLOR in (None, "sds", "csd", "nfsd", "bridge", "apg")
    assert args.TEXTURE_PARAM in ("rgb", "lumchroma")
    assert args.UV in ("FIXED", "SPATIAL")
    assert args.GUIDANCE in ("SD", "IF")
    assert args.TILING_TYPE in TILINGS
    assert 0 < args.W_RANGE <= 1


@pytest.fixture
def fake_cli(monkeypatch, tmp_path):
    """Run Escher.__init__ with the given command line, without loading any model."""
    for name in ("init_renderer", "init_guidance", "init_backgrounds", "get_embeddings", "init_mesh_and_solver",
                 "init_optimizer", "init_loss", "init_symmetry_experiment"):
        monkeypatch.setattr(Escher, name, lambda self: None)

    def run(*cli):
        monkeypatch.setattr(sys, "argv", ["escher.main", f"OUTPUT_DIR={tmp_path}", "DEVICE=cpu", *cli])
        return Escher()

    return run


def test_cli_overrides_and_config_is_saved(fake_cli, tmp_path):
    e = fake_cli("TILING_TYPE=OrbifoldI", "N_STEPS=12")
    assert e.args.TILING_TYPE == "OrbifoldI" and e.args.N_STEPS == 12
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert saved.TILING_TYPE == "OrbifoldI" and saved.N_STEPS == 12
    assert (tmp_path / "intermediate").is_dir()
    # the saved config replays the run
    assert OmegaConf.to_container(saved) == OmegaConf.to_container(e.args)


def test_done_flag_makes_relaunch_a_no_op(fake_cli, tmp_path):
    (tmp_path / "DONE").touch()
    with pytest.raises(SystemExit) as exc:
        fake_cli()
    assert exc.value.code == 0
    assert not (tmp_path / "config.yaml").exists()


def test_lumchroma_requires_a_clamped_texture_map(fake_cli):
    with pytest.raises(AssertionError):
        fake_cli("TEXTURE_PARAM=lumchroma", "USE_HSV=True")
    e = fake_cli("TEXTURE_PARAM=lumchroma")
    assert e.args.TEXTURE_PARAM == "lumchroma"


# ----------------------------------------------------------------------------- mesh and solver


@pytest.mark.parametrize("tiling_type", sorted(TILINGS))
def test_constraints_from_args(tmp_path, tiling_type):
    from _core_helpers import constraints_class, mesh_for

    e = make(tmp_path, init=(), TILING_TYPE=tiling_type)
    points, faces, sides = mesh_for(tiling_type)
    assert isinstance(e.constraints_from_args(points, sides), constraints_class(tiling_type))


def test_pinned_boundary_run_set_up(tmp_path):
    from escher.OTE.tilings.PinnedBoundary import PinnedBoundaryConstraints

    e = make(tmp_path, init=("mesh",), TILING_TYPE="PinnedBoundary")
    assert isinstance(e.constraint_data, PinnedBoundaryConstraints)
    mapped, _, success = e.solver.solve(torch.sigmoid(e.W) * 0.95 + 0.025)
    assert success
    np.testing.assert_allclose(mapped[e.bdry].detach().numpy(), e.points[e.bdry], atol=1e-6)


def test_unknown_tiling_type_raises(tmp_path):
    e = make(tmp_path, init=(), TILING_TYPE="Nope")
    with pytest.raises(Exception, match="unknown tiling type"):
        e.constraints_from_args(None, None)


def test_init_mesh_and_solver(tmp_path):
    e = make(tmp_path, init=("mesh",))
    n = 6 * 6
    assert e.points.shape == (n, 2)
    assert e.uv.shape == (1, n, 2) and e.uv.min() == 0 and e.uv.max() == 1
    # every mesh edge exactly once, as (i, j) with i < j
    assert (e.edge_pairs[:, 0] < e.edge_pairs[:, 1]).all()
    assert len({tuple(p) for p in e.edge_pairs}) == len(e.edge_pairs) == 3 * n - 3 - len(e.bdry)
    assert e.W.shape == (len(e.edge_pairs), 1)
    assert set(e.sides) == {"left", "top", "right", "bottom"}
    assert len(e.faces_split) == 1 and e.faces_split[0].dtype == torch.int32
    mapped, _, success = e.solver.solve(torch.sigmoid(e.W) * 0.95 + 0.025)
    assert success
    area = signed_areas(mapped.detach().numpy(), e.faces_npy)
    assert (area > 0).all() or (area < 0).all()
    A = e.global_map.get_matrix(True, e.constraint_data.get_global_transformation_type())
    assert torch.det(A).item() == pytest.approx(1.0, abs=1e-5)


def test_init_mesh_and_solver_hexagon(tmp_path):
    e = make(tmp_path, init=("mesh",), TILING_TYPE="TorusHexagon", MESH_RESOLUTION=10)
    assert sorted(e.sides) == list(range(6))
    assert e.solver.solve(torch.full((len(e.edge_pairs), 1), 0.5))[2]


def test_multiple_prompts_split_the_tile(tmp_path):
    e = make(tmp_path, init=("mesh",), PROMPT=["a", "b", "c", "d"])
    assert len(e.faces_split) == 4
    assert sum(len(f) for f in e.faces_split) == len(e.faces_npy)


@pytest.mark.parametrize("overrides", [{"MESH_RESOLUTION": 7}, {"PROMPT": ["a", "b", "c"]}])
def test_invalid_mesh_settings(tmp_path, overrides):
    with pytest.raises(AssertionError):
        make(tmp_path, init=("mesh",), **overrides)


def test_prompt_given_as_a_string_is_counted_in_characters(tmp_path):
    """PROMPT from base.yaml / the command line is a string; it is wrapped in a list only in get_embeddings.
    init_mesh_and_solver must therefore run after get_embeddings (as in __init__), else len(PROMPT) counts
    characters: a 49-character prompt trips the 'square number of prompts' assertion."""
    with pytest.raises(AssertionError):
        make(tmp_path, init=("mesh",), PROMPT="x" * 49 + "y")


# ----------------------------------------------------------------------------- texture and optimizer


def test_init_optimizer_param_groups(tmp_path):
    e = make(tmp_path)
    assert e.color_parameters.shape == (1, 16, 16, 3)
    groups = e.optimizer.param_groups
    assert len(groups) == 5  # W, theta1, theta2, singular value, texture
    assert groups[0]["params"][0] is e.W and groups[0]["lr"] == e.args.LR
    assert groups[1]["lr"] == pytest.approx(e.args.LR / 20)
    assert groups[3]["lr"] == pytest.approx(e.args.LR / 40)
    assert groups[4]["params"][0] is e.color_parameters and groups[4]["lr"] == e.args.LR_COLOR
    assert e.chroma_parameters is None
    assert hasattr(e, "scheduler")


def test_default_texture_resolution(tmp_path):
    e = make(tmp_path, TEXTURE_RES=None, PROMPT=["a", "b", "c", "d"])
    assert e.color_parameters.shape[1] == max(1024, 512 * 4)


def test_no_deformation_optimises_only_the_texture(tmp_path):
    e = make(tmp_path, NO_DEFORMATION=True)
    assert [g["params"][0] for g in e.optimizer.param_groups] == [e.color_parameters]


def test_per_edge_colours_without_texture_map(tmp_path):
    e = make(tmp_path, OPTIMISE_TEXTURE_MAP=False)
    assert e.color_parameters.shape == (len(e.edge_pairs), 3)


def test_build_texture_bw_and_rgb(tmp_path):
    e = make(tmp_path, BW=True)
    tex = e.build_texture(0)
    assert tex.shape == (1, 16, 16, 3)
    torch.testing.assert_close(tex[..., 0], tex[..., 1])
    torch.testing.assert_close(tex[..., 0], e.color_parameters[..., 0])
    assert e.tiling_color_strategy() == "PERIODIC"
    e = make(tmp_path, BW=False)
    assert e.build_texture(0) is e.color_parameters
    assert e.tiling_color_strategy() == "ALREADY_HAS_COLOR"


def test_build_texture_lumchroma(tmp_path):
    e = make(tmp_path, TEXTURE_PARAM="lumchroma", CHROMA_RES=4, CHROMA_MAX=0.3, COLOR_FROM_STEP=10)
    assert e.chroma_parameters.shape == (1, 4, 4, 2)
    assert len(e.optimizer.param_groups) == 6 and e.optimizer.param_groups[5]["lr"] == e.args.LR_CHROMA
    assert e.tiling_color_strategy() == "ALREADY_HAS_COLOR"
    with torch.no_grad():
        e.color_parameters.uniform_(0.3, 0.7)
        e.chroma_parameters.normal_()
    Y = e.color_parameters[..., 0]
    grey = e.build_texture(5)  # before COLOR_FROM_STEP: grey
    torch.testing.assert_close(grey, Y[..., None].expand(-1, -1, -1, 3))
    rgb = e.build_texture(10)
    assert not torch.allclose(rgb[..., 0], rgb[..., 1])
    assert rgb.min() >= 0 and rgb.max() <= 1
    unclipped = ((rgb > 0) & (rgb < 1)).all(-1)
    assert unclipped.float().mean() > 0.5
    # where nothing is clipped, the chroma does not change the BT.601 luma
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    torch.testing.assert_close(luma[unclipped], Y[unclipped], atol=1e-4, rtol=0)
    # |Cb|, |Cr| <= CHROMA_MAX
    cb = (rgb[..., 2] - Y)[unclipped] / 1.772
    cr = (rgb[..., 0] - Y)[unclipped] / 1.402
    assert cb.abs().max() <= 0.3 + 1e-5 and cr.abs().max() <= 0.3 + 1e-5
    # gradients reach both parameter maps
    rgb.sum().backward()
    assert e.color_parameters.grad is not None and e.chroma_parameters.grad is not None


# ----------------------------------------------------------------------------- schedulers


def test_step_scheduler_divides_lr_by_10_at_80_percent(tmp_path):
    e = make(tmp_path, SCHEDULER="step", N_STEPS=50)
    lr0 = e.optimizer.param_groups[0]["lr"]
    for _ in range(40):
        e.optimizer.step()
        e.scheduler.step()
    assert e.optimizer.param_groups[0]["lr"] == pytest.approx(lr0 / 10)
    e.init_scheduler(remaining_steps=10)  # texture-only phase: decay at step 8
    assert e.scheduler.step_size == 8


def test_unknown_scheduler(tmp_path):
    with pytest.raises(Exception, match="Unknown scheduler"):
        make(tmp_path, SCHEDULER="nope")


def _lrs(e, n):
    out = []
    for _ in range(n):
        out.append(e.optimizer.param_groups[0]["lr"])
        e.optimizer.step()
        e.scheduler.step()
    return out


def test_cosine_scheduler(tmp_path):
    e = make(tmp_path, SCHEDULER="cosine", N_STEPS=400)
    lrs = _lrs(e, 101)
    assert lrs[0] == 0.0 and lrs[100] == pytest.approx(e.args.LR)  # 100 warm-up steps
    assert lrs[50] == pytest.approx(e.args.LR / 2)


def test_linear_scheduler(tmp_path):
    e = make(tmp_path, SCHEDULER="linear", N_STEPS=300)
    lrs = _lrs(e, 301)
    assert lrs[100] == pytest.approx(e.args.LR)
    assert lrs[200] == pytest.approx(e.args.LR / 2)
    assert lrs[300] == 0.0
    e.init_scheduler(remaining_steps=150)  # texture-only phase: decays over the remaining steps
    assert e.scheduler.lr_lambdas[0](150) == 0.0


# ----------------------------------------------------------------------------- checkpoints


def _train_a_bit(e, steps=2):
    for _ in range(steps):
        e.optimizer.zero_grad()
        w = torch.sigmoid(e.W) * 0.95 + 0.025
        mapped = e.solver.solve(w)[0]
        loss = (mapped**2).sum() + e.build_texture(0).mean() + e.global_map.get_matrix(True, 2).sum()
        loss.backward()
        e.optimizer.step()
        e.scheduler.step()
    return mapped


def test_checkpoint_round_trip(tmp_path):
    e = make(tmp_path)
    mapped = _train_a_bit(e)
    e.save_checkpoint(7, {"mapped": mapped, "note": "x"})
    assert os.path.exists(e.checkpoint_path()) and not os.path.exists(e.checkpoint_path() + ".tmp")
    saved = {k: v.detach().clone() for k, v in [("W", e.W), ("tex", e.color_parameters), ("t1", e.global_map.theta1)]}
    lr = e.optimizer.param_groups[0]["lr"]
    expected_next = torch.rand(3)  # RNG state is part of the checkpoint

    f = make(tmp_path)
    next_iter, loop_state = f.load_checkpoint()
    assert next_iter == 7
    torch.testing.assert_close(loop_state["mapped"], mapped.detach())
    assert loop_state["note"] == "x"
    torch.testing.assert_close(f.W.detach(), saved["W"])
    torch.testing.assert_close(f.color_parameters.detach(), saved["tex"])
    torch.testing.assert_close(f.global_map.theta1.detach(), saved["t1"])
    assert f.optimizer.param_groups[0]["lr"] == pytest.approx(lr)
    assert f.optimizer.state[f.W]["step"] == e.optimizer.state[e.W]["step"]
    torch.testing.assert_close(torch.rand(3), expected_next)
    # the restored optimizer still drives the restored parameters
    before = f.W.detach().clone()
    _train_a_bit(f, 1)
    assert not torch.equal(before, f.W.detach())


def test_checkpoint_after_texture_only_switch(tmp_path):
    e = make(tmp_path, ONLY_TEXTURE_FROM_THIS_POINT=5)
    e.optimizer = torch.optim.Adam(e.texture_param_groups(), lr=e.args.LR)  # what run() does at the switch
    e.init_scheduler(remaining_steps=e.args.N_STEPS - 5)
    e.build_texture(0).sum().backward()
    e.optimizer.step()
    e.save_checkpoint(6, {})
    f = make(tmp_path, ONLY_TEXTURE_FROM_THIS_POINT=5)
    f.load_checkpoint()
    assert [g["params"][0] for g in f.optimizer.param_groups] == [f.color_parameters]


def test_checkpoint_warns_when_config_changed(tmp_path, capsys):
    e = make(tmp_path)
    e.save_checkpoint(1, {})
    f = make(tmp_path, LR_COLOR=0.5)
    f.load_checkpoint()
    assert "LR_COLOR" in capsys.readouterr().out
