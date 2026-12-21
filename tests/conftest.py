"""Shared pytest configuration for the escher tests.

- puts the repository root on sys.path (run `pytest` from the root, or `pytest tests/`);
- `ote_square`: square reference mesh + orbifold constraints + OTE solver, small and CPU-only;
- `escher_main`: the escher.main module importable without CUDA: modules that only exist on the GPU
  machines (nvdiffrast, the Stable Diffusion guidance, ...) are replaced by empty stubs when missing.
  Nothing that needs them is called by the tests.

All tests are meant to be fast (CPU, small meshes, no model download).
"""
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def build_square_ote(resolution, tiling="OrbifoldIII", sparse=False):
    """(points, faces, edge_pairs, sides, constraint_data, solver) exactly as Escher.init_mesh_and_solver."""
    import igl
    from escher.geometry import split_square_boundary
    from escher.geometry.get_base_mesh import get_2d_square_mesh
    from escher.OTE.core import OTESolver

    points, faces, _, _ = get_2d_square_mesh(resolution)
    bdry = igl.boundary_loop(faces)
    sides = split_square_boundary.split_square_boundary(points, bdry)
    adjacency = igl.adjacency_list(faces)
    edge_pairs = np.asarray([(i, j) for i, r in enumerate(adjacency) for j in r if i < j])
    module = importlib.import_module(f"escher.OTE.tilings.{tiling}")
    constraint_data = getattr(module, f"{tiling}Constraints")(points, sides)
    solver = OTESolver.OTESolver(edge_pairs, points, constraint_data, sparse=sparse)
    return types.SimpleNamespace(
        points=points, faces=faces, edge_pairs=edge_pairs, sides=sides, constraint_data=constraint_data, solver=solver
    )


@pytest.fixture
def ote_square():
    return build_square_ote


class _StubModule(types.ModuleType):
    """Module whose every attribute is a harmless placeholder (import-time `from x import y` works)."""

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        value = _StubModule(f"{self.__name__}.{attr}")
        setattr(self, attr, value)
        return value

    def __call__(self, *args, **kwargs):
        return self

    def __getitem__(self, item):
        return self

    def __mro_entries__(self, bases):
        return (object,)


# Third-party packages that only the GPU machines need (rendering, diffusion, mesh export, logging).
OPTIONAL_PACKAGES = [
    "nvdiffrast", "torchvision", "rich", "trimesh", "diffusers", "transformers", "kornia", "accelerate",
    "huggingface_hub", "safetensors", "imageio", "cv2", "threestudio", "xformers", "jaxtyping", "packaging",
]


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves a _StubModule for any (sub)module of the stubbed packages."""

    def __init__(self, roots):
        self.roots = set(roots)

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.roots:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


def install_stubs():
    """Stub the optional packages that cannot be imported here. Returns the list of stubbed packages."""
    missing = []
    for name in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
            for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[key]
    if missing:
        sys.meta_path.insert(0, _StubFinder(missing))
    return missing


@pytest.fixture(scope="session")
def escher_main():
    """Import escher.main, replacing missing GPU-only third-party modules by stubs."""
    install_stubs()
    return importlib.import_module("escher.main")


def make_escher(escher_main, tmp_path, **overrides):
    """An Escher object built on CPU without renderer nor guidance: mesh, solver, texture and optimizer only."""
    from omegaconf import OmegaConf

    args = OmegaConf.load(os.path.join(ROOT, "escher", "configs", "base.yaml"))
    args = OmegaConf.merge(
        args,
        OmegaConf.create({"OUTPUT_DIR": str(tmp_path), "DEVICE": "cpu", "TILING_TYPE": "OrbifoldIII", "MESH_RESOLUTION": 6,
                          "PROMPT": ["a test tile"], "TEXTURE_RES": 64, "IMAGE_BATCH_SIZE": 1}),
        OmegaConf.create(overrides),
    )
    e = object.__new__(escher_main.Escher)
    e.args = args
    e.device = torch.device("cpu")

    def init_scheduler(remaining_steps=None):
        e.scheduler = torch.optim.lr_scheduler.StepLR(e.optimizer, 1000, gamma=0.1)

    e.init_scheduler = init_scheduler
    e.init_mesh_and_solver()
    e.init_optimizer()
    if not hasattr(e, "scheduler"):
        init_scheduler()
    return e


@pytest.fixture
def escher_factory(escher_main, tmp_path):
    return lambda **overrides: make_escher(escher_main, tmp_path, **overrides)
