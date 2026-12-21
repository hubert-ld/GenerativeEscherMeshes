import json
import os
import pickle
import random
import sys
import time

import igl
import numpy as np
import PIL
import torch
import torchvision
from rich.pretty import pprint
from rich.traceback import install
from tqdm import tqdm

import nvdiffrast.torch as dr

install()
from pathlib import Path
import torch.nn.functional as F
from omegaconf import OmegaConf

import escher.rendering.renderer_nvdiffrast as renderer
import escher.guidance.sd as sd
import escher.geometry.split_square_boundary as split_square_boundary
from escher.misc.color_conversion import hsv2rgb_torch
from escher.geometry.get_base_mesh import get_2d_square_mesh, get_hexagonal_mesh
from escher.geometry.vertex_augmentation import vertex_augmentation
from escher.geometry.equal_area_loss import EqualAreaLoss
from escher.geometry.zoom import zoom_views
from escher.geometry.rebake import rebake_texture, triangle_stretch, isotropic_uv
from escher.geometry import remesh as remesh_lib
from escher.rendering.render_mesh_from_path import render_from_path
from escher.rendering.render_tiling_core import render_tiling
from escher.rendering.render_mesh_matplotlib import render_mesh_matplotlib
from escher.geometry.save_mesh import save_mesh
from escher.geometry.sanity_checks import check_triangle_orientation
from escher.OTE.core import OTESolver
from escher.OTE.tilings import (
    Cylinder,
    KleinBottle,
    MobiusStrip,
    OrbifoldI,
    OrbifoldIHybrid,
    OrbifoldII,
    OrbifoldII_hexagon,
    OrbifoldIIHybrid,
    OrbifoldIII,
    OrbifoldIV,
    OrbifoldIVHybrid,
    PinnedBoundary,
    ProjectivePlane,
    ReflectSquare,
    Reflect442,
    Reflect333,
    Reflect632,
    RightAngleHybrid,
    Torus,
    Torus_hexagon
)
from escher.misc.misc import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup, seed_everything
from escher.OTE.core import GlobalDeformation

start_time = time.time()

# get path to this file
PATH = Path(__file__).parent.absolute()


def check_zoom_args(args):
    """Validate the zoomed-views options (escher/geometry/zoom.py)."""
    if not args.get("ZOOM_VIEWS", 0):
        return
    assert 0 < args.ZOOM_VIEWS < args.IMAGE_BATCH_SIZE, "ZOOM_VIEWS must leave at least one full view"
    prompts = [args.PROMPT] if isinstance(args.PROMPT, str) else list(args.PROMPT)
    assert len(prompts) == 1, "ZOOM_VIEWS supports a single prompt"
    assert not args.get("USE_TARGET_IMAGE", False), "ZOOM_VIEWS is for the diffusion guidance"
    assert len(args.ZOOM_RANGE) == 2 and 1 <= args.ZOOM_RANGE[0] <= args.ZOOM_RANGE[1], "ZOOM_RANGE = [min, max] >= 1"


class Escher:
    def __init__(self) -> None:
        # args = parser.parse_args()
        cli_conf = OmegaConf.from_cli()
        conf_file = cli_conf.get("CONF_FILE", "configs/base.yaml")
        base_conf = OmegaConf.load(PATH / f"{conf_file}")
        args = OmegaConf.merge(base_conf, cli_conf)
        if args.get("INIT_FROM_PKL", ""):
            # Colorisation of a finished run: geometry frozen from the first step.
            args.ONLY_TEXTURE_FROM_THIS_POINT = 0
        if args.get("TEXTURE_PARAM", "rgb") == "lumchroma":
            assert args.CLAMP_TEXTURE and args.OPTIMISE_TEXTURE_MAP and not args.USE_HSV, "lumchroma needs a clipped texture map"
        if args.get("REBAKE_AT_FREEZE", False) or args.get("REBAKE_STRETCH", 0):
            # Re-parametrise the texture on the tile (uniform texel density), see escher/geometry/rebake.py.
            assert args.OPTIMISE_TEXTURE_MAP and not args.SYMMETRY_EXPERIMENT, "rebake needs a texture map"
            assert args.UV == "FIXED", "rebake replaces the fixed UVs"
            if args.get("INIT_FROM_PKL", "") and not args.get("TEXTURE_RES", None):
                # colorisation: the texture is rebaked before the first step, at its final resolution
                args.TEXTURE_RES = args.get("REBAKE_RES", None) or 2048
        check_zoom_args(args)
        if args.get("REMESH_AT", None):
            # Coarse-to-fine remeshing of the tile, see escher/geometry/remesh.py.
            assert len(args.REMESH_AT) == len(args.REMESH_RES), "REMESH_AT and REMESH_RES must have the same length"
            assert not args.get("INIT_FROM_PKL", ""), "REMESH_AT is for full runs (the geometry is frozen with INIT_FROM_PKL)"
            assert "Hexagon" not in args.TILING_TYPE and not args.SYMMETRY_EXPERIMENT, "REMESH_AT needs the square mesh"
            assert all(r % 2 == 0 for r in args.REMESH_RES), "mesh resolutions must be even"
            assert all(0 < a < args.ONLY_TEXTURE_FROM_THIS_POINT for a in args.REMESH_AT), "remesh before the geometry freeze"
            if max(args.REMESH_RES) > 60 and not args.get("SPARSE_SOLVER", False):
                print("WARNING: REMESH_RES > 60 with the dense KKT solver is very slow, set SPARSE_SOLVER=True")

        # A finished run leaves a DONE file: relaunching the same command is then a no-op.
        done_flag = os.path.join(args.OUTPUT_DIR, "DONE")
        if os.path.exists(done_flag):
            print(f"Run already finished ({done_flag} exists), nothing to do.")
            sys.exit(0)

        seed_everything(args.SEED)

        os.makedirs(args.OUTPUT_DIR, exist_ok=True)
        with open(f"{args.OUTPUT_DIR}/config.yaml", "w") as fp:
            OmegaConf.save(config=args, f=fp.name)
        pprint(dict(args))

        # ================== Parameter processing ===========================
        # self.N_NO_TEXTURE_IMAGES = int(args.NO_TEXTURE_IMAGES_IN_BATCH_PERCENTAGE * args.IMAGE_BATCH_SIZE / 100.0)
        # self.N_TEXTURE_IMAGES = args.IMAGE_BATCH_SIZE - self.N_NO_TEXTURE_IMAGES
        self.args = args
        self.intermediate_folder = os.path.join(args.OUTPUT_DIR, "intermediate")
        self.device = torch.device(args.DEVICE)
        if args.NO_DEFORMATION:
            DEVICE = "cuda:0"

        os.makedirs(args.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.intermediate_folder, exist_ok=True)

        self.init_renderer()
        if self.args.EXPERIMENT != "OUTLINE":
            self.init_guidance()
            print("Guidance model loaded")
            self.init_backgrounds()
            print("Backgrounds loaded")
            self.get_embeddings()
            print("Embeddings loaded")

        self.init_mesh_and_solver()
        print("Mesh and solver loaded")
        self.init_optimizer()
        print("Optimizer loaded")
        self.init_loss()
        print("Loss loaded")
        if self.args.SYMMETRY_EXPERIMENT:
            self.init_symmetry_experiment()

    def init_symmetry_experiment(self):
        # Repeat the base vertex two times.

        self.uv = torch.cat([self.uv] * self.constraint_data.symmetric_copies, dim=1)
        new_faces = self.faces + len(self.points)
        if self.args.TILING_TYPE in ["Cylinder", "MobiusStrip", "RightAngleHybrid", "OrbifoldIHybrid", "OrbifoldIIHybrid", "OrbifoldIVHybrid"]:
            # Permute the order of the triangles to keep all triangles correctly oriented after reflection. We test for this in the main training loop
            new_faces = new_faces[:, [0, 2, 1]]
            self.faces = torch.cat([self.faces, new_faces], dim=0)
            self.faces_split = [torch.cat([face, face + len(self.points)], dim=0) for face in self.faces_split]
        else:
            # There might be more than one copy in the rotational cases (this is arbitrary)
            self.faces = torch.cat([self.faces + i * len(self.points)  for i in range(self.constraint_data.symmetric_copies)], dim=0)
            self.faces_split = [
                torch.cat([face + i * len(self.points) for i in range(self.constraint_data.symmetric_copies)], dim=0)
                for face in self.faces_split
            ]

        self.faces_npy = self.faces.cpu().numpy()

    def init_renderer(self):
        # ================== Init Renderer ===========================
        self.glctx = dr.RasterizeCudaContext()
        self.mv = torch.eye(4, device=self.device)[None, ...]
        self.proj = torch.eye(4, device=self.device)[None, ...]

    def init_guidance(self):
        if self.args.GUIDANCE == "SD":
            # ================== Init Stable Diffusion ===========================
            textual_inversion_path = ""
            if self.args.TEXTUAL_INVERSION:
                textual_inversion_path = self.args.get("TEXTUAL_INVERSION_PATH", "")
                assert os.path.exists(textual_inversion_path), (
                    f"TEXTUAL_INVERSION=True but TEXTUAL_INVERSION_PATH does not exist: {textual_inversion_path!r}"
                )

            config = sd.Config(
                pretrained_model_name_or_path = self.args.PRETRAINED_MODEL_NAME_OR_PATH,
                textual_inversion=textual_inversion_path,
                guidance_scale=self.args.GUIDANCE_SCALE,
                half_precision_weights=self.args.USE_HALF_PRECISION,
                grad_clip=[0, 2.0, 8.0, 1000] if self.args.CLIP_GRADIENTS_IN_SDS else None,
            )
            pprint(config)
            self.guidance_model = sd.StableDiffusion(config)
        elif self.args.GUIDANCE == "IF":
            # sys.path.append("/home/groueix/tiling/threestudio")
            import escher.guidance.deepfloyd as deep_floyd_guidance

            self.guidance_model = deep_floyd_guidance.DeepFloydGuidance()
            # self.guidance_model.configure()
        else:
            print(
                f"No guidance specified or unsuported guidance. Guidance is {self.args.GUIDANCE}, and should be either of SD or IF"
            )

    def get_embeddings(self):
        if isinstance(self.args.PROMPT, str):
            self.args.PROMPT = [self.args.PROMPT]

        with torch.no_grad():
            negative_embedding = self.guidance_model.get_text_embeds(self.args.NEGATIVE_PROMPT)
            prompt_embedding = [self.guidance_model.get_text_embeds(prompt) for prompt in self.args.PROMPT]
            n_prompt = len(self.args.PROMPT)

            if n_prompt == 1:
                self.text_embeds = torch.cat(
                    prompt_embedding * self.args.IMAGE_BATCH_SIZE + [negative_embedding] * self.args.IMAGE_BATCH_SIZE
                )
            elif n_prompt == 2:
                # The text batch is organized as follows
                # [prompt1, ..., prompt1 |  prompt2, ..., prompt2 |  negative, ..., negative |  negative, ..., negative]
                # the corresponding rendering batch is organized as follows
                # [mesh1, ..., mesh1 |  mesh2, ..., mesh2]
                assert self.args.IMAGE_BATCH_SIZE % 2 == 0, "Batch size must be even"
                batch_size_per_prompt = self.args.IMAGE_BATCH_SIZE // 2
                positive_embedding = [prompt_embedding[0]] * batch_size_per_prompt + [
                    prompt_embedding[1]
                ] * batch_size_per_prompt
                negative_embedding = [negative_embedding] * self.args.IMAGE_BATCH_SIZE
                self.text_embeds = torch.cat(positive_embedding + negative_embedding)
                self.batch_size_per_prompt = batch_size_per_prompt
            else:
                assert (np.sqrt(n_prompt) % 1 == 0), "Number of prompts must be a square number"
                # The text batch is organized as follows
                # [prompt1, ..., prompt1 |  prompt2, ..., prompt2 | ... | prompt_k,..., prompt_k | negative, ..., negative |  negative, ..., negative |  negative, ..., negative]
                # the corresponding rendering batch is organized as follows
                # [mesh1, ..., mesh1 |  mesh2, ..., mesh2 | ... |  meshk, ..., meshk]
                assert self.args.IMAGE_BATCH_SIZE % n_prompt == 0, "Batch size must be a multiple of n_prompt"
                batch_size_per_prompt = self.args.IMAGE_BATCH_SIZE // n_prompt
                positive_embedding = []
                for i in range(n_prompt):
                    positive_embedding += [prompt_embedding[i]] * batch_size_per_prompt
                negative_embedding = [negative_embedding] * self.args.IMAGE_BATCH_SIZE
                self.text_embeds = torch.cat(positive_embedding + negative_embedding)
                self.batch_size_per_prompt = batch_size_per_prompt

            # Zoomed views (last ZOOM_VIEWS slots of the batch) may use their own prompt, e.g. "close-up detail of ..."
            self.text_embeds_zoom = self.text_embeds
            n_zoom = int(self.args.get("ZOOM_VIEWS", 0) or 0)
            if n_zoom and self.args.get("ZOOM_PROMPT", None):
                zoom_embedding = self.guidance_model.get_text_embeds(self.args.ZOOM_PROMPT)
                Bz = self.args.IMAGE_BATCH_SIZE
                self.text_embeds_zoom = torch.cat(
                    prompt_embedding * (Bz - n_zoom) + [zoom_embedding] * n_zoom + [negative_embedding] * Bz
                )

            B = self.args.IMAGE_BATCH_SIZE
            self.src_embeds = {
                "nfsd": torch.cat([self.guidance_model.get_text_embeds(self.args.get("SRC_PROMPT_NFSD", ""))] * B),
                "bridge": torch.cat([self.guidance_model.get_text_embeds(self.args.get("SRC_PROMPT_BRIDGE", ""))] * B),
            }

            del self.guidance_model.text_encoder

    def init_backgrounds(self):
        self.black_bg = torch.zeros(1, 3, self.args.RENDERER_IMAGE_DIM, self.args.RENDERER_IMAGE_DIM).cuda()
        self.white_bg = torch.ones(1, 3, self.args.RENDERER_IMAGE_DIM, self.args.RENDERER_IMAGE_DIM)

    def constraints_from_args(self, vertices, sides):
        """Returns the constraint data object corresponding to the tiling type specified in the args"""

        if self.args.TILING_TYPE == "Cylinder":
            return Cylinder.CylinderConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "KleinBottle":
            return KleinBottle.KleinBottleConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "MobiusStrip":
            return MobiusStrip.MobiusStripConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldI":
            return OrbifoldI.OrbifoldIConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIHybrid":
            return OrbifoldIHybrid.OrbifoldIHybridConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldII":
            return OrbifoldII.OrbifoldIIConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIIHexagon":
            return OrbifoldII_hexagon.OrbifoldIIHexagonConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIIHybrid":
            return OrbifoldIIHybrid.OrbifoldIIHybridConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIII":
            return OrbifoldIII.OrbifoldIIIConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIV":
            return OrbifoldIV.OrbifoldIVConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "OrbifoldIVHybrid":
            return OrbifoldIVHybrid.OrbifoldIVHybridConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "PinnedBoundary":
            return PinnedBoundary.PinnedBoundaryConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "ProjectivePlane":
            return ProjectivePlane.ProjectivePlaneConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "ReflectSquare":
            return ReflectSquare.ReflectSquareConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "Reflect442":
            return Reflect442.Reflect442Constraints(vertices, sides)

        elif self.args.TILING_TYPE == "Reflect333":
            return Reflect333.Reflect333Constraints(vertices, sides)

        elif self.args.TILING_TYPE == "Reflect632":
            return Reflect632.Reflect632Constraints(vertices, sides)

        elif self.args.TILING_TYPE == "RightAngleHybrid":
            return RightAngleHybrid.RightAngleHybridConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "Torus":
            return Torus.TorusConstraints(vertices, sides)

        elif self.args.TILING_TYPE == "TorusHexagon":
            return Torus_hexagon.TorusHexagonConstraints(vertices, sides)

        else:
            print(
                "The only valid tiling tiles are : Cylinder, KleinBottle, MobiusStrip, OrbifoldI, OrbifoldIHybrid, OrbifoldII,OrbifoldIIHybrid, OrbifoldIII, OrbifoldIV,OrbifoldIVHybrid, PinnedBoundary, ProjectivePlane, ReflectSquare, RightAngleHybrid, Torus"
            )
            print("You provided : ", self.args.TILING_TYPE)
            raise Exception("unknown tiling type")

    def init_mesh_and_solver(self, resolution=None):
        # ============== generate a 2D mesh of a square =======================
        # resolution: None = MESH_RESOLUTION; another value when remeshing (the global map is then kept)
        resolution = resolution or self.args.MESH_RESOLUTION
        self.mesh_resolution = resolution
        assert resolution % 2 == 0, "mesh resolution must be even for some wallpaper groups"
        assert (np.sqrt(len(self.args.PROMPT)) % 1 == 0) or len(
            self.args.PROMPT
        ) == 2, "number of prompts must be a square number, or 2"

        points, faces_npy, faces_split, mask = get_2d_square_mesh(
            resolution, num_labels=len(self.args.PROMPT)
        )
        if "Hexagon" in self.args.TILING_TYPE:
            # Overwrite with hexagon
            assert len(self.args.PROMPT) == 1, "Hexagon experiment only works with one prompt"
            points, faces_npy, sides = get_hexagonal_mesh(vertices_per_edge = self.args.MESH_RESOLUTION)
            faces_split = [faces_npy]

        # =========== init uv ==================================================
        normalized_points = points
        normalized_points = normalized_points - normalized_points.min()
        uv = normalized_points / normalized_points.max() # [0,1]
        uv = torch.from_numpy(uv).unsqueeze(0).to(self.device)
        normalized_points = 2 * normalized_points / normalized_points.max() - 1 # [-1,1]

        # tri = Delaunay(points)
        faces = torch.from_numpy(faces_npy)

        # bdry indices of mesh
        bdry = igl.boundary_loop(faces_npy)

        # split the bdry into 4 sides (left,right,top,down)
        if not ("Hexagon" in self.args.TILING_TYPE):
            sides = split_square_boundary.split_square_boundary(points, bdry)

        # generate nx2 list of edge pairs (i,j)
        adjacency_list = igl.adjacency_list(faces_npy)  # list of lists containing at index i the adjacent vertices of vertex i

        edge_pairs = []
        for r, i in zip(adjacency_list, range(len(adjacency_list))):
            for j in r:
                if i < j:
                    edge_pairs.append((i, j))
        edge_pairs = np.asarray(edge_pairs)

        constraint_data = self.constraints_from_args(points, sides)

        # the solver itself
        solver = OTESolver.OTESolver(edge_pairs, points, constraint_data, sparse=self.args.get("SPARSE_SOLVER", False))
        W = torch.nn.Parameter(torch.randn((edge_pairs.shape[0], 1)))
        self.faces_split = [
            torch.from_numpy(faces_split_).to(self.device).type(torch.int32) for faces_split_ in faces_split
        ]

        self.points = points
        self.uv = uv
        self.bdry = bdry
        self.faces = faces
        self.faces_npy = faces_npy
        self.constraint_data = constraint_data
        # self.ROTATION_MATRIX = ROTATION_MATRIX
        if not hasattr(self, "global_map"):
            self.global_map = GlobalDeformation.GlobalDeformation(
                constraint_data.get_horizontal_symmetry_orientation(), device=self.device
            )
        # self.global_map.to(self.device)
        self.solver = solver
        self.W = W
        self.sides = sides
        self.edge_pairs = edge_pairs

    def init_optimizer(self):
        # ================== Init Texture ===========================
        texture = None
        self.num_channels = 3

        if self.args.OPTIMISE_TEXTURE_MAP:
            texture_map_resolution = self.args.get("TEXTURE_RES", None) or max(1024, 512 * len(self.args.PROMPT))
            self.color_parameters = torch.nn.Parameter(
                torch.rand(1, texture_map_resolution, texture_map_resolution, self.num_channels).to(self.device)
            )
        else:
            self.color_parameters = torch.nn.Parameter(torch.rand(self.W.shape[0], self.num_channels))

        self.chroma_parameters = None
        if self.args.get("TEXTURE_PARAM", "rgb") == "lumchroma":
            r = self.args.CHROMA_RES
            # tanh(0) = 0: the texture starts grey (pure luminance)
            self.chroma_parameters = torch.nn.Parameter(torch.zeros(1, r, r, 2, device=self.device))

        # global_A = torch.nn.Parameter(torch.eye(2,device='cuda:0'))
        # self.global_theta = torch.nn.Parameter(torch.zeros(1, device="cuda:0"))
        # self.global_sym_ab = torch.nn.Parameter(torch.Tensor([1, 0]).to(self.device))
        # global_theta2 = torch.nn.Parameter(torch.zeros(1,device='cuda:0'))
        if self.args.NO_DEFORMATION:
            self.optimizer = torch.optim.Adam(
                [
                    *self.texture_param_groups(),
                ],
                lr=self.args.LR,
            )
        else:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.W, "lr": self.args.LR},
                    {"params": self.global_map.theta1, "lr": self.args.LR / 20},
                    {"params": self.global_map.theta2, "lr": self.args.LR / 20},
                    {"params": self.global_map.singular_value, "lr": self.args.LR / 40},
                    *self.texture_param_groups(),
                ],
                lr=self.args.LR,
            )
            self.init_scheduler()

    def tiling_color_strategy(self):
        # The tiling render tints every copy of a grey tile with its own colour; a colour texture is shown as is.
        if self.args.get("TEXTURE_PARAM", "rgb") == "lumchroma" or not self.args.BW:
            return "ALREADY_HAS_COLOR"
        return "PERIODIC"

    def texture_param_groups(self):
        groups = [{"params": self.color_parameters, "lr": self.args.LR_COLOR}]
        if self.chroma_parameters is not None:
            groups.append({"params": self.chroma_parameters, "lr": self.args.LR_CHROMA})
        return groups

    def build_texture(self, iter):
        """Texture map (1, H, W, 3) in [0,1] (before the optional sigmoid / HSV of the original code)."""
        if self.args.get("TEXTURE_PARAM", "rgb") == "lumchroma":
            Y = self.color_parameters[:, :, :, :1]
            if iter < self.args.COLOR_FROM_STEP:
                return torch.tile(Y, (1, 1, 1, 3))
            c = self.args.CHROMA_MAX * torch.tanh(self.chroma_parameters)
            c = F.interpolate(c.permute(0, 3, 1, 2), size=Y.shape[1:3], mode="bilinear", align_corners=False)
            c = c.permute(0, 2, 3, 1)
            cb, cr = c[..., :1], c[..., 1:]
            # full-range YCbCr (BT.601) -> RGB: the chroma does not change the luminance Y
            rgb = torch.cat([Y + 1.402 * cr, Y - 0.344136 * cb - 0.714136 * cr, Y + 1.772 * cb], dim=-1)
            return rgb.clamp(0, 1)
        if self.args.BW:
            return torch.tile(self.color_parameters[:, :, :, :1], (1, 1, 1, 3))
        return self.color_parameters

    def init_from_pkl(self):
        """Load geometry and texture of a finished run (results.pkl) for a texture-only colorisation."""
        with open(self.args.INIT_FROM_PKL, "rb") as f:
            data = pickle.load(f)
        T = np.asarray(data["T"])
        n_side = int(round(np.sqrt(len(np.asarray(data["V"])))))
        if T.shape != self.faces_npy.shape and n_side**2 == len(np.asarray(data["V"])) and "Hexagon" not in self.args.TILING_TYPE:
            # the run was remeshed (REMESH_AT): rebuild the mesh at its final resolution
            self.init_mesh_and_solver(n_side)
        assert T.shape == self.faces_npy.shape and (T == self.faces_npy).all(), "INIT_FROM_PKL: different mesh"
        V = torch.as_tensor(np.asarray(data["V"])).to(self.device).float()
        global_A = torch.as_tensor(np.asarray(data["R"])).to(self.device).float()
        mapped = GlobalDeformation.map(V, global_A)
        w_solver_input = data["w_solver_input"]
        if torch.is_tensor(w_solver_input):
            w_solver_input = w_solver_input.detach().to(self.device)
        tex = torch.as_tensor(np.asarray(data["texture"])).float()  # (3, H, W)
        if self.args.get("REBAKE_AT_FREEZE", False):
            self.rebake_from_pkl(data, tex, mapped)
            print(f"Initialised geometry from {self.args.INIT_FROM_PKL}, texture rebaked on the frozen tile")
            return mapped, V, global_A, w_solver_input
        tex = F.interpolate(tex[None], size=self.color_parameters.shape[1:3], mode="bilinear", align_corners=False)
        with torch.no_grad():
            self.color_parameters.data.copy_(tex.permute(0, 2, 3, 1).clamp(0, 1).to(self.device))
        print(f"Initialised geometry and texture from {self.args.INIT_FROM_PKL}")
        return mapped, V, global_A, w_solver_input

    def rebake_from_pkl(self, data, tex, mapped):
        """New UVs proportional to the frozen tile (as rendered, i.e. after the global affine map) and the
        texture of the finished run resampled onto them. Mesh, constraints and weights are unchanged."""
        old_uv = np.asarray(data["UV"], dtype=np.float64)
        faces = self.faces_npy
        res = self.color_parameters.shape[1]
        positions = mapped.detach().cpu().numpy()[:, :2]
        new_tex, new_uv, coverage = rebake_texture(
            tex.permute(1, 2, 0)[None],  # (1, H, W, 3)
            old_uv,
            faces,
            positions,
            res,
            margin=self.args.get("REBAKE_MARGIN", 0.02),
        )
        with torch.no_grad():
            self.color_parameters.data.copy_(new_tex.clamp(0, 1).to(self.device))
        self.uv = new_uv.unsqueeze(0).to(self.device)

        # Texel density before / after: tile length covered by one texel, per triangle.
        # spread = max / min over triangles of the largest singular value (1 = uniform density).
        stats = {"coverage": coverage, "texture_res_old": int(tex.shape[-1]), "texture_res_new": int(res)}
        for name, uv, r in [("old", old_uv, tex.shape[-1]), ("new", new_uv.numpy(), res)]:
            smax, smin, area = triangle_stretch(uv, positions, faces, r)
            stats[name] = {
                "tile_length_per_texel_median": float(np.median(smax)),
                "tile_length_per_texel_p95": float(np.percentile(smax, 95)),
                "tile_length_per_texel_max": float(smax.max()),
                "density_spread_max_over_min": float(smax.max() / smax.min()),
                "anisotropy_max": float((smax / smin).max()),
            }
        with open(os.path.join(self.args.OUTPUT_DIR, "rebake.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"Rebake: {stats}")

    def swap_parameter(self, name, value):
        """Replace the nn.Parameter self.<name> by a new one holding `value` (any shape), also inside the
        optimizer, whose Adam moments for it are dropped. Other parameters keep their optimizer state."""
        old = getattr(self, name)
        new = torch.nn.Parameter(value.detach().to(device=old.device, dtype=old.dtype).clone())
        if hasattr(self, "optimizer"):
            for group in self.optimizer.param_groups:
                group["params"] = [new if p is old else p for p in group["params"]]
            self.optimizer.state.pop(old, None)
        setattr(self, name, new)

    def texel_blur(self, positions):
        """How much blurrier than a uniform parametrisation the current UVs make the tile: area-weighted 95th
        percentile over triangles of (tile length per texel) / (same for uniform UVs). 1 = uniform."""
        uv = self.uv[0].detach().cpu().double().numpy()
        P = positions.detach().cpu().double().numpy()[:, :2]
        res = self.color_parameters.shape[1]
        s_old, _, area = triangle_stretch(uv, P, self.faces_npy, res)
        s_new, _, _ = triangle_stretch(isotropic_uv(P).numpy(), P, self.faces_npy, res)
        ratio = s_old / s_new[0]
        order = np.argsort(ratio)
        cum = np.cumsum(area[order]) / area.sum()
        return float(ratio[order][np.searchsorted(cum, 0.95)])

    def rebake(self, positions, resolution=None, tag="rebake"):
        """New UVs proportional to `positions` (the tile as rendered) and the texture parameters (luminance or
        RGB map, and the chroma map) resampled onto them. Mesh, constraints and weights are unchanged."""
        P = positions.detach().cpu().double().numpy()[:, :2]
        old_uv = self.uv[0].detach().cpu().double().numpy()
        res = resolution or self.color_parameters.shape[1]
        blur_before = self.texel_blur(positions)
        margin = self.args.get("REBAKE_MARGIN", 0.02)
        new_color, new_uv, coverage = rebake_texture(self.color_parameters.data, old_uv, self.faces_npy, P, res, margin=margin)
        self.swap_parameter("color_parameters", new_color)
        if self.chroma_parameters is not None:
            new_chroma, _, _ = rebake_texture(
                self.chroma_parameters.data, old_uv, self.faces_npy, P, self.chroma_parameters.shape[1], margin=margin
            )
            self.swap_parameter("chroma_parameters", new_chroma)
        self.uv = new_uv.unsqueeze(0).to(self.device)
        self.rebake_count = getattr(self, "rebake_count", 0) + 1
        stats = {"tag": tag, "blur_before": blur_before, "blur_after": self.texel_blur(positions),
                 "coverage": coverage, "texture_res": int(res)}
        with open(os.path.join(self.args.OUTPUT_DIR, "rebake.jsonl"), "a") as f:
            f.write(json.dumps(stats) + "\n")
        print(f"Rebake: {stats}")

    def remesh(self, resolution, mapped_noglobaltransform):
        """Coarse-to-fine: rebuild the square mesh at `resolution`, transfer shape and UVs, and fit new edge
        weights so that the new Tutte embedding reproduces the current tile (escher/geometry/remesh.py)."""
        t0 = time.time()
        old_points, old_faces = self.points, self.faces_npy
        old_uv = self.uv[0].detach().cpu().double().numpy()
        target = mapped_noglobaltransform.detach().cpu().double().numpy()[:, :2]
        old_W, old_res = self.W, self.mesh_resolution
        self.init_mesh_and_solver(resolution)  # sets self.W to a fresh parameter, outside the optimizer
        self.uv = torch.from_numpy(remesh_lib.transfer(old_points, old_faces, old_uv, self.points)).unsqueeze(0).to(self.device)
        target_new = remesh_lib.transfer(old_points, old_faces, target, self.points)
        W, info = remesh_lib.fit_weights(
            self.solver, target_new, self.faces_npy, self.edge_pairs, self.args.W_RANGE,
            sigmoid=self.args.SIGMOID_WEIGHTS, iters=self.args.get("REMESH_FIT_ITERS", 100),
        )
        self.W = old_W
        self.swap_parameter("W", W.to(old_W.device))
        info.update({"from": int(old_res), "to": int(resolution), "seconds": time.time() - t0})
        with open(os.path.join(self.args.OUTPUT_DIR, "remesh.jsonl"), "a") as f:
            f.write(json.dumps(info) + "\n")
        print(f"Remesh: {info}")

    def init_scheduler(self, remaining_steps=None):
        if remaining_steps is None:
            remaining_steps = self.args.N_STEPS
        if self.args.SCHEDULER == "cosine":
            self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, 100, int(self.args.N_STEPS * 1.5))
        elif self.args.SCHEDULER == "linear":
            self.scheduler = get_linear_schedule_with_warmup(self.optimizer, 100, remaining_steps)
        elif self.args.SCHEDULER == "step":
            # Decrease LR by 10 at 80% of the steps
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, remaining_steps - int(0.2 * remaining_steps), gamma=0.1, last_epoch=-1
            )
        else:
            print(f"Scheduler should be either cosine, linear or step. You provided {self.args.SCHEDULER}")
            raise Exception("Unknown scheduler")

    def init_loss(self):
        # ================== Init Loss ===========================
        if self.args.USE_TARGET_IMAGE:
            target_image = torch.from_numpy(np.asarray(PIL.Image.open("./dummy_target.png"))).cuda() / 255
            target_image = torch.einsum("hwc->chw", target_image)
            target_image = F.interpolate(
                target_image.unsqueeze(0), (self.args.RENDERER_IMAGE_DIM, self.args.RENDERER_IMAGE_DIM), mode="nearest"
            )
            self.target_image = torch.einsum("bchw->bhwc", target_image).cuda()
        if len(self.args.PROMPT) > 1:
            self.area_loss = EqualAreaLoss()

    def zoom_setup(self, iter):
        """Number of zoomed views at this step and the text embeddings to use (ZOOM_VIEWS from ZOOM_FROM_STEP)."""
        n_zoom = int(self.args.get("ZOOM_VIEWS", 0) or 0)
        start = self.args.get("ZOOM_FROM_STEP", None)
        if start is None:
            start = self.args.ONLY_TEXTURE_FROM_THIS_POINT
        if n_zoom and iter >= start:
            return n_zoom, getattr(self, "text_embeds_zoom", self.text_embeds)
        return 0, self.text_embeds

    def render(self, batch_vertices, colors_, texture_batched, n_zoom=0):
        """n_zoom: the last n_zoom views are zoomed (escher/geometry/zoom.py) and are not cropped."""
        rendered_img = None
        if len(self.args.PROMPT) == 1:

            rendered_img = renderer.render_mesh_nvdiffrast(
                vertices=batch_vertices.float(),
                faces=self.faces,
                vertices_color=colors_,
                uv=self.uv,
                mv=self.mv,
                proj=self.proj,
                image_size=(self.args.RENDERER_IMAGE_DIM, self.args.RENDERER_IMAGE_DIM),
                glctx=self.glctx,
                texture=texture_batched,
            )[0]
        else:
            img_list = []
            for i in range(len(self.args.PROMPT)):
                img_list.append(
                    renderer.render_mesh_nvdiffrast(
                        vertices=batch_vertices.float()[
                            (i) * self.batch_size_per_prompt : (i + 1) * self.batch_size_per_prompt
                        ],
                        faces=self.faces_split[i],
                        vertices_color=colors_,
                        uv=self.uv,
                        mv=self.mv,
                        proj=self.proj,
                        image_size=(self.args.RENDERER_IMAGE_DIM, self.args.RENDERER_IMAGE_DIM),
                        glctx=self.glctx,
                        texture=texture_batched[
                            (i) * self.batch_size_per_prompt : (i + 1) * self.batch_size_per_prompt
                        ],
                    )[0]
                )
            rendered_img = torch.cat(img_list, dim=0)

        # ================== Post-process the background to be random ===========================
        if self.args.RANDOM_BACKGROUND:
            mask = rendered_img[:, :, :, self.num_channels :].clone()
            # Replace background by a random color
            bg = torch.rand_like(rendered_img)[:, :1, :1, :].expand(rendered_img.shape).contiguous()
            rendered_img = mask * rendered_img + (1 - mask) * bg
            rendered_img[:, :, :, self.num_channels :] = mask

        # ================== make a tight crop around the object ===========================
        if self.args.CROP_RENDERINGS:
            try:
                from escher.rendering.crop_rendering import crop

                if n_zoom:
                    crop(rendered_img[: rendered_img.shape[0] - n_zoom])  # in place, the zoomed views are kept
                else:
                    rendered_img = crop(rendered_img)
            except:
                print("Cropping failed")
                torchvision.utils.save_image(
                    rendered_img.permute(0, 3, 1, 2), os.path.join(self.args.OUTPUT_DIR, f"rendered__cropbug.png")
                )
        return rendered_img

    # ================== Checkpointing (resume an interrupted run) ===========================
    def checkpoint_path(self):
        return os.path.join(self.args.OUTPUT_DIR, "checkpoint.pt")

    def save_checkpoint(self, next_iter, loop_state):
        def to_cpu(v):
            return v.detach().cpu() if torch.is_tensor(v) else v

        state = {
            "next_iter": next_iter,
            "W": to_cpu(self.W),
            "theta1": to_cpu(self.global_map.theta1),
            "theta2": to_cpu(self.global_map.theta2),
            "singular_value": to_cpu(self.global_map.singular_value),
            "color_parameters": to_cpu(self.color_parameters),
            "chroma_parameters": to_cpu(self.chroma_parameters) if self.chroma_parameters is not None else None,
            "uv": to_cpu(self.uv),
            "mesh_resolution": getattr(self, "mesh_resolution", self.args.MESH_RESOLUTION),
            "rebake_count": getattr(self, "rebake_count", 0),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if hasattr(self, "scheduler") else None,
            "area_loss_vals": list(self.area_loss.vals) if hasattr(self, "area_loss") else None,
            "loop_state": {k: to_cpu(v) for k, v in loop_state.items()},
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "config": OmegaConf.to_container(self.args),
        }
        # Write to a temp file then rename, so an interruption mid-write never corrupts the checkpoint.
        tmp = self.checkpoint_path() + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.checkpoint_path())

    def load_checkpoint(self):
        state = torch.load(self.checkpoint_path(), map_location="cpu", weights_only=False)
        next_iter = state["next_iter"]

        changed = [k for k, v in OmegaConf.to_container(self.args).items() if state["config"].get(k) != v]
        if changed:
            print(f"WARNING: resuming with a config that differs from the checkpoint on: {changed}")

        # A remeshed or rebaked run has other shapes than a fresh one: rebuild the mesh, and swap the
        # parameters (inside the optimizer too) before copying the saved values into them.
        res = state.get("mesh_resolution", self.args.MESH_RESOLUTION)
        if res != self.mesh_resolution:
            old_W = self.W
            self.init_mesh_and_solver(res)
            self.W = old_W
        self.rebake_count = state.get("rebake_count", 0)
        for name in ["W", "color_parameters", "chroma_parameters"]:
            saved = state.get(name)
            if saved is not None and getattr(self, name) is not None and getattr(self, name).shape != saved.shape:
                self.swap_parameter(name, saved)

        # Copy into the existing Parameters: the optimizer holds references to these exact objects.
        for name, param in [
            ("W", self.W),
            ("theta1", self.global_map.theta1),
            ("theta2", self.global_map.theta2),
            ("singular_value", self.global_map.singular_value),
            ("color_parameters", self.color_parameters),
        ]:
            param.data.copy_(state[name].to(param.device))
        if self.chroma_parameters is not None and state.get("chroma_parameters") is not None:
            self.chroma_parameters.data.copy_(state["chroma_parameters"].to(self.device))
        if torch.is_tensor(state["uv"]):
            self.uv = state["uv"].to(self.device)

        # Past the texture-only switch, the optimizer only holds the texture: rebuild it that way first.
        if next_iter > self.args.ONLY_TEXTURE_FROM_THIS_POINT:
            self.optimizer = torch.optim.Adam(self.texture_param_groups(), lr=self.args.LR)
            self.init_scheduler(remaining_steps=self.args.N_STEPS - self.args.ONLY_TEXTURE_FROM_THIS_POINT)
        self.optimizer.load_state_dict(state["optimizer"])
        if state["scheduler"] is not None and hasattr(self, "scheduler"):
            self.scheduler.load_state_dict(state["scheduler"])
        if state["area_loss_vals"] is not None and hasattr(self, "area_loss"):
            self.area_loss.vals = state["area_loss_vals"]

        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        np.random.set_state(state["rng"]["numpy"])
        random.setstate(state["rng"]["python"])

        loop_state = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in state["loop_state"].items()}
        print(f"Resuming from checkpoint at iteration {next_iter}/{self.args.N_STEPS}")
        return next_iter, loop_state

    def run(self):
        start_iter = 0
        checkpoint_freq = self.args.get("CHECKPOINT_FREQ", 200) or 0
        if os.path.exists(self.checkpoint_path()):
            start_iter, loop_state = self.load_checkpoint()
            mapped = loop_state["mapped"]
            mapped_noglobaltransform = loop_state["mapped_noglobaltransform"]
            global_A = loop_state["global_A"]
            w_solver_input = loop_state["w_solver_input"]

        elif self.args.get("INIT_FROM_PKL", ""):
            mapped, mapped_noglobaltransform, global_A, w_solver_input = self.init_from_pkl()

        # output pbar to stdout
        pbar = tqdm(total=self.args.N_STEPS, initial=start_iter, desc="steps", position=0)

        # ================== Main training loop ===========================
        remesh_at = dict(zip(self.args.get("REMESH_AT", None) or [], self.args.get("REMESH_RES", None) or []))
        for iter in range(start_iter, self.args.N_STEPS):
            if iter in remesh_at and iter < self.args.ONLY_TEXTURE_FROM_THIS_POINT:
                self.remesh(remesh_at[iter], mapped_noglobaltransform)
            if (
                iter == self.args.ONLY_TEXTURE_FROM_THIS_POINT
                and self.args.get("REBAKE_AT_FREEZE", False)
                and not self.args.get("INIT_FROM_PKL", "")
                and iter > 0
            ):
                # rebake on the final shape, at the final texture resolution, before the texture-only phase
                self.rebake(mapped, self.args.get("REBAKE_RES", None) or 2048, tag=f"freeze@{iter}")
            if iter == self.args.ONLY_TEXTURE_FROM_THIS_POINT:
                self.optimizer = torch.optim.Adam(
                    [
                        *self.texture_param_groups(),
                    ],
                    lr=self.args.LR,
                )
                self.init_scheduler(remaining_steps=self.args.N_STEPS - iter)
                mapped = mapped.clone().detach().requires_grad_(False)

            if self.args.CLAMP_TEXTURE:
                self.color_parameters.data = self.color_parameters.data.clip(0, 1)

            if iter < self.args.ONLY_TEXTURE_FROM_THIS_POINT:
                self.optimizer.zero_grad()
                # weights are positive and smaller than 1
                if self.args.SIGMOID_WEIGHTS:
                    # self.W.data = self.W.data.clip(-10, 10) #after 10 we're praxtically at 1 for sigmoid This is killing gradients
                    w = torch.special.expit(self.W)
                else:
                    self.W.data = self.W.data.clip(0, 1)
                    w = self.W
                w_solver_input = w * self.args.W_RANGE + (1 - self.args.W_RANGE) / 2
                # [0,1] ----> [r, 1-r] where r = (1-W_RANGE)/2

                # ======Solve linear solve ==========================================================
                mapped, _, success = self.solver.solve(w_solver_input)
                if not success:
                    # pickle everything i need to reproduce
                    os.makedirs(os.path.join(self.args.OUTPUT_DIR, "failure"), exist_ok=True)
                    with open(os.path.join(self.args.OUTPUT_DIR, "failure", f"results_{iter}.pkl"), "wb") as f:
                        pickle.dump(
                            {
                                "V": mapped.detach().cpu().numpy(),
                                "T": self.faces.cpu().numpy(),
                                "UV": self.uv[0, ...].detach().cpu().numpy(),
                                "bdry": self.bdry,
                                "constraint_data": self.constraint_data,
                                "w_solver_input": w_solver_input,
                                "config": dict(self.args),
                                "faces_split": [faces_split_.cpu().numpy() for faces_split_ in self.faces_split],
                            },
                            f,
                        )
                mapped = mapped.cuda().float() 
                # ====================================================================================

                # ====== Repeat the tile one time if symmetry experiment is enabled =====================
                if self.args.SYMMETRY_EXPERIMENT:
                    # Repeat the base vertex two times.
                    symmetry_maps = self.constraint_data.get_symmetry_map(vertices=mapped, sides=self.constraint_data.sides)
                    mapped_copies = [map.map(mapped[:, 0:2]) for map in symmetry_maps]
                    mapped = torch.cat(mapped_copies, dim=0)
                # ====================================================

                # ====== More sanity check on self overlaps =====================
                try:
                    check_triangle_orientation(mapped, self.faces)
                except:
                    # Dump info in global failure folder, append to existing
                    with open("failure.txt", "a") as f:
                        f.write(f"Failure at iter {iter}")
                        # dump config in txt file for reproducibility
                        f.write(f"Config: {self.args}")
                # ====================================================

                mapped_noglobaltransform = mapped
                global_A = torch.eye(2).cuda()
                if self.args.GLOBAL_AFFINE:
                    # TODO thibault - add arg to control whether want global_rotation or not -- I think we always do
                    global_A = self.global_map.get_matrix(
                        global_rotation=True, map_type=self.constraint_data.get_global_transformation_type()
                    )
                    mapped = GlobalDeformation.map(mapped, global_A)
            else:
                self.optimizer.zero_grad()

            texture = self.build_texture(iter)

            if self.args.CLAMP_TEXTURE:
                pass
            else:
                texture = torch.sigmoid(texture)

            if not self.args.OPTIMISE_TEXTURE_MAP:
                texture = None

            if self.args.USE_HSV:
                # temp = torch.concat([torch.zeros([texture.shape[1],texture.shape[2],2]).cuda(),texture[0,:,:,:1]],axis=2).unsqueeze(0)
                # texture = hsv2rgb_torch(temp.transpose(3,1)).transpose(3,1)
                texture = hsv2rgb_torch(texture.transpose(3, 1)).transpose(3, 1)
            # otherwise, it is set to None and we use per-vertex colors

            colors_ = (
                torch.sigmoid(self.color_parameters) if not self.args.OPTIMISE_TEXTURE_MAP else None
            )  # *0.5+0.5 #colors.clip(0,1)

            # ================== Drop the texture a percentage of the batch ===========================
            drop = np.random.choice(
                [0, 1],
                size=self.args.IMAGE_BATCH_SIZE,
                p=[1 - self.args.TEXTURE_DROP_PROB / 100.0, self.args.TEXTURE_DROP_PROB / 100.0],
            )
            drop = drop.astype("bool")
            drop[0] = False  # Small hack for visualization purposes
            if iter >= self.args.ONLY_TEXTURE_FROM_THIS_POINT and self.args.get("NO_TEXTURE_DROP_WHEN_FROZEN", False):
                drop[:] = False
            texture_batched = texture.repeat(self.args.IMAGE_BATCH_SIZE, 1, 1, 1).contiguous()
            texture_batched[drop] = (
                texture_batched[drop] * 0 + torch.rand(self.args.IMAGE_BATCH_SIZE, 1, 1, 1, device=texture.device)[drop]
            )

            # ================== Randomly augment the vertices ===========================

            batch_vertices = vertex_augmentation(
                mapped,
                ROTATION_MATRIX=torch.eye(2).to(self.device),
                RANDOM_RIGID=self.args.RANDOM_RIGID,
                NO_DEFORMATION=self.args.NO_DEFORMATION,
                IMAGE_BATCH_SIZE=self.args.IMAGE_BATCH_SIZE,
            )

            # ================== Zoomed views (texture fine-tuning) ===========================
            n_zoom, text_embeds = self.zoom_setup(iter)
            if n_zoom:
                batch_vertices, _ = zoom_views(batch_vertices, n_zoom, self.args.ZOOM_RANGE)

            # ================== Render the mesh ===========================
            rendered_img = self.render(batch_vertices, colors_, texture_batched, n_zoom=n_zoom)

            # ================== Compute loss ===========================
            if self.args.USE_TARGET_IMAGE:
                loss = torch.sum((rendered_img.squeeze()[:, :, : self.num_channels] - self.target_image) ** 2)
            else:
                extra = {}
                if self.args.GUIDANCE == "SD":
                    color_phase = iter >= self.args.get("COLOR_FROM_STEP", 0)
                    loss_type = self.args.get("LOSS", "sds")
                    gscale = None  # None = config guidance scale, original code path for sds
                    if color_phase and self.args.get("LOSS_COLOR", None) is not None:
                        loss_type = self.args.LOSS_COLOR
                    if color_phase and self.args.get("GUIDANCE_SCALE_COLOR", None) is not None:
                        gscale = float(self.args.GUIDANCE_SCALE_COLOR)
                    extra = dict(
                        loss_type=loss_type,
                        guidance_scale=gscale,
                        src_embeddings=self.src_embeds.get(loss_type),
                        apg_eta=float(self.args.get("APG_ETA", 0.0)),
                        apg_norm_threshold=float(self.args.get("APG_NORM_THRESHOLD", 0.0)),
                    )
                    if iter == start_iter or iter == self.args.get("COLOR_FROM_STEP", 0):
                        print(f"iter {iter}: loss={loss_type}, guidance_scale={gscale or self.args.GUIDANCE_SCALE}")
                loss, t = self.guidance_model.train_step(
                    rgb=rendered_img[:, :, :, : self.num_channels].contiguous(), text_embeddings=text_embeds, **extra
                )
            loss = loss + self.args.W_REGULARIZATION * torch.sum(self.W**2)
            if len(self.args.PROMPT) > 1:
                loss = loss + self.args.AREA_REGULARIZATION * self.area_loss.equal_area_loss(
                    V=mapped, faces_split=self.faces_split
                )

            # mid_point = int(self.sides[0].shape[0] / 2)
            # loss += torch.sum((mapped_noglobaltransform[self.sides[0][mid_point], :] - 40)**2) * 500
            # loss += torch.sum((mapped_noglobaltransform[self.edge_pairs[:,0],:] - mapped_noglobaltransform[self.edge_pairs[:,1],:])**2)*50

            # loss = loss + torch.norm(global_Sym/2,'nuc')
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            # Rebake while the geometry moves, when the fixed UVs have become too stretched
            threshold = self.args.get("REBAKE_STRETCH", 0)
            if (
                threshold
                and iter < self.args.ONLY_TEXTURE_FROM_THIS_POINT - 1
                and (iter + 1) % self.args.VISUALIZATION_FREQ == 0
                and getattr(self, "rebake_count", 0) < self.args.get("REBAKE_MAX", 2)
            ):
                blur = self.texel_blur(mapped)
                if blur > threshold:
                    self.rebake(mapped, tag=f"stretch@{iter + 1} blur={blur:.2f}")

            # ================== Progress bar and logging ===========================
            # update the progress bar with per-iteration information
            pbar.set_postfix({"loss": loss.item()})
            pbar.update(1)
            self.visualizer(iter, mapped_noglobaltransform, texture, global_A, batch_vertices, rendered_img, w_solver_input)

            # Spatially varying UVs instead of fixed UVs
            if self.args.UV == "SPATIAL":
                normalized_points = mapped_noglobaltransform - mapped_noglobaltransform.min()
                self.uv = uv = (normalized_points / normalized_points.max()).unsqueeze(0).detach()

            # Never checkpoint after the last iteration: a resumed run must run at least one iteration,
            # because the final visualizer below needs the textures and renders the loop produces.
            next_iter = iter + 1
            if checkpoint_freq > 0 and next_iter % checkpoint_freq == 0 and next_iter < self.args.N_STEPS:
                self.save_checkpoint(
                    next_iter,
                    {
                        "mapped": mapped,
                        "mapped_noglobaltransform": mapped_noglobaltransform,
                        "global_A": global_A,
                        "w_solver_input": w_solver_input,
                    },
                )

        # Save final assets
        self.visualizer(
            iter,
            mapped_noglobaltransform,
            texture,
            global_A,
            batch_vertices,
            rendered_img,
            w_solver_input,
            save_anyway=True,
            make_videos=True,
        )

        # Mark the run as finished; the checkpoint is no longer needed.
        with open(os.path.join(self.args.OUTPUT_DIR, "DONE"), "w") as f:
            f.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        if os.path.exists(self.checkpoint_path()):
            os.remove(self.checkpoint_path())

    def visualizer(
        self,
        iter,
        mapped_noglobaltransform,
        texture,
        global_A,
        batch_vertices,
        rendered_img,
        w_solver_input,
        save_anyway=False,
        make_videos=False,
    ):
        texture_img = texture.detach().cpu().squeeze().permute(2, 0, 1)
        if (self.args.TILING_RENDER_FREQ > 0 and iter % self.args.TILING_RENDER_FREQ == 0) or save_anyway:
            with open(os.path.join(self.args.OUTPUT_DIR, f"results.pkl"), "wb") as f:
                pickle.dump(
                    {
                        "V": mapped_noglobaltransform.detach().cpu().numpy(),
                        "T": self.faces.cpu().numpy(),
                        "UV": self.uv[0, ...].detach().cpu().numpy(),
                        "texture": texture_img.cpu().detach().numpy(),
                        "bdry": self.bdry,
                        "constraint_data": self.constraint_data,
                        "R": global_A.cpu().detach().numpy(),
                        "w_solver_input": w_solver_input,
                        "config": dict(self.args),
                        "faces_split": [faces_split_.cpu().numpy() for faces_split_ in self.faces_split],
                    },
                    f,
                )
        # Visualizations
        step = iter // self.args.TILING_RENDER_FREQ
        # format as three digits
        step = f"{step:04d}"
        if (self.args.TILING_RENDER_FREQ > 0 and iter % self.args.TILING_RENDER_FREQ == 0) or save_anyway:
            render_tiling(
                mapped_noglobaltransform.cuda(),
                self.uv[0, ...],
                self.faces,
                texture[0, ...],
                self.bdry,
                self.constraint_data,
                global_A,  # torch.matmul(self.ROTATION_MATRIX, global_A),
                [
                    os.path.join(self.intermediate_folder, f"{step}_tile.png"),
                    os.path.join(self.args.OUTPUT_DIR, f"tile.png"),
                ],
                grid_sizes=[5],
                color_strategy=self.tiling_color_strategy(),
                make_video=True if save_anyway else False,
                num_labels=len(self.args.PROMPT),
                faces_split=self.faces_split,
                highlight_single_tile=True if save_anyway else False,
            )
        if save_anyway:
            # get more tilings
            render_tiling(
                mapped_noglobaltransform.cuda(),
                self.uv[0, ...],
                self.faces,
                texture[0, ...],
                self.bdry,
                self.constraint_data,
                global_A,  # torch.matmul(self.ROTATION_MATRIX, global_A),
                [
                    os.path.join(self.intermediate_folder, f"{step}_tile.png"),
                    os.path.join(self.args.OUTPUT_DIR, f"tile.png"),
                ],
                grid_sizes=[8, 20, 50, 100],
                color_strategy=self.tiling_color_strategy(),
                make_video=False,
                num_labels=len(self.args.PROMPT),
                faces_split=self.faces_split,
                highlight_single_tile=False,
            )
            # This one just to get the infinite video
            try:
                render_tiling(
                    mapped_noglobaltransform.cuda(),
                    self.uv[0, ...],
                    self.faces,
                    texture[0, ...],
                    self.bdry,
                    self.constraint_data,
                    global_A,  # torch.matmul(self.ROTATION_MATRIX, global_A),
                    [
                        os.path.join(self.intermediate_folder, f"{step}_tile.png"),
                        os.path.join(self.args.OUTPUT_DIR, f"tile.png"),
                    ],
                    grid_sizes=[15],
                    color_strategy=self.tiling_color_strategy(),
                    make_video=False,
                    num_labels=len(self.args.PROMPT),
                    faces_split=self.faces_split,
                    highlight_single_tile=False,
                    make_infinite_video=True,
                )
            except:
                print("Failed to render infinite video")

        if (iter % self.args.VISUALIZATION_FREQ == 0) or save_anyway:
            if len(self.args.PROMPT) > 1:
                self.area_loss.save_curves(path=os.path.join(self.args.OUTPUT_DIR, f"area_loss.png"))
            with torch.no_grad():
                # ============ Log mesh ============
                if not self.args.NO_DEFORMATION:
                    render_mesh_matplotlib(
                        vertices_npy=batch_vertices[0, ...].cpu().detach().numpy(),
                        faces=self.faces_npy,
                        sides=self.sides,
                        fnames=[
                            os.path.join(self.intermediate_folder, f"{step}_mesh.png"),
                            os.path.join(self.args.OUTPUT_DIR, f"mesh.png"),
                        ],
                    )

                # ============ Log render ============
                img = rendered_img[:, :, :, : self.num_channels].permute(0, 3, 1, 2)
                img = img.detach().cpu()

                torchvision.utils.save_image(img, os.path.join(self.intermediate_folder, f"{step}_render.png"))
                torchvision.utils.save_image(img[0:1], os.path.join(self.args.OUTPUT_DIR, f"last_result.png"))
                img_log = (img[0:1] * 255).floor().clip(0, 255)
                percentage = ((img[0:1] > 1.0).sum() + (img[0:1] < 0.0).sum()) / (img[0:1] * 0 + 1).sum()
                print(f"max {img[0:1].max()}, min {img[0:1].min()} Percentage of out of range pixel {percentage*100}")
                PIL.Image.fromarray(img_log.squeeze().permute(1, 2, 0).numpy().astype("uint8")).save(
                    os.path.join(self.intermediate_folder, f"last_result_true_colors.png")
                )

                # ============ Log texture map ============
                if self.args.OPTIMISE_TEXTURE_MAP:
                    texture_img = texture.detach().cpu().squeeze().permute(2, 0, 1)
                    torchvision.utils.save_image(
                        texture_img, os.path.join(self.intermediate_folder, f"{step}_texture.png")
                    )

                # R = torch.matmul(self.ROTATION_MATRIX, global_A).cpu().detach().cpu()
                # global_A
                vertex_save = GlobalDeformation.map(mapped_noglobaltransform.detach().cpu(), global_A)
                save_mesh(
                    os.path.join(self.args.OUTPUT_DIR, f"final_mesh.obj"),
                    np.concatenate((vertex_save, np.zeros((vertex_save.shape[0], 1))), axis=1),
                    self.faces_npy,
                    self.uv[0, ...].cpu().detach().numpy(),
                    texture_image=texture_img,  # (H, W, C)
                )
                render_from_path(
                    os.path.join(self.args.OUTPUT_DIR, f"final_mesh.obj"),
                    os.path.join(self.args.OUTPUT_DIR, f"material_0.png"),
                )
                # pickle everything i need to reproduce these visualizations later, int OUTPUT DIR

        if make_videos:
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_mesh.png -y {self.args.OUTPUT_DIR}/optim_mesh.mp4"
            )
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_tile.png -y {self.args.OUTPUT_DIR}/optim_tile.mp4"
            )
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_texture.png -y {self.args.OUTPUT_DIR}/optim_texture.mp4"
            )
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_mesh.png -y {self.args.OUTPUT_DIR}/optim_mesh.gif"
            )
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_tile.png -y {self.args.OUTPUT_DIR}/optim_tile.gif"
            )
            os.system(
                f"ffmpeg -framerate 10  -i {self.intermediate_folder}/%04d_texture.png -y {self.args.OUTPUT_DIR}/optim_texture.gif"
            )


if __name__ == "__main__":
    escher = Escher()
    if escher.args.EXPERIMENT == "OUTLINE":
        escher.outline()
    elif escher.args.EXPERIMENT == "IMAGE_LOSS":
        escher.run()
