import numpy as np
import torch

from escher.OTE.core.Constraints import Constraints
from escher.OTE.core.SparseSystem import SparseSystem
from escher.OTE.core.AffineTrans import AffineTrans
from escher.OTE.core.GlobalDeformation import MapType


class PinnedBoundaryConstraints(Constraints):
    """Classic Tutte embedding: every boundary vertex stays where it is (no tiling, a single copy)."""

    def __init__(self, V, bdry):
        # Escher.constraints_from_args passes the dict of square sides; an index array is also accepted.
        if isinstance(bdry, dict):
            bdry = np.concatenate([np.asarray(side) for side in bdry.values()])
            _, first = np.unique(bdry, return_index=True)
            bdry = bdry[np.sort(first)]  # remove the shared corners, keep the order
        self.bdry = np.asarray(bdry)
        self.sides = {"boundary": self.bdry}
        sp = SparseSystem(V.shape[0])
        sp.generate_fixed_constraints(self.bdry, np.asarray(V)[self.bdry, :2])
        super(PinnedBoundaryConstraints, self).__init__(sp)

    def update_scaling(self):
        self.ad_hoc_scaling = 1

    def get_global_transformation_type(self):
        return MapType.IDENTITY

    def get_horizontal_symmetry_orientation(self):
        return torch.eye(2)

    def get_torus_cover(self, vertices=None, sides=None):
        return [AffineTrans(np.identity(2), np.array([0.0, 0.0]), 0, (0, 0))]

    def get_tiling(self, half_grid_size=1, vertices=None, sides=None):
        # not a tiling: the tile is shown alone
        return self.get_torus_cover()

    def get_more_tiling(self, half_grid_size, previous_half_grid_size, vertices=None, sides=None):
        return []

    def tiling_coloring_number(self):
        return 8

    def get_boundary(self):
        return [self.bdry]
