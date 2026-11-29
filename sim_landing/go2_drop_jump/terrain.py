"""Isaac MeshBox terrain with deterministic row heights."""

from isaaclab.terrains import MeshBoxTerrainCfg
from isaaclab.terrains.trimesh.mesh_terrains import box_terrain
from isaaclab.utils import configclass

from .geometry import difficulty_height, validate_height


def drop_box_terrain(difficulty, cfg):
    # Isaac samples difficulty in [r/11, (r+1)/11). Discard its jitter entirely.
    height = difficulty_height(difficulty) if cfg.pinned_height is None else validate_height(cfg.pinned_height)
    box_cfg = cfg.copy()
    box_cfg.box_height_range = (height, height)
    return box_terrain(0.0, box_cfg)


@configclass
class DropBoxTerrainCfg(MeshBoxTerrainCfg):
    function = drop_box_terrain
    pinned_height: float | None = None
