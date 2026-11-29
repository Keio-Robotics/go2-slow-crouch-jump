"""Surface and command geometry, usable on CPU without Isaac or torch.

The terrain origin is the box centre/top. The lower plane is at world z=0.
Functions accepting coordinates also accept torch tensors (without importing it).
"""

import math

PLATFORM_WIDTH = 0.8
EDGE_X = PLATFORM_WIDTH / 2
MIN_PAST_EDGE = 0.3
NUM_ROWS = 11
HEIGHT_STEP = 0.05


def row_height(row: int) -> float:
    if isinstance(row, bool) or int(row) != row or not 0 <= row < NUM_ROWS:
        raise ValueError("Terrain row must be an integer in [0, 10].")
    return HEIGHT_STEP * int(row)


def difficulty_height(difficulty: float) -> float:
    """Discard Isaac's within-row random difficulty, preserving exactly 11 heights."""
    if not math.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError("Terrain difficulty must lie in [0, 1].")
    return row_height(min(int(difficulty * NUM_ROWS), NUM_ROWS - 1))


def surface_height(x, y, box_height):
    """Height of the physical support surface at box-relative XY coordinates."""
    return ((abs(x) <= EDGE_X) & (abs(y) <= EDGE_X)) * box_height


def relative_height(world_z, surface_z):
    return world_z - surface_z


def landing_dx(source_dx):
    """Translate the source forward sample, including its 10% zero-distance atom."""
    return source_dx + EDGE_X + MIN_PAST_EDGE


def landing_dz(box_height):
    """Target root displacement from nominal box stance to nominal lower stance."""
    return -box_height


def reset_local_position(height_offset, source_dx, nominal_z, box_height, height_range):
    """Preserve the source height sample; place its upper half past the edge."""
    lower = (height_offset > (height_range[0] + height_range[1]) / 2) & (height_offset > 0)
    x = lower * landing_dx(source_dx)
    z = nominal_z + height_offset + box_height - lower * box_height
    return x, z


def validate_height(height: float) -> float:
    if not math.isfinite(height) or not 0 <= height <= row_height(NUM_ROWS - 1):
        raise ValueError("Pinned platform height must lie in [0, 0.5] m.")
    return float(height)
