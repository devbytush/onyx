"""LiDAR preprocessing helpers shared across all Onyx RL algorithms."""

import numpy as np


def downsample_lidar(
    ranges,
    num_sectors: int = 36,
    min_range: float = 0.10,
    max_range: float = 12.0,
    self_filter_range: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Convert a raw LaserScan ranges array into normalized sector minima.

    Any reading strictly below `self_filter_range` is treated as a self-hit on
    the rover's own chassis/mounts and ignored (mapped to `max_range`).

    Returns:
        (normalized_sectors, raw_min_distance)
        - normalized_sectors: float32 array of shape (num_sectors,) in [0, 1]
        - raw_min_distance: closest valid obstacle distance in meters
    """
    arr = np.asarray(ranges, dtype=np.float32)
    if arr.size == 0:
        return np.ones(num_sectors, dtype=np.float32), float(max_range)

    # Treat non-finite readings (inf/nan) and rover self-hits as clear space.
    valid = np.isfinite(arr)
    if self_filter_range > 0.0:
        valid = valid & (arr >= self_filter_range)
    arr = np.where(valid, arr, max_range)
    arr = np.clip(arr, min_range, max_range)

    chunks = np.array_split(arr, num_sectors)
    sector_mins = np.array([float(np.min(c)) for c in chunks], dtype=np.float32)
    raw_min = float(np.min(sector_mins))
    normalized = (sector_mins - min_range) / max(max_range - min_range, 1e-6)
    return np.clip(normalized, 0.0, 1.0), raw_min
