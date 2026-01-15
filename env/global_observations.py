import numpy as np

def global_density_obs(pos, vel, elite_idx, cfg):
    """
    Global density grid centered on elite.
    Returns a flattened vector.
    """

    K = cfg.grid_K          # e.g. 7
    cell = cfg.grid_cell   # e.g. 1.0

    grid = np.zeros((K, K), dtype=np.float32)

    cx, cy = pos[elite_idx]

    half = K // 2

    for i in range(len(pos)):
        if i == elite_idx:
            continue

        dx = pos[i, 0] - cx
        dy = pos[i, 1] - cy

        # periodic wrap
        dx -= cfg.Lx * np.round(dx / cfg.Lx)
        dy -= cfg.Ly * np.round(dy / cfg.Ly)

        ix = int(np.floor(dx / cell)) + half
        iy = int(np.floor(dy / cell)) + half

        if 0 <= ix < K and 0 <= iy < K:
            grid[ix, iy] += 1.0

    # normalize density
    grid /= (cell * cell)

    # elite state
    elite_feat = np.array([
        vel[elite_idx, 0],   # v_x
        vel[elite_idx, 1]    # v_y
    ], dtype=np.float32)

    return np.concatenate([grid.flatten(), elite_feat])
