import numpy as np

def crowd_obs(i, pos, vel, elite_idx, cfg):
    dx = pos[i, 0] - pos[elite_idx, 0]
    dy = pos[i, 1] - pos[elite_idx, 1]
    dist = np.hypot(dx, dy)

    return np.array([
        dist / cfg.Lx,
        dy / cfg.Ly,
        (vel[i, 0] - vel[elite_idx, 0]) / 3.0,
        vel[i, 1] / 3.0
    ], dtype=np.float32)
