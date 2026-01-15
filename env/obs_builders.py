import numpy as np

def _periodic_diff(A, b, Lx, Ly):
    diff = A - b[None, :]
    diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
    diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)
    return diff

def elite_obs(pos, vel, elite_idx, cfg):
    elite_v = vel[elite_idx]
    crowd_v = np.mean(vel[:elite_idx], axis=0)
    goal_dx = cfg.elite_goal_x - pos[elite_idx, 0]
    return np.array(
        [elite_v[0], elite_v[1], crowd_v[0], crowd_v[1], goal_dx],
        dtype=np.float32
    )

def crowd_obs_all(pos, vel, elite_idx, cfg):
    """
    crowd obs per agent i (dim=10):
    [dx, dy, dvx, dvy, vx, vy, in_corridor, side, local_density, dist_to_elite]

    - in_corridor breaks symmetry: only blockers should react strongly
    - side helps lanes: above/below elite
    - local_density encourages decongestion behavior
    """
    elite_pos = pos[elite_idx]
    elite_vel = vel[elite_idx]

    crowd_pos = pos[:elite_idx]
    crowd_vel = vel[:elite_idx]

    diff = _periodic_diff(crowd_pos, elite_pos, cfg.Lx, cfg.Ly)
    dx = diff[:, 0]
    dy = diff[:, 1]
    dist = np.linalg.norm(diff, axis=1) + 1e-8

    dv = crowd_vel - elite_vel[None, :]

    # corridor indicator (front of elite + within width)
    in_corridor = (
        (dx > 0.0) &
        (dx < cfg.corridor_L) &
        (np.abs(dy) < cfg.corridor_W / 2.0)
    ).astype(np.float32)

    # smooth side sign
    side = np.tanh(dy / 0.15).astype(np.float32)

    # local density (neighbor count within density_radius)
    # O(N^2) but N~159 is fine
    R = cfg.density_radius
    dmat = crowd_pos[:, None, :] - crowd_pos[None, :, :]
    dmat[..., 0] -= cfg.Lx * np.round(dmat[..., 0] / cfg.Lx)
    dmat[..., 1] -= cfg.Ly * np.round(dmat[..., 1] / cfg.Ly)
    dist_nn = np.linalg.norm(dmat, axis=2)
    # exclude self
    np.fill_diagonal(dist_nn, np.inf)
    density = np.sum(dist_nn < R, axis=1).astype(np.float32)
    density = np.clip(density, 0.0, cfg.density_clip)

    obs = np.stack(
        [dx, dy, dv[:, 0], dv[:, 1], crowd_vel[:, 0], crowd_vel[:, 1],
         in_corridor, side, density, dist],
        axis=1
    ).astype(np.float32)

    return obs
