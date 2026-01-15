import numpy as np

def repulsive_force_expmemory(pos, vel, cfg):
    """
    Faithful Python equivalent of agents_Expmemory_per2D.m
    Implements:
    - algebraic steep repulsion
    - velocity-approach gating
    - short-range cutoff
    - periodic boundaries
    """
    N = pos.shape[0]
    F = np.zeros_like(pos)

    R = cfg.agent_radius
    gam2 = cfg.gam2
    B = cfg.B
    lcr = cfg.lcr
    Lx, Ly = cfg.Lx, cfg.Ly

    eps = 1e-12

    for i in range(N):
        # relative positions (minimum image)
        diff = pos[i] - pos
        diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
        diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)

        dist = np.linalg.norm(diff, axis=1)
        dist[i] = np.inf

        # relative velocity projection (approach velocity)
        vrel = vel - vel[i]
        V_app = -(vrel[:, 0] * diff[:, 0] + vrel[:, 1] * diff[:, 1]) / (dist + eps)

        # gating conditions
        mask = (dist < lcr * R) & (V_app < 0)

        if not np.any(mask):
            continue

        overlap = dist[mask] - 2 * R

        # algebraic steep repulsion
        mag = gam2 * np.power(overlap, -(B + 1))

        nij = diff[mask] / (dist[mask][:, None] + eps)

        F[i] += np.sum(mag[:, None] * nij, axis=0)

    return F
