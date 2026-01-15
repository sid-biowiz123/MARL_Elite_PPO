import numpy as np

def social_force(pos, A, d0, Lx, Ly, alpha=1.0):
    """
    Repulsive force with RL-controlled scaling alpha.
    """
    N = len(pos)
    F = np.zeros_like(pos)

    for i in range(N):
        diff = pos[i] - pos

        # minimum image convention
        diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
        diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)

        dist = np.linalg.norm(diff, axis=1) + 1e-6
        dist[i] = 1e9

        mask = dist < d0
        nij = diff[mask] / dist[mask][:, None]

        # linear repulsion, scaled by alpha
        mag = alpha * A * (d0 - dist[mask])

        F[i] += (mag[:, None] * nij).sum(axis=0)

    return F
