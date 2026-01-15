import numpy as np
from sfm.forces import social_force

def integrate(pos, vel, v_des, cfg, alpha=1.0, beta=1.0):
    """
    Baseline SFM integrator with RL-modulated parameters.
    """
    dt = cfg.dt

    # --- social repulsion ---
    F = social_force(
        pos,
        cfg.A,
        cfg.d0,
        cfg.Lx,
        cfg.Ly,
        alpha=alpha
    )

    # --- desired velocity relaxation ---
    acc = (beta * v_des - vel) / cfg.tau + F

    # --- integrate ---
    vel = vel + acc * dt
    # after vel update
    noise = cfg.sigma * np.random.randn(*vel.shape)
    vel += noise * np.sqrt(dt)

    pos = pos + vel * dt

    # periodic boundaries
    pos[:, 0] %= cfg.Lx
    pos[:, 1] %= cfg.Ly

    return pos, vel
