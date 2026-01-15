import numpy as np
from sfm.forces_noverlap import repulsive_force_expmemory

def integrate_expmemory(pos, vel, v_des, cfg):
    """
    Explicit Euler integrator with exponential-memory-style dynamics.
    """
    dt = cfg.dt

    # Repulsive interaction
    F_rep = repulsive_force_expmemory(pos, vel, cfg)

    # Desired velocity relaxation (THIS IS THE "MEMORY")
    acc = (v_des - vel) / cfg.gam1 + F_rep

    # Optional noise (MATLAB uses sqrt(delt))
    if cfg.sigma > 0:
        acc += cfg.sigma * np.random.randn(*vel.shape) / np.sqrt(dt)

    # Integrate
    vel = vel + acc * dt
    pos = pos + vel * dt

    # Periodic BC
    pos[:, 0] %= cfg.Lx
    pos[:, 1] %= cfg.Ly

    return pos, vel
