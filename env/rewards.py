import numpy as np

def _periodic_diff(a, b, Lx, Ly):
    diff = a - b[None, :]
    diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
    diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)
    return diff

def reward_B_elite(pos, vel, elite_idx, cfg, reached_goal):
    r = cfg.w_disp * float(vel[elite_idx, 0])
    if reached_goal:
        r += cfg.goal_reward
    return float(r)

def reward_C_elite(pos, vel, elite_idx, cfg, reached_goal):
    elite_pos = pos[elite_idx]
    elite_vel = vel[elite_idx]

    crowd_pos = pos[:elite_idx]
    diff = _periodic_diff(crowd_pos, elite_pos, cfg.Lx, cfg.Ly)
    dist = np.linalg.norm(diff, axis=1)

    r = cfg.w_progress * float(elite_vel[0])

    contacts = np.sum(dist < (cfg.contact_dist * cfg.agent_radius))
    r -= cfg.w_contacts_elite * float(contacts)

    if reached_goal:
        r += cfg.goal_reward

    return float(r)

def reward_C_crowd_split(pos, vel, elite_idx, cfg, block_mask, free_mask):
    """
    Returns (r_block, r_free) as scalars.

    block_mask/free_mask are boolean arrays over crowd agents (len = elite_idx).
    """
    elite_pos = pos[elite_idx]
    crowd_pos = pos[:elite_idx]
    crowd_vel = vel[:elite_idx]

    diff = _periodic_diff(crowd_pos, elite_pos, cfg.Lx, cfg.Ly)
    dx = diff[:, 0]
    dy = diff[:, 1]
    dist = np.linalg.norm(diff, axis=1) + 1e-8

    # Only care about local paving zone for shaping; outside gets zero-ish signal
    zone = dist < cfg.pave_R

    # ----- drift penalty (kills “everyone goes down”) -----
    # apply on zone crowd velocity mean
    if np.any(zone):
        mean_v = np.mean(crowd_vel[zone], axis=0)
        drift = float(np.abs(mean_v[0]) + np.abs(mean_v[1]))
    else:
        drift = 0.0

    # contacts (local)
    contacts_local = dist < (cfg.contact_dist * cfg.agent_radius)

    # ========== BLOCK REWARD ==========
    r_block = 0.0
    if np.any(block_mask & zone):
        b = (block_mask & zone)

        # corridor occupancy (front of elite within width)
        in_front = (dx[b] > 0.0) & (dx[b] < cfg.corridor_L) & (np.abs(dy[b]) < cfg.corridor_W / 2.0)
        r_block -= cfg.w_corridor * float(np.sum(in_front))

        # bubble clearance
        too_close = dist[b] < cfg.bubble_R
        r_block -= cfg.w_bubble * float(np.sum(too_close))

        # lane shaping: encourage dy near ±lane_y
        d1 = np.abs(dy[b] - cfg.lane_y)
        d2 = np.abs(dy[b] + cfg.lane_y)
        lane_dist = np.minimum(d1, d2)
        r_block -= cfg.w_lane_shape * float(np.mean(lane_dist))

        # center band penalty (don’t sit on dy ~ 0)
        blockband = np.abs(dy[b]) < (cfg.block_W / 2.0)
        r_block -= cfg.w_blockband * float(np.sum(blockband))

        # encourage some movement (not freezing)
        speed = np.linalg.norm(crowd_vel[b], axis=1)
        r_block += cfg.w_move_block * float(np.mean(speed))

        # contacts for blockers
        r_block -= cfg.w_contacts_block * float(np.sum(contacts_local[b]))

    # drift penalty (global in zone)
    r_block -= cfg.w_drift * drift

    # ========== FREE REWARD ==========
    r_free = 0.0
    if np.any(free_mask & zone):
        f = (free_mask & zone)

        # keep free group calm (don’t sprint)
        speed_f = np.linalg.norm(crowd_vel[f], axis=1)
        r_free -= cfg.w_speed_free * float(np.mean(speed_f))

        # mild contacts
        r_free -= cfg.w_contacts_free * float(np.sum(contacts_local[f]))

    # also penalize drift for free group (shared)
    r_free -= cfg.w_drift * drift

    return float(r_block), float(r_free)
