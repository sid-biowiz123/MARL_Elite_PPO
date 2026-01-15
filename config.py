class Config:
    # =====================
    # Environment
    # =====================
    Lx = 5.0
    Ly = 5.0
    num_crowd = 160
    dt = 0.01
    max_steps = 400

    # =====================
    # Agent geometry
    # =====================
    agent_radius = 0.1

    # =====================
    # Social Force / ExpMemory
    # =====================
    gam1 = 0.2
    gam2 = 0.03
    B = 1
    lcr = 3

    # =====================
    # Desired speeds
    # =====================
    # Crowd has NO baseline destination in A/B
    v0 = 0.0

    # Elite speed control
    v_elite_min = 0.5
    v_elite_max = 3.0
    v_elite_init = 1.0

    # Crowd speeds in C (split by group)
    # Blocking agents should move strongly to clear corridor
    v_crowd_block_max = 1.0

    # Free agents should be calm and not drift
    v_crowd_free_max = 0.3

    # =====================
    # Noise (PHYSICAL)
    # =====================
    sigma = 0.05

    # =====================
    # Goal
    # =====================
    elite_goal_x = 0.90 * Lx

    # =====================
    # RL: action/obs dimensions
    # =====================
    elite_act_dim = 2          # elite chooses direction (vx, vy)
    crowd_act_dim = 2          # crowd chooses direction (vx, vy) per agent

    elite_obs_dim = 5          # [elite_vx, elite_vy, mean_crowd_vx, mean_crowd_vy, goal_dx]
    crowd_obs_dim = 10         # updated crowd obs for split-policy training

    # =====================
    # Reward mode
    # =====================
    reward_mode = "C"          # "A", "B", "C"

    # =====================
    # Rewards: B (elite only)
    # =====================
    w_disp = 1.0
    goal_reward = 50.0

    # =====================
    # Rewards: C (elite + crowd)
    # =====================

    # ---- Elite reward (C) ----
    w_progress = 1.0
    w_contacts_elite = 0.2

    # ---- Crowd shaping zones ----
    pave_R = 1.0

    # corridor region in front of elite (must be cleared)
    corridor_L = 0.9
    corridor_W = 0.7

    # bubble around elite (keep clear)
    bubble_R = 0.25

    # ---- Lane geometry ----
    # target lane offset above/below elite
    lane_y = 0.35

    # forbidden center band width (dy near 0 is blocking)
    block_W = 0.25

    # ---- Contact definition ----
    contact_dist = 2.05

    # ---- Crowd reward weights (C) ----
    # blockers: strong objective to clear corridor and form lanes
    w_corridor = 0.5
    w_bubble = 1.0
    w_lane_shape = 0.5  
    w_blockband = 0.5
    w_move_block = 0.3
    w_contacts_block = 0.2

    # free agents: keep calm + avoid drift
    w_speed_free = 0.1
    w_contacts_free = 0.05

    # global anti-drift (kills “everyone moves down” solutions)
    w_drift = 0.5

    # =====================
    # Crowd density feature (obs)
    # =====================
    density_radius = 0.35
    density_clip = 10.0

    # =====================
    # PPO hyperparameters
    # =====================
    gamma = 0.99
    lam = 0.95
    clip = 0.2
    lr = 3e-4
    entropy_coef = 0.01

    train_epochs = 300
    ppo_epochs = 10
