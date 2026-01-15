import numpy as np
from sfm.integrator_noverlap import integrate_expmemory
from env.obs_builders import elite_obs, crowd_obs_all
from env.rewards import reward_B_elite, reward_C_elite, reward_C_crowd_split

class EliteCrowdEnvExpMemory:
    """
    Crowd agents: [0 .. elite-1]
    Elite agent: [elite] (last)
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        nx = int(np.ceil(np.sqrt(self.cfg.num_crowd)))
        ny = nx
        sx = self.cfg.Lx / nx
        sy = self.cfg.Ly / ny

        pos = []
        for i in range(nx):
            for j in range(ny):
                pos.append([(i + 0.5) * sx, (j + 0.5) * sy])
        pos = np.array(pos[:self.cfg.num_crowd])

        target = np.array([0.2 * self.cfg.Lx, 0.5 * self.cfg.Ly])
        elite_index = np.argmin(np.sum((pos - target) ** 2, axis=1))

        elite_pos = pos[elite_index].copy()
        pos = np.delete(pos, elite_index, axis=0)

        self.pos = np.vstack([pos, elite_pos])
        self.elite = self.pos.shape[0] - 1

        self.vel = np.zeros_like(self.pos)
        self.v_des = np.zeros_like(self.pos)

        # crowd has no destination baseline
        self.v_des[:self.elite, :] = 0.0

        # elite baseline
        self.v_des[self.elite, 0] = self.cfg.v_elite_init
        self.v_des[self.elite, 1] = 0.0

        self.t = 0
        self.reached_goal = False
        return self._get_obs()

    def _map_dir_to_v(self, a_xy, vmag):
        a = np.clip(a_xy, -1.0, 1.0)
        n = np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
        d = a / n
        return vmag * d

    def _map_elite_action(self, a_xy):
        a = np.clip(np.array(a_xy, dtype=np.float32), -1.0, 1.0)
        n = np.linalg.norm(a) + 1e-8
        return self.cfg.v_elite_max * (a / n)

    def _compute_groups(self):
        """
        Returns (block_mask, free_mask) boolean arrays over crowd agents.
        Blocking = in corridor ahead OR too close bubble.
        """
        elite_pos = self.pos[self.elite]
        crowd_pos = self.pos[:self.elite]

        diff = crowd_pos - elite_pos[None, :]
        diff[:, 0] -= self.cfg.Lx * np.round(diff[:, 0] / self.cfg.Lx)
        diff[:, 1] -= self.cfg.Ly * np.round(diff[:, 1] / self.cfg.Ly)

        dx = diff[:, 0]
        dy = diff[:, 1]
        dist = np.linalg.norm(diff, axis=1) + 1e-8

        in_corridor = (dx > 0.0) & (dx < self.cfg.corridor_L) & (np.abs(dy) < self.cfg.corridor_W / 2.0)
        in_bubble = dist < self.cfg.bubble_R

        block_mask = in_corridor | in_bubble
        free_mask = ~block_mask
        return block_mask, free_mask

    def step(self, action_elite=None, action_crowd_block=None, action_crowd_free=None):
        # ---------------- A: No RL ----------------
        if self.cfg.reward_mode == "A":
            self.v_des[self.elite, 0] = self.cfg.v_elite_init
            self.v_des[self.elite, 1] = 0.0
            self.v_des[:self.elite, :] = 0.0

            block_mask, free_mask = self._compute_groups()

        # ---------------- B: Elite RL only ----------------
        elif self.cfg.reward_mode == "B":
            self.v_des[:self.elite, :] = 0.0
            if action_elite is not None:
                self.v_des[self.elite] = self._map_elite_action(action_elite)

            block_mask, free_mask = self._compute_groups()

        # ---------------- C: Elite + Crowd (two policies) ----------------
        elif self.cfg.reward_mode == "C":
            if action_elite is not None:
                self.v_des[self.elite] = self._map_elite_action(action_elite)

            block_mask, free_mask = self._compute_groups()

            # default: no destination
            self.v_des[:self.elite, :] = 0.0

            # apply block group action
            if action_crowd_block is not None and np.any(block_mask):
                a_b = np.array(action_crowd_block, dtype=np.float32)
                vb = self._map_dir_to_v(a_b, self.cfg.v_crowd_block_max)
                self.v_des[:self.elite][block_mask] = vb

            # apply free group action
            if action_crowd_free is not None and np.any(free_mask):
                a_f = np.array(action_crowd_free, dtype=np.float32)
                vf = self._map_dir_to_v(a_f, self.cfg.v_crowd_free_max)
                self.v_des[:self.elite][free_mask] = vf

        else:
            raise ValueError(f"Unknown reward_mode={self.cfg.reward_mode}")

        # physics step
        self.pos, self.vel = integrate_expmemory(self.pos, self.vel, self.v_des, self.cfg)

        # termination
        if self.pos[self.elite, 0] >= self.cfg.elite_goal_x:
            self.reached_goal = True
            done = True
        else:
            done = self.t >= self.cfg.max_steps

        # rewards
        r_elite = 0.0
        r_block = 0.0
        r_free = 0.0

        if self.cfg.reward_mode == "B":
            r_elite = reward_B_elite(self.pos, self.vel, self.elite, self.cfg, self.reached_goal)

        elif self.cfg.reward_mode == "C":
            r_elite = reward_C_elite(self.pos, self.vel, self.elite, self.cfg, self.reached_goal)
            r_block, r_free = reward_C_crowd_split(
                self.pos, self.vel, self.elite, self.cfg, block_mask, free_mask
            )

        r_total = float(r_elite + r_block + r_free)

        info = {
            "r_elite": float(r_elite),
            "r_crowd_block": float(r_block),
            "r_crowd_free": float(r_free),
            "n_block": int(np.sum(block_mask)),
            "n_free": int(np.sum(free_mask)),
            "reached_goal": bool(self.reached_goal),

            # IMPORTANT: expose masks to trainer so action shapes match env grouping
            "block_mask": block_mask.astype(np.bool_),
            "free_mask": free_mask.astype(np.bool_),
        }


        self.t += 1
        return self._get_obs(), r_total, bool(done), info

    def _get_obs(self):
        return {
            "elite": elite_obs(self.pos, self.vel, self.elite, self.cfg),
            "crowd": crowd_obs_all(self.pos, self.vel, self.elite, self.cfg),
        }
