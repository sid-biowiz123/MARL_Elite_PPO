import numpy as np
from sfm.integrator import integrate #integrator_noverlap vs generic

class EliteCrowdEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.elite = cfg.num_crowd
        self.reset()

    def reset(self):
        # ---- grid init ----
        nx = int(np.ceil(np.sqrt(self.cfg.num_crowd)))
        ny = nx
        sx = self.cfg.Lx / nx
        sy = self.cfg.Ly / ny

        pos = []
        for i in range(nx):
            for j in range(ny):
                pos.append([(i + 0.5) * sx, (j + 0.5) * sy])
        pos = np.array(pos[:self.cfg.num_crowd])

        elite_pos = np.array([[0.2 * self.cfg.Lx, 0.5 * self.cfg.Ly]])
        self.pos = np.vstack([pos, elite_pos])

        self.vel = np.zeros_like(self.pos)

        # desired velocities: crowd + elite
        self.v_des = np.zeros_like(self.pos)
        # self.v_des[:self.cfg.num_crowd, 0] = self.cfg.v0
        self.v_des[:self.cfg.num_crowd] = 0.0
        self.v_des[self.elite, 0] = self.cfg.v_elite

        self.t = 0
        self.reached_goal = False
        self.elite_disp = 0.0

        return self._obs()

    # ------------------------------------------------

    def step(self, action):
        """
        action = [alpha, beta]
        """
        # map RL action
        alpha = self.cfg.alpha_min + \
                (self.cfg.alpha_max - self.cfg.alpha_min) * (action[0] + 1) / 2
        beta  = self.cfg.beta_min + \
                (self.cfg.beta_max - self.cfg.beta_min) * (action[1] + 1) / 2

        self.pos, self.vel = integrate(
            self.pos,
            self.vel,
            self.v_des,
            self.cfg,
            alpha=alpha,
            beta=beta
        )

        # elite progress
        dx = self.vel[self.elite, 0] * self.cfg.dt
        self.elite_disp += dx

        if self.pos[self.elite, 0] >= self.cfg.elite_goal_x:
            self.reached_goal = True
            done = True
        else:
            done = self.t >= self.cfg.max_steps

        r = self._reward(alpha, beta)
        self.t += 1

        return self._obs(), r, done, {}

    # ------------------------------------------------

    def _reward(self, alpha, beta):
        # elite forward motion
        r = self.cfg.w_disp * self.vel[self.elite, 0]

        # penalize excessive force usage
        r -= self.cfg.w_ctrl * ((alpha - 1.0)**2 + (beta - 1.0)**2)

        if self.reached_goal:
            r += self.cfg.goal_reward

        return r

    # ------------------------------------------------

    def _obs(self):
        """
        Minimal global observation.
        """
        elite_v = self.vel[self.elite]
        crowd_v = np.mean(self.vel[:self.cfg.num_crowd], axis=0)

        goal_dx = self.cfg.elite_goal_x - self.pos[self.elite, 0]

        return np.array([
            elite_v[0], elite_v[1],
            crowd_v[0], crowd_v[1],
            goal_dx
        ], dtype=np.float32)
