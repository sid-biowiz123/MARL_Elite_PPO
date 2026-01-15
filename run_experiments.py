import os, json
import numpy as np
import torch

from config import Config
from env.elite_crowd_env_repulsion import EliteCrowdEnvExpMemory
from rl.policy import GaussianActorCritic


def rollout_episode(env, policy=None, deterministic=True):
    obs = env.reset()

    elite_x0 = env.pos[env.elite, 0]
    reached = False
    t_goal = None

    for t in range(env.cfg.max_steps):

        # ---- Choose action ----
        if policy is None:
            # A = No-RL baseline action
            action = np.array([0.0], dtype=np.float32)
        else:
            with torch.no_grad():
                O = torch.from_numpy(obs).float()
                mu, std, _ = policy(O)

                if deterministic:
                    a = mu
                else:
                    dist = torch.distributions.Normal(mu, std)
                    a = dist.sample()

                action = torch.tanh(a).cpu().numpy()

        obs, r, done, _ = env.step(action)

        if env.reached_goal and not reached:
            reached = True
            t_goal = t + 1

        if done:
            break

    elite_x1 = env.pos[env.elite, 0]

    return {
        "reached_goal": bool(reached),
        "time_to_goal": int(t_goal) if t_goal is not None else None,
        "elite_disp": float(elite_x1 - elite_x0),
        "steps": int(t + 1),
    }


def main():
    cfg = Config()

    os.makedirs("RESULTS/runs", exist_ok=True)

    # 3 densities (edit these)
    densities = {
        "low": 60,
        "medium": 100,
        "high": 160,
    }

    modes = ["B", "C"]  # A=noRL, B=RL elite-only, C=RL collective
    n_seeds = 20

    for dens_name, N in densities.items():
        for mode in modes:

            cfg.num_crowd = N
            cfg.reward_mode = mode

            env = EliteCrowdEnvExpMemory(cfg)

            # ---- Load policy for B/C ----
            policy = None
            if mode in ["B", "C"]:
                policy = GaussianActorCritic(obs_dim=5, act_dim=1)
                dumvar = 160
                model_path = f"RESULTS/models/{mode}_N{dumvar}.pt"
                policy.load_state_dict(torch.load(model_path, map_location="cpu"))
                policy.eval()

            results = []
            for seed in range(n_seeds):
                np.random.seed(seed)
                torch.manual_seed(seed)

                ep = rollout_episode(env, policy=policy, deterministic=True)
                ep["seed"] = seed
                results.append(ep)

            out = {
                "mode": mode,
                "density": dens_name,
                "num_crowd": N,
                "max_steps": cfg.max_steps,
                "results": results,
            }

            out_path = f"RESULTS/runs/{mode}_{dens_name}_N{N}.json"
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)

            print(f"Saved metrics -> {out_path}")


if __name__ == "__main__":
    main()
