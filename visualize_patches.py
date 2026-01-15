import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import matplotlib as mpl
import imageio_ffmpeg

from config import Config
from env.elite_crowd_env_repulsion import EliteCrowdEnvExpMemory
from rl.policy import GaussianActorCritic

mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

cfg = Config()
cfg.reward_mode = "B"  # "A", "B", "C"

env = EliteCrowdEnvExpMemory(cfg)

# ---------------- Load policies ----------------
elite_policy = GaussianActorCritic(obs_dim=cfg.elite_obs_dim, act_dim=cfg.elite_act_dim)

# In C we now have TWO crowd policies
crowd_block_policy = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim)
crowd_free_policy  = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim)

elite_policy.load_state_dict(torch.load(f"RESULTS/models/elite_{cfg.reward_mode}_final.pt", map_location="cpu"))

if cfg.reward_mode == "C":
    crowd_block_policy.load_state_dict(torch.load(f"RESULTS/models/crowd_block_{cfg.reward_mode}_final.pt", map_location="cpu"))
    crowd_free_policy.load_state_dict(torch.load(f"RESULTS/models/crowd_free_{cfg.reward_mode}_final.pt", map_location="cpu"))
elif cfg.reward_mode == "B":
    # legacy (if you still had a crowd policy for B, otherwise ignore)
    pass

elite_policy.eval()
crowd_block_policy.eval()
crowd_free_policy.eval()

os.makedirs("RESULTS/videos", exist_ok=True)

# ---------------- Rollout ----------------
obs = env.reset()
positions = []

for _ in range(cfg.max_steps):
    with torch.no_grad():
        # Elite action (deterministic = mean)
        Oe = torch.from_numpy(obs["elite"]).float()
        mu_e, _, _ = elite_policy(Oe)
        a_elite = torch.clamp(mu_e, -1.0, 1.0).numpy()

        # Crowd observations (all agents)
        Oc_all = torch.from_numpy(obs["crowd"]).float()  # (N, obs_dim)

        # Compute exact env grouping (corridor OR bubble)
        block_mask, free_mask = env._compute_groups()
        idx_block = np.where(block_mask)[0]
        idx_free = np.where(free_mask)[0]

        # Default None (env handles empty groups)
        a_block = None
        a_free = None

        # Blocking group actions
        if idx_block.size > 0:
            Oc_b = Oc_all[idx_block]
            mu_b, _, _ = crowd_block_policy(Oc_b)
            a_block = torch.clamp(mu_b, -1.0, 1.0).numpy()

        # Free group actions
        if idx_free.size > 0:
            Oc_f = Oc_all[idx_free]
            mu_f, _, _ = crowd_free_policy(Oc_f)
            a_free = torch.clamp(mu_f, -1.0, 1.0).numpy()

    # Step environment
    obs, _, done, _ = env.step(
        action_elite=a_elite,
        action_crowd_block=a_block,
        action_crowd_free=a_free
    )

    positions.append(env.pos.copy())

    if done:
        break

# ---------------- Visualization ----------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, cfg.Lx)
ax.set_ylim(0, cfg.Ly)
ax.set_aspect("equal")
ax.set_title(f"{cfg.reward_mode}: Elite + Crowd Split-Policy PPO")

# crowd circles
crowd_patches = []
for _ in range(cfg.num_crowd - 1):
    c = Circle((0, 0), radius=cfg.agent_radius, facecolor="gray", edgecolor="black",
               linewidth=0.5, alpha=0.8)
    ax.add_patch(c)
    crowd_patches.append(c)

# elite circle
elite_patch = Circle((0, 0), radius=cfg.agent_radius, facecolor="red", edgecolor="black",
                     linewidth=0.8, alpha=0.9)
ax.add_patch(elite_patch)

def update(frame):
    pos = positions[frame]
    for i, c in enumerate(crowd_patches):
        c.center = pos[i]
    elite_patch.center = pos[-1]
    return crowd_patches + [elite_patch]

ani = FuncAnimation(fig, update, frames=len(positions), interval=40, blit=True)

outfile = f"RESULTS/videos/{cfg.reward_mode}_rollout_new.mp4"
ani.save(outfile, writer="ffmpeg", dpi=120)

print(f"Saved {outfile}")
plt.close()
