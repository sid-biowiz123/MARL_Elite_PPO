import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import matplotlib as mpl
import imageio_ffmpeg

from config import Config
from env.elite_crowd_env import EliteCrowdEnv
from rl.policy import GaussianActorCritic

# ---- tell matplotlib where ffmpeg is ----
mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# ---------------- setup ----------------
cfg = Config()
env = EliteCrowdEnv(cfg)

OBS_DIM = 5
ACT_DIM = 2

policy = GaussianActorCritic(obs_dim=OBS_DIM, act_dim=ACT_DIM)
policy.load_state_dict(
    torch.load("RESULTS/models/crowd_ppo_final_classic.pt", map_location="cpu")
)
policy.eval()

os.makedirs("RESULTS/videos", exist_ok=True)

# ---------------- rollout ----------------
obs = env.reset()
positions = []
done = False

while not done:
    with torch.no_grad():
        O = torch.from_numpy(obs).float()
        mu, _, _ = policy(O)
        action = torch.tanh(mu).numpy()

    obs, _, done, _ = env.step(action)
    positions.append(env.pos.copy())

# ---------------- visualization ----------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, cfg.Lx)
ax.set_ylim(0, cfg.Ly)
ax.set_aspect("equal")
ax.set_title("PPO Crowd Control (True Physical Radii)")

# ---- create patches ----
crowd_patches = []
for _ in range(cfg.num_crowd):
    c = Circle(
        (0, 0),
        radius=cfg.agent_radius,
        facecolor="gray",
        edgecolor="black",
        linewidth=0.5,
        alpha=0.8
    )
    ax.add_patch(c)
    crowd_patches.append(c)

elite_patch = Circle(
    (0, 0),
    radius=cfg.agent_radius,
    facecolor="red",
    edgecolor="black",
    linewidth=0.8,
    alpha=0.9
)
ax.add_patch(elite_patch)

# ---- animation update ----
def update(frame):
    pos = positions[frame]

    for i, c in enumerate(crowd_patches):
        c.center = pos[i]

    elite_patch.center = pos[-1]

    return crowd_patches + [elite_patch]

ani = FuncAnimation(
    fig,
    update,
    frames=len(positions),
    interval=40,
    blit=True
)

outfile = "RESULTS/videos/ppo_patches_new.mp4"
ani.save(outfile, writer="ffmpeg", dpi=120)

print(f"PPO MP4 video saved to {outfile}")
plt.close()
