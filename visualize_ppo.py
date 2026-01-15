import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib as mpl
import imageio_ffmpeg

from config import Config
from env.elite_crowd_env import EliteCrowdEnv
from rl.policy import GaussianActorCritic

# ---- tell matplotlib where ffmpeg is (pip-installed) ----
mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# ---------------- setup ----------------
cfg = Config()
env = EliteCrowdEnv(cfg)

OBS_DIM = cfg.grid_K * cfg.grid_K + 2

policy = GaussianActorCritic(obs_dim=OBS_DIM, act_dim=2)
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
        O = torch.from_numpy(obs).float().unsqueeze(0)
        mu, _, _ = policy(O)
        crowd_act = torch.tanh(mu).squeeze(0).numpy()

    elite_act = np.zeros(2)
    obs, _, done, _ = env.step(crowd_act, elite_act)
    positions.append(env.pos.copy())

# ---------------- animation ----------------
fig, ax = plt.subplots()
ax.set_xlim(0, cfg.Lx)
ax.set_ylim(0, cfg.Ly)

crowd_scatter = ax.scatter([], [], s=10, c="gray")
elite_scatter = ax.scatter([], [], s=60, c="red")

def update(frame):
    pos = positions[frame]
    crowd_scatter.set_offsets(pos[:-1])
    elite_scatter.set_offsets(pos[-1:])
    return crowd_scatter, elite_scatter

ani = FuncAnimation(fig, update, frames=len(positions), interval=40)

outfile = "RESULTS/videos/ppo_new.mp4"
ani.save(outfile, writer="ffmpeg", dpi=120)

print(f"PPO MP4 video saved to {outfile}")
plt.close()
