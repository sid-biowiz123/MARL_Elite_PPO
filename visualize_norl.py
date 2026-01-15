import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import matplotlib as mpl
import imageio_ffmpeg

from config import Config
from env.elite_crowd_env_repulsion import EliteCrowdEnvExpMemory

mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

cfg = Config()
cfg.reward_mode = "A"

env = EliteCrowdEnvExpMemory(cfg)
os.makedirs("RESULTS/videos", exist_ok=True)

obs = env.reset()
positions = []

for _ in range(cfg.max_steps):
    obs, _, done, _ = env.step()
    positions.append(env.pos.copy())
    if done:
        break

fig, ax = plt.subplots(figsize=(10, 4))
ax.set_xlim(0, cfg.Lx)
ax.set_ylim(0, cfg.Ly)
ax.set_aspect("equal")
ax.set_title("A: No-RL (Blind Elite + Repulsion/Noise Crowd)")

crowd_patches = []
for _ in range(cfg.num_crowd - 1):
    c = Circle((0, 0), cfg.agent_radius, fc="gray", ec="black", alpha=0.8)
    ax.add_patch(c)
    crowd_patches.append(c)

elite_patch = Circle((0, 0), cfg.agent_radius, fc="red", ec="black")
ax.add_patch(elite_patch)

def update(i):
    pos = positions[i]
    for j, c in enumerate(crowd_patches):
        c.center = pos[j]
    elite_patch.center = pos[-1]
    return crowd_patches + [elite_patch]

ani = FuncAnimation(fig, update, frames=len(positions), interval=40, blit=True)
outfile = "RESULTS/videos/A_norl_final_check.mp4"
ani.save(outfile, writer="ffmpeg", dpi=120)

print(f"Saved {outfile}")
plt.close()
