import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from config import Config
from env.elite_crowd_env import EliteCrowdEnv

# ---------------- setup ----------------
cfg = Config()
env = EliteCrowdEnv(cfg)

os.makedirs("RESULTS/videos", exist_ok=True)

obs = env.reset()

positions = []

# ---------------- rollout ----------------
done = False
while not done:
    # ---- NO-RL actions ----
    crowd_act = np.zeros((cfg.num_crowd, 2))
    elite_act = np.zeros(2)

    obs, _, done, _ = env.step(crowd_act, elite_act)
    positions.append(env.pos.copy())

# ---------------- animation ----------------
fig, ax = plt.subplots()
ax.set_xlim(0, cfg.Lx)
ax.set_ylim(0, cfg.Ly)
ax.set_aspect("equal")

crowd_scatter = ax.scatter([], [], c="gray", s=10)
elite_scatter = ax.scatter([], [], c="red", s=50)

def update(frame):
    pos = positions[frame]
    crowd_scatter.set_offsets(pos[:-1])
    elite_scatter.set_offsets(pos[-1:])
    return crowd_scatter, elite_scatter

ani = FuncAnimation(
    fig,
    update,
    frames=len(positions),
    interval=30,
    blit=True
)

outfile = "RESULTS/videos/no_rl.mp4"
ani.save(outfile, writer="ffmpeg")

print(f"Saved video to {outfile}")
plt.close()
