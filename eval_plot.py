import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from config import Config
from env.elite_crowd_env_repulsion import EliteCrowdEnvExpMemory
from rl.policy import GaussianActorCritic


# =========================
# Utility: metrics
# =========================

def periodic_diff(A, b, Lx, Ly):
    diff = A - b[None, :]
    diff[:, 0] -= Lx * np.round(diff[:, 0] / Lx)
    diff[:, 1] -= Ly * np.round(diff[:, 1] / Ly)
    return diff

def compute_front_occupancy(pos, elite_idx, cfg):
    elite_pos = pos[elite_idx]
    crowd_pos = pos[:elite_idx]
    diff = periodic_diff(crowd_pos, elite_pos, cfg.Lx, cfg.Ly)
    dx = diff[:, 0]
    dy = diff[:, 1]
    in_front = (dx > 0.0) & (dx < cfg.corridor_L) & (np.abs(dy) < cfg.corridor_W / 2.0)
    return int(np.sum(in_front))

def compute_elite_contacts(pos, elite_idx, cfg):
    elite_pos = pos[elite_idx]
    crowd_pos = pos[:elite_idx]
    diff = periodic_diff(crowd_pos, elite_pos, cfg.Lx, cfg.Ly)
    dist = np.linalg.norm(diff, axis=1)
    return int(np.sum(dist < (cfg.contact_dist * cfg.agent_radius)))

def rollout_episode(mode, cfg, elite_policy=None, crowd_block_policy=None, crowd_free_policy=None, seed=None):
    """
    Returns a dict with:
    - success (0/1)
    - steps_to_goal
    - time_to_goal
    - elite_traj (T,2)
    - crowd_pos_all (T,N,2)
    - front_occ (T,)
    - elite_contacts (T,)
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    cfg_local = cfg
    cfg_local.reward_mode = mode

    env = EliteCrowdEnvExpMemory(cfg_local)
    obs = env.reset()

    elite_traj = []
    crowd_pos_all = []
    front_occ = []
    elite_contacts = []

    done = False
    steps = 0

    while not done and steps < cfg_local.max_steps:
        # Default actions
        a_elite = None
        a_block = None
        a_free = None

        if mode == "A":
            # env uses baseline motion; no actions needed
            pass

        elif mode == "B":
            # elite policy only
            with torch.no_grad():
                Oe = torch.from_numpy(obs["elite"]).float()
                mu_e, _, _ = elite_policy(Oe)
                a_elite = torch.clamp(mu_e, -1.0, 1.0).numpy()

        elif mode == "C":
            with torch.no_grad():
                # elite action
                Oe = torch.from_numpy(obs["elite"]).float()
                mu_e, _, _ = elite_policy(Oe)
                a_elite = torch.clamp(mu_e, -1.0, 1.0).numpy()

                # crowd actions by group (use env's exact grouping)
                Oc_all = torch.from_numpy(obs["crowd"]).float()
                block_mask, free_mask = env._compute_groups()
                idx_block = np.where(block_mask)[0]
                idx_free = np.where(free_mask)[0]

                if idx_block.size > 0:
                    Oc_b = Oc_all[idx_block]
                    mu_b, _, _ = crowd_block_policy(Oc_b)
                    a_block = torch.clamp(mu_b, -1.0, 1.0).numpy()

                if idx_free.size > 0:
                    Oc_f = Oc_all[idx_free]
                    mu_f, _, _ = crowd_free_policy(Oc_f)
                    a_free = torch.clamp(mu_f, -1.0, 1.0).numpy()

        # step
        if mode == "A":
            obs, _, done, info = env.step()
        elif mode == "B":
            obs, _, done, info = env.step(action_elite=a_elite)
        else:
            obs, _, done, info = env.step(action_elite=a_elite, action_crowd_block=a_block, action_crowd_free=a_free)

        # log
        elite_traj.append(env.pos[env.elite].copy())
        crowd_pos_all.append(env.pos[:env.elite].copy())

        front_occ.append(compute_front_occupancy(env.pos, env.elite, cfg_local))
        elite_contacts.append(compute_elite_contacts(env.pos, env.elite, cfg_local))

        steps += 1

        if info.get("reached_goal", False):
            break

    success = 1 if env.pos[env.elite, 0] >= cfg_local.elite_goal_x else 0
    steps_to_goal = steps if success else cfg_local.max_steps
    time_to_goal = steps_to_goal * cfg_local.dt

    return {
        "success": success,
        "steps_to_goal": steps_to_goal,
        "time_to_goal": time_to_goal,
        "elite_traj": np.array(elite_traj),
        "crowd_pos_all": np.array(crowd_pos_all),
        "front_occ": np.array(front_occ),
        "elite_contacts": np.array(elite_contacts),
    }


# =========================
# Main: evaluation + plots
# =========================

def main():
    cfg = Config()

    os.makedirs("RESULTS/eval_3", exist_ok=True)
    os.makedirs("RESULTS/figures_3", exist_ok=True)

    device = torch.device("cpu")

    # ---------- load models ----------
    # B: elite only
    elite_B = GaussianActorCritic(obs_dim=cfg.elite_obs_dim, act_dim=cfg.elite_act_dim).to(device)
    elite_B.load_state_dict(torch.load("RESULTS/models/elite_B_final.pt", map_location="cpu"))
    elite_B.eval()

    # C: elite + crowd split policies
    elite_C = GaussianActorCritic(obs_dim=cfg.elite_obs_dim, act_dim=cfg.elite_act_dim).to(device)
    elite_C.load_state_dict(torch.load("RESULTS/models/elite_C_final.pt", map_location="cpu"))
    elite_C.eval()

    crowd_block_C = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim).to(device)
    crowd_block_C.load_state_dict(torch.load("RESULTS/models/crowd_block_C_final.pt", map_location="cpu"))
    crowd_block_C.eval()

    crowd_free_C = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim).to(device)
    crowd_free_C.load_state_dict(torch.load("RESULTS/models/crowd_free_C_final.pt", map_location="cpu"))
    crowd_free_C.eval()

    # ---------- evaluation ----------
    N = 20  # number of evaluation rollouts per mode
    seeds = list(range(100, 100 + N))

    results = {"A": [], "B": [], "C": []}

    for mode in ["A", "B", "C"]:
        for s in seeds:
            if mode == "A":
                ep = rollout_episode("A", cfg, seed=s)
            elif mode == "B":
                ep = rollout_episode("B", cfg, elite_policy=elite_B, seed=s)
            else:
                ep = rollout_episode(
                    "C", cfg,
                    elite_policy=elite_C,
                    crowd_block_policy=crowd_block_C,
                    crowd_free_policy=crowd_free_C,
                    seed=s
                )
            results[mode].append(ep)

        # save per mode
        np.savez(
            f"RESULTS/eval_3/{mode}_eval.npz",
            steps_to_goal=np.array([r["steps_to_goal"] for r in results[mode]]),
            time_to_goal=np.array([r["time_to_goal"] for r in results[mode]]),
            success=np.array([r["success"] for r in results[mode]]),
        )

    # ---------- table ----------
    def mean_std(x):
        return float(np.mean(x)), float(np.std(x))

    lines = []
    header = "Mode,SuccessRate,StepsToGoal_mean,StepsToGoal_std,TimeToGoal_mean,TimeToGoal_std,FrontOcc_mean,FrontOcc_std,Contacts_mean,Contacts_std"
    lines.append(header)

    for mode in ["A", "B", "C"]:
        succ = np.array([r["success"] for r in results[mode]])
        steps = np.array([r["steps_to_goal"] for r in results[mode]])
        time = np.array([r["time_to_goal"] for r in results[mode]])

        front_avg = np.array([np.mean(r["front_occ"]) for r in results[mode]])
        contacts_sum = np.array([np.sum(r["elite_contacts"]) for r in results[mode]])

        srate = float(np.mean(succ))

        m_steps, sd_steps = mean_std(steps)
        m_time, sd_time = mean_std(time)
        m_front, sd_front = mean_std(front_avg)
        m_cont, sd_cont = mean_std(contacts_sum)

        lines.append(
            f"{mode},{srate:.3f},{m_steps:.2f},{sd_steps:.2f},{m_time:.3f},{sd_time:.3f},{m_front:.2f},{sd_front:.2f},{m_cont:.2f},{sd_cont:.2f}"
        )

    table_path = "RESULTS/figures_3/table1_metrics.csv"
    with open(table_path, "w") as f:
        f.write("\n".join(lines))

    print(f"[OK] Saved table: {table_path}")

    # ---------- Figure 1: elite traj + crowd density ----------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    modes = ["A", "B", "C"]

    for ax, mode in zip(axes, modes):
        # pick one representative episode (first)
        ep = results[mode][0]
        elite_traj = ep["elite_traj"]
        crowd_pos = ep["crowd_pos_all"]  # (T,N,2)

        # crowd density heatmap
        all_xy = crowd_pos.reshape(-1, 2)
        H, xedges, yedges = np.histogram2d(all_xy[:, 0], all_xy[:, 1], bins=60, range=[[0, cfg.Lx], [0, cfg.Ly]])

        ax.imshow(
            H.T,
            origin="lower",
            extent=[0, cfg.Lx, 0, cfg.Ly],
            aspect="equal",
            alpha=0.85
        )

        # elite trajectory
        ax.plot(elite_traj[:, 0], elite_traj[:, 1], linewidth=2.5)

        ax.scatter(elite_traj[0, 0], elite_traj[0, 1], marker="o", s=40)
        ax.axvline(cfg.elite_goal_x, linestyle="--", linewidth=1.5)

        ax.set_xlim(0, cfg.Lx)
        ax.set_ylim(0, cfg.Ly)
        ax.set_title(f"Mode {mode}: Trajectory + Crowd Density")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout()
    fig1_path = "RESULTS/figures_3/figure1_trajectories_density.png"
    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved Figure 1: {fig1_path}")

    # ---------- Figure 2: time-series ----------
    # plot mean front occupancy and mean contacts over time
    fig2, axes2 = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    for mode in modes:
        # pad sequences to same length
        maxT = max(len(r["front_occ"]) for r in results[mode])

        front_mat = np.full((N, maxT), np.nan)
        cont_mat = np.full((N, maxT), np.nan)

        for i, r in enumerate(results[mode]):
            T = len(r["front_occ"])
            front_mat[i, :T] = r["front_occ"]
            cont_mat[i, :T] = r["elite_contacts"]

        front_mean = np.nanmean(front_mat, axis=0)
        front_std = np.nanstd(front_mat, axis=0)

        cont_mean = np.nanmean(cont_mat, axis=0)
        cont_std = np.nanstd(cont_mat, axis=0)

        t = np.arange(maxT) * cfg.dt

        axes2[0].plot(t, front_mean, label=f"{mode}")
        axes2[0].fill_between(t, front_mean - front_std, front_mean + front_std, alpha=0.2)

        axes2[1].plot(t, cont_mean, label=f"{mode}")
        axes2[1].fill_between(t, cont_mean - cont_std, cont_mean + cont_std, alpha=0.2)

    axes2[0].set_title("Front Corridor Occupancy vs Time")
    axes2[0].set_ylabel("Agents in corridor")
    axes2[0].legend()

    axes2[1].set_title("Elite Contact Count vs Time")
    axes2[1].set_ylabel("Contacts")
    axes2[1].set_xlabel("Time (s)")
    axes2[1].legend()

    fig2.tight_layout()
    fig2_path = "RESULTS/figures_3/figure2_timeseries.png"
    fig2.savefig(fig2_path, dpi=200)
    plt.close(fig2)
    print(f"[OK] Saved Figure 2: {fig2_path}")

    print("\nAll evaluation + plots complete.")


if __name__ == "__main__":
    main()
