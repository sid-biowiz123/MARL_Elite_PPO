import os
import torch
import numpy as np

from config import Config
from env.elite_crowd_env_repulsion import EliteCrowdEnvExpMemory
from rl.policy import GaussianActorCritic
from rl.buffer import RolloutBuffer
from rl.ppo import compute_gae, ppo_update

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = EliteCrowdEnvExpMemory(cfg)

elite_policy = GaussianActorCritic(obs_dim=cfg.elite_obs_dim, act_dim=cfg.elite_act_dim).to(device)
elite_opt = torch.optim.Adam(elite_policy.parameters(), lr=cfg.lr)

crowd_block_policy = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim).to(device)
crowd_block_opt = torch.optim.Adam(crowd_block_policy.parameters(), lr=cfg.lr)

crowd_free_policy = GaussianActorCritic(obs_dim=cfg.crowd_obs_dim, act_dim=cfg.crowd_act_dim).to(device)
crowd_free_opt = torch.optim.Adam(crowd_free_policy.parameters(), lr=cfg.lr)

os.makedirs("RESULTS/models", exist_ok=True)
os.makedirs("RESULTS/metrics", exist_ok=True)

def sample_action(policy, obs_tensor):
    mu, std, v = policy(obs_tensor)
    dist = torch.distributions.Normal(mu, std)
    a = dist.sample()
    logp = dist.log_prob(a).sum(-1)
    a = torch.clamp(a, -1.0, 1.0)
    return a, logp, v

def ppo_update_from_steps(policy, opt, obs_steps, act_steps, logp_steps, val_steps, rew_steps, done_steps):
    """
    obs_steps: list of tensors [ (Mi,obs_dim) ] for each step i
    act_steps: list of tensors [ (Mi,act_dim) ]
    logp_steps: list of tensors [ (Mi,) ]
    val_steps: list of tensors [ (Mi,) ]
    rew_steps: list of scalar floats (per step)
    done_steps: list of bools
    """
    if len(rew_steps) == 0:
        return

    # GAE on mean value per step (CTDE-ish approximation)
    with torch.no_grad():
        values = torch.stack([v.mean() for v in val_steps] + [torch.zeros((), device=device)])

    adv = compute_gae(
        np.array(rew_steps, dtype=np.float32),
        values.cpu().numpy(),
        np.array(done_steps, dtype=np.float32),
        cfg.gamma,
        cfg.lam
    )
    ret = adv + values[:-1].cpu().numpy()

    adv = torch.tensor(adv, dtype=torch.float32, device=device)
    ret = torch.tensor(ret, dtype=torch.float32, device=device)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    # flatten per-agent batches
    obs_batch = torch.cat(obs_steps, dim=0)
    act_batch = torch.cat(act_steps, dim=0)
    logp_old = torch.cat(logp_steps, dim=0)

    # expand advantages/returns to per-agent counts
    counts = [x.shape[0] for x in obs_steps]
    adv_exp = torch.cat([adv[i].repeat(counts[i]) for i in range(len(counts))], dim=0)
    ret_exp = torch.cat([ret[i].repeat(counts[i]) for i in range(len(counts))], dim=0)

    for _ in range(cfg.ppo_epochs):
        ppo_update(
            policy, opt,
            obs=obs_batch,
            act=act_batch,
            adv=adv_exp,
            ret=ret_exp,
            logp_old=logp_old,
            cfg=cfg
        )

for ep in range(cfg.train_epochs):
    elite_buf = RolloutBuffer()

    # group step storage
    block_obs_steps, block_act_steps, block_logp_steps, block_val_steps = [], [], [], []
    block_rew_steps, block_done_steps = [], []

    free_obs_steps, free_act_steps, free_logp_steps, free_val_steps = [], [], [], []
    free_rew_steps, free_done_steps = [], []

    obs = env.reset()
    done = False

    while not done:
        # elite
        Oe = torch.from_numpy(obs["elite"]).float().to(device)
        ae, logp_e, ve = sample_action(elite_policy, Oe)

        # crowd all obs
        Oc_all = torch.from_numpy(obs["crowd"]).float().to(device)  # (N, obs_dim)

        # split masks from obs itself: in_corridor feature is index 6 in our obs builder
        # compute masks using env (exact same as env will apply)
        block_mask, free_mask = env._compute_groups()

        idx_block = torch.from_numpy(np.where(block_mask)[0]).to(device)
        idx_free  = torch.from_numpy(np.where(free_mask)[0]).to(device)


        # sample block actions
        if idx_block.numel() > 0:
            Oc_b = Oc_all[idx_block]
            ab, logp_b, vb = sample_action(crowd_block_policy, Oc_b)
        else:
            Oc_b = None
            ab = None
            logp_b = None
            vb = None

        # sample free actions
        if idx_free.numel() > 0:
            Oc_f = Oc_all[idx_free]
            af, logp_f, vf = sample_action(crowd_free_policy, Oc_f)
        else:
            Oc_f = None
            af = None
            logp_f = None
            vf = None

        # step env (pass numpy arrays; env handles empty groups)
        obs2, r_total, done, info = env.step(
            action_elite=ae.detach().cpu().numpy(),
            action_crowd_block=(ab.detach().cpu().numpy() if ab is not None else None),
            action_crowd_free=(af.detach().cpu().numpy() if af is not None else None),
        )

        # store elite with elite reward
        r_elite = float(info.get("r_elite", 0.0))
        elite_buf.store(Oe.detach(), ae.detach(), r_elite, ve.detach(), logp_e.detach(), done)

        # store block group step
        r_block = float(info.get("r_crowd_block", 0.0))
        if Oc_b is not None:
            block_obs_steps.append(Oc_b.detach())
            block_act_steps.append(ab.detach())
            block_logp_steps.append(logp_b.detach())
            block_val_steps.append(vb.detach())
            block_rew_steps.append(r_block)
            block_done_steps.append(done)

        # store free group step
        r_free = float(info.get("r_crowd_free", 0.0))
        if Oc_f is not None:
            free_obs_steps.append(Oc_f.detach())
            free_act_steps.append(af.detach())
            free_logp_steps.append(logp_f.detach())
            free_val_steps.append(vf.detach())
            free_rew_steps.append(r_free)
            free_done_steps.append(done)

        obs = obs2

    # ===== elite update =====
    with torch.no_grad():
        values_e = torch.stack(elite_buf.val + [torch.zeros((), device=device)])

    adv_e = compute_gae(
        np.array(elite_buf.rew, dtype=np.float32),
        values_e.cpu().numpy(),
        np.array(elite_buf.done, dtype=np.float32),
        cfg.gamma, cfg.lam
    )
    ret_e = adv_e + values_e[:-1].cpu().numpy()

    adv_e = torch.tensor(adv_e, dtype=torch.float32, device=device)
    ret_e = torch.tensor(ret_e, dtype=torch.float32, device=device)
    adv_e = (adv_e - adv_e.mean()) / (adv_e.std() + 1e-8)

    for _ in range(cfg.ppo_epochs):
        ppo_update(
            elite_policy, elite_opt,
            obs=torch.stack(elite_buf.obs),
            act=torch.stack(elite_buf.act),
            adv=adv_e,
            ret=ret_e,
            logp_old=torch.stack(elite_buf.logp),
            cfg=cfg
        )

    # ===== crowd updates =====
    ppo_update_from_steps(
        crowd_block_policy, crowd_block_opt,
        block_obs_steps, block_act_steps, block_logp_steps, block_val_steps,
        block_rew_steps, block_done_steps
    )

    ppo_update_from_steps(
        crowd_free_policy, crowd_free_opt,
        free_obs_steps, free_act_steps, free_logp_steps, free_val_steps,
        free_rew_steps, free_done_steps
    )

    if ep % 10 == 0:
        print(
            f"Episode {ep:5d} | "
            f"EliteR {np.sum(elite_buf.rew):8.2f} | "
            f"BlockR {np.sum(block_rew_steps):8.2f} | "
            f"FreeR {np.sum(free_rew_steps):8.2f} | "
            f"n_block(avg) {info.get('n_block',0)}"
        )

    if ep % 50 == 0 and ep > 0:
        torch.save(elite_policy.state_dict(), f"RESULTS/models/elite_{cfg.reward_mode}_ep{ep}.pt")
        torch.save(crowd_block_policy.state_dict(), f"RESULTS/models/crowd_block_{cfg.reward_mode}_ep{ep}.pt")
        torch.save(crowd_free_policy.state_dict(), f"RESULTS/models/crowd_free_{cfg.reward_mode}_ep{ep}.pt")

torch.save(elite_policy.state_dict(), f"RESULTS/models/elite_{cfg.reward_mode}_final.pt")
torch.save(crowd_block_policy.state_dict(), f"RESULTS/models/crowd_block_{cfg.reward_mode}_final.pt")
torch.save(crowd_free_policy.state_dict(), f"RESULTS/models/crowd_free_{cfg.reward_mode}_final.pt")

print("Training complete.")
