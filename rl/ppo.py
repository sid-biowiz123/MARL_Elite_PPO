import torch
import numpy as np

def compute_gae(rew, val, done, gamma, lam):
    adv = np.zeros_like(rew)
    gae = 0.0
    for t in reversed(range(len(rew))):
        delta = rew[t] + gamma * (1 - done[t]) * val[t+1] - val[t]
        gae = delta + gamma * lam * (1 - done[t]) * gae
        adv[t] = gae
    return adv

import torch

def ppo_update(policy, optimizer, obs, act, adv, ret, logp_old, cfg):
    """
    Global PPO update (mean-field control)
    obs: (T, obs_dim)
    act: (T, act_dim)
    adv: (T,)
    ret: (T,)
    logp_old: (T,)
    """

    mu, std, v = policy(obs)

    dist = torch.distributions.Normal(mu, std)
    logp = dist.log_prob(act).sum(-1)   # (T,)

    ratio = torch.exp(logp - logp_old)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv

    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = (ret - v).pow(2).mean()
    entropy = dist.entropy().sum(-1).mean()

    loss = policy_loss + 0.5 * value_loss - cfg.entropy_coef * entropy

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


