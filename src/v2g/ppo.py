"""Proximal Policy Optimization, written from scratch in PyTorch.

Continuous actions: diagonal Gaussian with a state-independent log-std; the
caller maps the unbounded sample to its action range. Implements GAE(lambda),
the clipped surrogate, a value loss, an entropy bonus, running observation
normalisation, reward scaling by the running std of the discounted return, and
per-batch advantage normalisation. No RL library is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape) if self.mean.shape else np.asarray(x, dtype=np.float64).ravel()
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def state(self):
        return dict(mean=self.mean.copy(), var=self.var.copy(), count=self.count)

    def load(self, s):
        self.mean, self.var, self.count = s["mean"].copy(), s["var"].copy(), s["count"]


def mlp(n_in, n_out, hidden=(64, 64), out_gain=1.0):
    layers, last = [], n_in
    for h in hidden:
        lin = nn.Linear(last, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        last = h
    out = nn.Linear(last, n_out)
    nn.init.orthogonal_(out.weight, out_gain); nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(64, 64), init_log_std=-0.5):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.v = mlp(obs_dim, 1, hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 10
    minibatch: int = 256
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: tuple = (64, 64)
    init_log_std: float = -0.5
    norm_obs: bool = True
    scale_reward: bool = True
    obs_clip: float = 10.0
    target_kl: float | None = None   # stop the epoch loop once the epoch-mean approx KL exceeds 1.5 x target


class PPO:
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig = PPOConfig(), seed: int = 0):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.net = ActorCritic(obs_dim, act_dim, cfg.hidden, cfg.init_log_std)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.ret_rms = RunningMeanStd(())

    # ---------------------------------------------------------------- acting
    def norm(self, obs: np.ndarray) -> np.ndarray:
        if not self.cfg.norm_obs:
            return obs
        return np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8), -self.cfg.obs_clip, self.cfg.obs_clip)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        """obs: raw (unnormalised) observation. Returns (u, logp, value) with u unbounded."""
        o = torch.as_tensor(self.norm(obs), dtype=torch.float32)
        d = self.net.dist(o)
        u = d.mean if deterministic else d.sample()
        return u.numpy(), d.log_prob(u).sum(-1).item(), self.net.v(o).item()

    @torch.no_grad()
    def value(self, obs: np.ndarray) -> float:
        return self.net.v(torch.as_tensor(self.norm(obs), dtype=torch.float32)).item()

    # --------------------------------------------------------------- update
    def update(self, trajs: list[dict]) -> dict:
        """trajs: list of dicts with arrays obs (raw), u, logp, val, rew, and scalars
        last_val (bootstrap value, 0 if terminal). Updates statistics then the networks."""
        c = self.cfg
        # reward scaling by the std of the discounted return
        if c.scale_reward:
            for tr in trajs:
                ret, rets = 0.0, []
                for r in tr["rew"]:
                    ret = c.gamma * ret + r
                    rets.append(ret)
                self.ret_rms.update(np.array(rets))
        scale = np.sqrt(self.ret_rms.var + 1e-8) if c.scale_reward else 1.0
        O, U, LP, ADV, RET = [], [], [], [], []
        for tr in trajs:
            rew = np.asarray(tr["rew"]) / scale
            val = np.asarray(tr["val"]) / 1.0
            last = tr["last_val"]
            T = len(rew)
            adv = np.zeros(T)
            gae = 0.0
            for t in reversed(range(T)):
                nv = val[t + 1] if t + 1 < T else last
                delta = rew[t] + c.gamma * nv - val[t]
                gae = delta + c.gamma * c.lam * gae
                adv[t] = gae
            O.append(self.norm(np.asarray(tr["obs"]))); U.append(np.asarray(tr["u"]))
            LP.append(np.asarray(tr["logp"])); ADV.append(adv); RET.append(adv + val)
        # observation statistics update after normalising this batch (values were computed with the old stats)
        if c.norm_obs:
            self.obs_rms.update(np.concatenate([np.asarray(tr["obs"]) for tr in trajs]))
        O = torch.as_tensor(np.concatenate(O), dtype=torch.float32)
        U = torch.as_tensor(np.concatenate(U), dtype=torch.float32)
        LP = torch.as_tensor(np.concatenate(LP), dtype=torch.float32)
        ADV = torch.as_tensor(np.concatenate(ADV), dtype=torch.float32)
        RET = torch.as_tensor(np.concatenate(RET), dtype=torch.float32)
        assert torch.isfinite(O).all() and torch.isfinite(ADV).all(), "non-finite observations or advantages"
        # normalise advantages over the whole batch (a per-minibatch std is NaN for a 1-sample minibatch)
        ADV = (ADV - ADV.mean()) / (ADV.std(unbiased=False) + 1e-8)
        n = len(O)
        stats = dict(pi_loss=0.0, v_loss=0.0, entropy=0.0, approx_kl=0.0, clipfrac=0.0, k=0)
        for _ in range(c.epochs):
            ep_kl, ep_k = 0.0, 0
            perm = torch.randperm(n)
            for s in range(0, n, c.minibatch):
                idx = perm[s:s + c.minibatch]
                if len(idx) < 8 and n >= 8:  # fold a tiny tail into nothing rather than take a noisy step
                    continue
                d = self.net.dist(O[idx])
                lp = d.log_prob(U[idx]).sum(-1)
                ratio = (lp - LP[idx]).exp()
                a = ADV[idx]
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                v_loss = ((self.net.v(O[idx]).squeeze(-1) - RET[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pi_loss + c.vf_coef * v_loss - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pi_loss"] += pi_loss.item(); stats["v_loss"] += v_loss.item()
                    stats["entropy"] += ent.item(); stats["approx_kl"] += (LP[idx] - lp).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > c.clip).float().mean().item(); stats["k"] += 1
                    ep_kl += (LP[idx] - lp).mean().item(); ep_k += 1
            stats["epochs_run"] = stats.get("epochs_run", 0) + 1
            if c.target_kl is not None and ep_k and ep_kl / ep_k > 1.5 * c.target_kl:
                break
        k = max(stats.pop("k"), 1)
        epochs_run = stats.pop("epochs_run", 0)
        out = {key: v / k for key, v in stats.items()}
        out["epochs_run"] = epochs_run
        out["log_std"] = self.net.log_std.detach().mean().item()
        return out

    # ----------------------------------------------------------- persistence
    def state_dict(self):
        return dict(net=self.net.state_dict(), obs_rms=self.obs_rms.state(), ret_rms=self.ret_rms.state())

    def load_state_dict(self, s):
        self.net.load_state_dict(s["net"]); self.obs_rms.load(s["obs_rms"]); self.ret_rms.load(s["ret_rms"])
