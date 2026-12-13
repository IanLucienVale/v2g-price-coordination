"""Sanity check for the from-scratch PPO on gymnasium Pendulum-v1.
Pass: mean return of the last 10 iterations > -400 (random policy is about -1200)."""
import os, sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, gymnasium as gym
from v2g.ppo import PPO, PPOConfig

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
env = gym.make("Pendulum-v1")
agent = PPO(3, 1, PPOConfig(gamma=0.9, lr=1e-3, minibatch=64, epochs=10, init_log_std=0.0), seed=seed)
obs, _ = env.reset(seed=seed)
hist, t0 = [], time.time()
for it in range(150):
    trajs, rets = [], []
    for ep in range(10):  # 10 x 200 = 2000 steps per iteration
        tr = dict(obs=[], u=[], logp=[], val=[], rew=[])
        obs, _ = env.reset(); R = 0.0
        while True:
            u, lp, v = agent.act(obs)
            nobs, r, term, trunc, _ = env.step(np.clip(u, -1, 1) * 2.0)
            for k, x in zip(("obs", "u", "logp", "val", "rew"), (obs, u, lp, v, r)):
                tr[k].append(x)
            R += r; obs = nobs
            if term or trunc:
                tr["last_val"] = 0.0 if term else agent.value(obs)
                break
        trajs.append(tr); rets.append(R)
    agent.update(trajs)
    hist.append(float(np.mean(rets)))
    if it % 25 == 0 or it == 149:
        print(f"iter {it:3d}  mean return {hist[-1]:8.1f}  ({time.time()-t0:.0f}s)", flush=True)
final = float(np.mean(hist[-10:]))
print(json.dumps(dict(seed=seed, final_mean_return=final, passed=final > -400)))
os.makedirs("results", exist_ok=True)
json.dump(dict(seed=seed, history=hist, final=final), open(f"results/ppo_pendulum_seed{seed}.json", "w"))
