"""Train a residual SAC policy on top of the racing controller, one env per CARLA server.

    python roar_racing/rl_train.py --run runs/rl/sac1 --ports 2000 2010 2020 2030 --steps 3000000
    python roar_racing/rl_train.py --run runs/rl/sac1 --resume runs/rl/sac1/ckpt_400000.zip ...

Every --save-every env steps: <run>/ckpt_N.zip (full model + replay buffer pointer) and <run>/actor_N.npz
(deterministic actor for controller.NumpyPolicy, i.e. evaluate.py "_rl_policy"). Training progress:
<run>/progress.csv (SB3 logger) and <run>/laps_<port>.jsonl (every lap time / crash, with exploration).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def make_env(port, run_dir, kw):
    def _f():
        sys.path.insert(0, HERE)
        from rl_env import RacingResidualEnv
        return RacingResidualEnv(port=port, log_dir=run_dir, **kw)
    return _f


def export_actor(model, path):
    import torch
    a = model.policy.actor
    lins = [m for m in a.latent_pi if isinstance(m, torch.nn.Linear)]
    d = {}
    for k, l in enumerate(lins):
        d[f"W{k}"] = l.weight.detach().cpu().numpy()
        d[f"b{k}"] = l.bias.detach().cpu().numpy()
    mu = a.mu
    if isinstance(mu, torch.nn.Sequential):            # gSDE: Linear + Hardtanh(-clip_mean, clip_mean)
        d["mu_clip"] = np.float32(getattr(a, "clip_mean", 2.0))
        mu = [m for m in mu if isinstance(m, torch.nn.Linear)][0]
    d["Wmu"] = mu.weight.detach().cpu().numpy()
    d["bmu"] = mu.bias.detach().cpu().numpy()
    np.savez(path, **d)


def load_actor(model, path):
    """Inverse of export_actor: overwrite the actor's weights with an exported actor_*.npz (e.g. a weight average)."""
    import torch
    d = np.load(path)
    a = model.policy.actor
    lins = [m for m in a.latent_pi if isinstance(m, torch.nn.Linear)]
    mu = a.mu if not isinstance(a.mu, torch.nn.Sequential) else [m for m in a.mu if isinstance(m, torch.nn.Linear)][0]
    with torch.no_grad():
        for k, l in enumerate(lins):
            l.weight.copy_(torch.as_tensor(d[f"W{k}"]))
            l.bias.copy_(torch.as_tensor(d[f"b{k}"]))
        mu.weight.copy_(torch.as_tensor(d["Wmu"]))
        mu.bias.copy_(torch.as_tensor(d["bmu"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030])
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--save-every", type=int, default=100_000)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--resume-lr", type=float, default=None, help="--resume: new learning rate (fine-tuning)")
    ap.add_argument("--init-actor", default=None, help="--resume: replace the actor weights with this actor .npz")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--grad-steps", type=int, default=1, help="gradient steps per vector step (= len(ports) env steps)")
    ap.add_argument("--learning-starts", type=int, default=20_000)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--crash-penalty", type=float, default=300.0)
    ap.add_argument("--episode-steps", type=int, default=1000)
    ap.add_argument("--overrides", default="{}", help="json of controller params (e.g. rl_off_m)")
    ap.add_argument("--mask", default=None, help="json [[lo, hi], ...]: stations where the residual acts")
    ap.add_argument("--line", default=None, help="racing line .npz (default: rl_env.SAFE_LINE)")
    ap.add_argument("--disturb", default=None, help='json, e.g. {"p": 0.5, "ticks": [2, 6], '
                    '"ranges": [[2620, 2807], [0, 520]], "noise": 0.002}: random hand-brake taps + action noise')
    ap.add_argument("--timebase", default=None, help="normal controller's time profile for --line "
                                                     "(rl_env.py timebase <race logs> --line ... --out ...)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sde", action="store_true", help="generalized state-dependent exploration (smoother)")
    ap.add_argument("--target-entropy", default="auto", help="SAC target entropy (auto = -action dim)")
    ap.add_argument("--log-std-init", type=float, default=-3.0, help="--sde: initial exploration log std")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.line = os.path.abspath(a.line) if a.line else None
    a.timebase = os.path.abspath(a.timebase) if a.timebase else None

    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    torch.set_num_threads(a.threads)
    os.makedirs(a.run, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.run, "args.json"), "w"), indent=1)
    kw = dict(crash_penalty=a.crash_penalty, episode_steps=a.episode_steps, overrides=json.loads(a.overrides),
              rl_mask=json.loads(a.mask) if a.mask else None, disturb=json.loads(a.disturb) if a.disturb else None)
    assert (a.line is None) == (a.timebase is None), "--line needs its own --timebase (and vice versa)"
    if a.line:
        kw.update(line_file=a.line, timebase=a.timebase)
    env = VecMonitor(SubprocVecEnv([make_env(p, a.run, kw) for p in a.ports], start_method="forkserver"))

    if a.resume:
        model = SAC.load(a.resume, env=env, device="cpu")
        model.set_random_seed(a.seed)   # a different --seed gives a different fine-tune from the same checkpoint
        if a.init_actor:
            load_actor(model, a.init_actor)
        rb = a.resume.replace(".zip", "_buffer.pkl")
        if os.path.exists(rb):
            model.load_replay_buffer(rb)
        else:                       # empty buffer: collect --learning-starts fresh steps before any update
            model.learning_starts = model.num_timesteps + a.learning_starts
        if a.resume_lr:             # fine-tune with a new (e.g. 10x lower) learning rate
            model.learning_rate = a.resume_lr
            model._setup_lr_schedule()
    else:
        model = SAC("MlpPolicy", env, learning_rate=a.lr, buffer_size=2_000_000, batch_size=a.batch,
                    gamma=a.gamma, tau=0.005, train_freq=1, gradient_steps=a.grad_steps,
                    learning_starts=a.learning_starts, ent_coef="auto",
                    target_entropy=a.target_entropy if a.target_entropy == "auto" else float(a.target_entropy),
                    use_sde=a.sde, use_sde_at_warmup=a.sde,
                    policy_kwargs=dict(net_arch=a.net, **(dict(log_std_init=a.log_std_init) if a.sde else {})),
                    seed=a.seed, device="cpu", verbose=0)
    model.set_logger(configure(a.run, ["csv"]))

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.laps, self.crashes, self.t0, self.next_save = [], 0, time.time(), None

        def _on_training_start(self):
            self.next_save = (self.num_timesteps // a.save_every + 1) * a.save_every

        def _on_step(self):
            for info in self.locals["infos"]:
                if "lap_time" in info:
                    self.laps.append(info["lap_time"])
                    self.logger.record_mean("race/lap_time", info["lap_time"])
                if "crash" in info:
                    self.crashes += 1
                    self.logger.record("race/crashes", self.crashes)
            if self.num_timesteps >= self.next_save:
                n = self.next_save
                self.model.save(os.path.join(a.run, f"ckpt_{n}.zip"))
                try:
                    export_actor(self.model, os.path.join(a.run, f"actor_{n}.npz"))
                except Exception as e:                  # noqa: BLE001  never lose the training run over an export
                    print(f"export failed at {n}: {e!r}", flush=True)
                if n % (5 * a.save_every) == 0:
                    self.model.save_replay_buffer(os.path.join(a.run, f"ckpt_{n}_buffer.pkl"))
                last = self.laps[-20:]
                print(f"{time.strftime('%H:%M:%S')} steps {n} ({(time.time() - self.t0) / 3600:.2f} h) "
                      f"laps {len(self.laps)} last-20 mean {np.mean(last) if last else float('nan'):.3f} "
                      f"min {min(last) if last else float('nan'):.3f} crashes {self.crashes}", flush=True)
                self.next_save += a.save_every
            return True

    model.learn(total_timesteps=a.steps, callback=Progress(), reset_num_timesteps=not a.resume,
                log_interval=4)
    model.save(os.path.join(a.run, "final.zip"))
    export_actor(model, os.path.join(a.run, "actor_final.npz"))
    env.close()


if __name__ == "__main__":
    main()
