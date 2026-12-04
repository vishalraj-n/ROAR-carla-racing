"""Build ROAR_Competition/competition_code_rl: the safe submission + a learned residual (numpy-only SAC actor).

    python roar_racing/make_rl_submission.py runs/rl/sac4/actor_300000.npz [--dst ROAR_Competition/competition_code_rl]

Starts from a fresh copy of competition_code_safe (same line and controller params), then
- racing_controller.py <- roar_racing/controller.py (identical except the opt-in RL hooks; neutral without a policy)
- rl_policy.npz        <- the actor; rl_policy.json <- the run's mask + source
- controller_params.json gains the run's rl_* overrides (rl_off_m, rl_v, rl_cap)
- submission.py initialize() loads the policy, the mask and the line's alpha / fence arrays (features)
Removing rl_policy.npz from the folder gives back the plain controller on that line.
The base is the folder whose racing_line.npz is the run's --line; for a line no folder uses (runs/lines/a_apex.npz)
it is competition_code_safe with racing_line.npz replaced (both folders share controller_params.json).
"""
import argparse
import json
import os
import shutil
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAFE = os.path.join(ROOT, "ROAR_Competition", "competition_code_safe")
FAST = os.path.join(ROOT, "ROAR_Competition", "competition_code_fast")

ANCHOR = """        vehicle_location = self.location_sensor.get_last_gym_observation()
        self.controller.localize(np.asarray(vehicle_location[:2]))
        self.last_info = None
"""
PATCH = """        # Learned residual (SAC actor exported to numpy, see roar_racing/rl_train.py): a small reference shift and
        # speed-scale correction on top of the controller, only inside rl_policy.json's station mask.
        # Without rl_policy.npz this folder drives exactly like competition_code_safe.
        _pol = os.path.join(_HERE, "rl_policy.npz")
        if os.path.exists(_pol):
            from racing_controller import NumpyPolicy, station_mask
            with open(os.path.join(_HERE, "rl_policy.json")) as f:
                _rl = json.load(f)
            self.controller.alpha = line["alpha"]
            self.controller.fence_l, self.controller.fence_r = line["fence_left"], line["fence_right"]
            self.controller.rl_policy = NumpyPolicy(_pol)
            if _rl.get("mask"):
                self.controller.rl_mask = station_mask(len(line["line"]), _rl["mask"])
        # reverse-braking zones (only in lines retimed with "rev"; inert unless controller_params has rev_brake 1)
        for _k in ("rev_floor", "rev_lock"):
            if _k in line.files:
                setattr(self.controller, _k, line[_k])
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actor")
    ap.add_argument("--dst", default=os.path.join(ROOT, "ROAR_Competition", "competition_code_rl"))
    ap.add_argument("--line", default=None, help="racing line for the folder (default: the run's --line); same "
                    "stations as the run's line, e.g. a bump_line.py variant outside the policy's mask")
    ap.add_argument("--set", default="{}", help='json of extra controller params, e.g. \'{"rl_fence_min": 1.5}\'')
    a = ap.parse_args()
    actor = os.path.abspath(a.actor)
    run = os.path.dirname(actor)
    args = json.load(open(os.path.join(run, "args.json")))
    over = json.loads(args.get("overrides") or "{}")
    over.update(json.loads(a.set))
    mask = json.loads(args["mask"]) if args.get("mask") else None
    # base folder = the submission whose racing_line.npz is the run's line (safe line unless --line was given)
    line = os.path.abspath(a.line) if a.line else (args.get("line") or os.path.join(ROOT, "runs", "lines", "safe_a4.npz"))
    line_bytes = open(line, "rb").read()
    bases = [d for d in (SAFE, FAST) if open(os.path.join(d, "racing_line.npz"), "rb").read() == line_bytes]
    swap = not bases                    # e.g. a_apex.npz: no folder races it, so take the safe folder + swap the line
    if swap:                            # (a line .npz is self-contained: path, fences, speed profile, gains)
        p_safe, p_fast = (json.load(open(os.path.join(d, "controller_params.json"))) for d in (SAFE, FAST))
        assert p_safe == p_fast, "safe / fast controller params differ: choose the base for this line by hand"
    base = bases[0] if bases else SAFE
    print("base folder", base, "(racing_line.npz swapped for " + os.path.relpath(line, ROOT) + ")" if swap else "")

    if os.path.exists(a.dst):
        shutil.rmtree(a.dst)
    shutil.copytree(base, a.dst, ignore=shutil.ignore_patterns("__pycache__"))
    if swap:
        shutil.copy(line, os.path.join(a.dst, "racing_line.npz"))
    for src, dst in (("controller.py", "racing_controller.py"), ("vehicle_model.py", "vehicle_model.py"),
                     ("lqr_lateral.py", "lqr_lateral.py")):
        shutil.copy(os.path.join(HERE, src), os.path.join(a.dst, dst))
    shutil.copy(actor, os.path.join(a.dst, "rl_policy.npz"))

    pf = os.path.join(a.dst, "controller_params.json")
    params = json.load(open(pf))
    params.update({k: v for k, v in over.items() if not k.startswith("_")})
    json.dump(params, open(pf, "w"), indent=1)
    rel = {k: (os.path.relpath(v, ROOT) if isinstance(v, str) and v.startswith(ROOT) else v) for k, v in args.items()}
    json.dump({"mask": mask, "source": os.path.relpath(actor, ROOT), "run_args": rel,
               "built": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(a.dst, "rl_policy.json"), "w"), indent=1)

    sf = os.path.join(a.dst, "submission.py")
    s = open(sf).read()
    assert s.count(ANCHOR) == 1, "submission.py initialize() changed: update ANCHOR"
    open(sf, "w").write(s.replace(ANCHOR, PATCH + ANCHOR))

    prov = os.path.join(a.dst, "provenance.json")
    p = json.load(open(prov)) if os.path.exists(prov) else {}
    what = f"{os.path.basename(base)} with racing_line.npz = {os.path.basename(line)}" if swap else os.path.basename(base)
    p = {"variant": f"RL version: {what} + learned residual (SAC actor, numpy only)",
         "rl_actor": os.path.relpath(actor, ROOT), "rl_overrides": over, "rl_mask": mask,
         "base": f"ROAR_Competition/{os.path.basename(base)} " + (
             f"(same controller params; racing_line.npz = {os.path.relpath(line, ROOT)})" if swap
             else "(same racing_line.npz and controller params)"),
         "base_provenance": p}
    json.dump(p, open(prov, "w"), indent=1)
    print("built", a.dst)


if __name__ == "__main__":
    main()
