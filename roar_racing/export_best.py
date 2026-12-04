"""Export the best (or a given) Optuna trial into the competition submission folder.

    python roar_racing/export_best.py --study mt_v2 [--trial N] [--space mt]

Writes ROAR_Competition/competition_code_fast/{racing_line.npz, controller_params.json} and syncs
controller code. Afterwards verify with:  python roar_racing/evaluate.py
"""
import argparse
import json
import os
import shutil
import subprocess

import optuna

import sweep as sw
import tune

COMP = os.path.join(sw.ROOT, "ROAR_Competition", "competition_code_fast")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--trial", type=int, default=None)
    ap.add_argument("--space", default="mt", choices=["mt", "lqr"])
    ap.add_argument("--regions-src", default=None)
    a = ap.parse_args()
    if a.regions_src:
        tune.REGIONS_SRC[0] = os.path.abspath(a.regions_src)
    st = optuna.load_study(study_name=a.study, storage=f"sqlite:///{os.path.join(sw.ROOT, 'runs', 'optuna.db')}")
    tr = st.best_trial if a.trial is None else st.trials[a.trial]
    print(f"trial #{tr.number} value {tr.value}")
    if a.space == "mt":
        tune.LINES.append(tr.params["src"])
        tune.DAMP[0] = "lqr_q2" in tr.params
        tune.N_CS[0] = sum(1 for k in tr.params if k.startswith("cs"))
        cfg = tune.suggest_mt(optuna.trial.FixedTrial(tr.params))
        line = sw.retime_file(cfg["retime"])
    else:
        cfg = tune.suggest(optuna.trial.FixedTrial(tr.params))
        line = sw.line_file(cfg["line"])
    params = {k: v for k, v in cfg.items() if k not in ("line", "retime")}
    subprocess.run([os.path.join(sw.ROOT, "scripts", "sync_submission.sh")], check=True)
    shutil.copy(line, os.path.join(COMP, "racing_line.npz"))
    with open(os.path.join(COMP, "controller_params.json"), "w") as f:
        json.dump(params, f, indent=1)
    with open(os.path.join(COMP, "provenance.json"), "w") as f:
        json.dump({"study": a.study, "trial": tr.number, "value": tr.value, "params": tr.params, "cfg": cfg}, f, indent=1)
    print("exported line", line, "and params", params)


if __name__ == "__main__":
    main()
