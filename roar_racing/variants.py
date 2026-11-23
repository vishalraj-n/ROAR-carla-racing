"""Build corner_bo-style line variants and a batch file for batch_eval.py.

    python roar_racing/variants.py --src runs/lines/X.npz --vp runs/lines/X.vp.json --out runs/p315/b5.json \
        --variants '{"cs9_0.9": {"cs9": 0.9}, "base": {}}' [--extra '{"ellipse_exp": 4}']

Each variant is a flat corner_bo params dict (shift{r}, cs{r}, brk{r}, ell{g}, bump names); its line is
written next to the batch file and the batch entry gets "_line" plus the --extra controller overrides.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from corner_bo import Track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--vp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", required=True, help="json {tag: params} or @file.json")
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    var = json.load(open(a.variants[1:])) if a.variants.startswith("@") else json.loads(a.variants)
    extra = json.loads(a.extra)
    tr = Track(a.src, json.load(open(a.vp)))
    d = os.path.splitext(os.path.abspath(a.out))[0] + "_lines"
    os.makedirs(d, exist_ok=True)
    batch = []
    for tag, params in var.items():
        lf = os.path.join(d, f"{tag}.npz")
        tr.build(params, lf)
        json.dump(tr.vp_for(params), open(lf.replace(".npz", ".vp.json"), "w"), indent=1)
        e = {"_tag": tag, "_line": lf}
        e.update(extra)
        e.update(params.get("_ctrl", {}) if isinstance(params, dict) else {})
        batch.append(e)
    json.dump(batch, open(a.out, "w"), indent=1)
    print(f"{len(batch)} variants -> {a.out}")


if __name__ == "__main__":
    main()
