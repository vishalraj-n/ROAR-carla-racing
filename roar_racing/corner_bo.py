"""Per-section Bayesian optimisation of the racing line and corner speeds, judged in the simulator.

Every race perturbs ALL track sections at once (lateral line bumps + per-corner grip scales); each section
has its own Optuna study whose objective is only that section's measured time (mean over the complete
traversals in the race). Sections barely interact (each one runs from 60 stations before its first corner
to 60 stations before the next section's first corner, so it includes the exit straight), so one race gives
a data point to every study.

    python roar_racing/corner_bo.py --study bo1 --trials 200 --ports 2000 2010 2020 2030
    python roar_racing/corner_bo.py --study bo1 --report            # best params per section
    python roar_racing/corner_bo.py --study bo1 --build out.npz     # assemble best-per-section line
"""
import argparse
import json
import os
import subprocess
import sys
import threading

import numpy as np
import optuna

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import racing_line as rl  # noqa: E402
from retime import retime  # noqa: E402

COMP = os.path.join(ROOT, "ROAR_Competition", "competition_code_fast")
LINES = os.path.join(ROOT, "runs", "lines")
PY = sys.executable
LEAD = 60                      # section starts this many stations before its first corner
GROUPS = [[3], [4], [5], [6], [7, 8], [9, 0, 1, 2]]   # corner regions per section; the hairpin (9) shares its
# section with the main straight and its kinks (0-2), where its exit speed pays off
LAT_MAX = 0.6                  # m, lateral bump amplitude bound
CS_RANGE = 0.04                # +- fraction on each corner's grip scale
ELL_RANGE = (0.85, 1.15)         # per-section multiplier on the controller's ellipse_alat (None = off)
BRK_RANGE = 0.10               # +- fraction braking decel on each corner's approach (0 = off)
STEER_RANGE = None             # e.g. ((0.85, 1.15), (0.8, 1.25)): per-section LQR feedforward / feedback scales
KINK_ZONE = (40, 320)          # stations where per-section array params stay neutral
RES_RANGE = None               # e.g. (0.05, 0.02, 0.2): +- bounds of the learned steering residual weights
ONLY = None                    # restrict the search to params with these prefixes (others fixed at neutral)
BK_RANGE = None                # e.g. (0.5, 1.5): per-section multiplier on the slip countersteer gain beta_k
CAPK_RANGE = None              # e.g. (0.85, 1.2): per-corner entry/exit cap-scale knots ce{r}/cx{r}
CAPX_RANGE = None              # e.g. (0.8, 1.25): per-corner entry/exit cap-exponent knots ee{r}/ex{r}
XP_RANGE = None                # e.g. (0.75, 1.25): per-section multiplier on the throttle-cap exponent
HB_RANGE = None                # e.g. (1.0, 1.3): hand-brake braking boost on each corner's straight approach
SLACK = 0.15                   # bumps may use this much of the safety margin ...
FLOOR = 1.20                   # ... but never get closer than this to a fence (car centre; contact ~1.08)
KINKS = {0, 1, 2}              # main-straight kinks: flat out, not tuned
SHIFT_MAX = 2.0                # stations (~2 m each) of apex shift
MIN_RADIUS = 15                # stations (~30 m)
PENALTY = 3.0                  # s added to the crashing section's baseline time


def baseline_spec():
    prov = json.load(open(os.path.join(COMP, "provenance.json")))
    if "cfg" in prov:
        spec = prov["cfg"]["retime"]
        vp, src = dict(spec["vp"]), spec["src"]
    else:                                     # exported corner_bo entry: "line" starts with the line path
        vp, src = dict(prov["retime_vp"]), prov["line"].split()[0]
    vp["regions_src"] = os.path.join(LINES, os.path.basename(vp["regions_src"]))
    src = os.path.join(LINES, os.path.basename(src))
    return src, vp


class Track:
    def __init__(self, src=None, vp=None, margins=os.path.join(ROOT, "runs", "margins_135_190_b.npz")):
        if src is None or vp is None:
            s0, v0 = baseline_spec()
            src, vp = src or s0, vp or v0
        self.src, self.vp = src, vp
        self.base = dict(np.load(self.src, allow_pickle=True))
        self.N = len(self.base["alpha"])
        k0, _ = rl.curvature_closed(np.load(self.vp["regions_src"])["line"])
        self.regions = rl.corner_regions(k0)
        m = np.load(margins)
        a = self.base["alpha"]
        lo = self.base["fence_right"] + np.maximum(m["margin_right"] - SLACK, FLOOR)
        hi = self.base["fence_left"] - np.maximum(m["margin_left"] - SLACK, FLOOR)
        self.lo, self.hi = np.minimum(lo, a), np.maximum(hi, a)
        starts = [(self.regions[g[0]][0] - LEAD) % self.N for g in GROUPS]
        self.bounds = starts                       # section g = [starts[g], starts[g+1])
        self.st = np.arange(self.N)

    def _span(self, a, b):
        return (b - a) % self.N

    def bump(self, center, radius, amp):
        d = np.abs((self.st - center + self.N / 2) % self.N - self.N / 2)
        w = np.where(d < radius, 0.5 * (1 + np.cos(np.pi * d / max(radius, 1))), 0.0)
        return amp * w

    def bump_specs(self, g):
        """[(name, center, radius)] for section g; bumps stay inside the section."""
        gs, ge = self.bounds[g], self.bounds[(g + 1) % len(GROUPS)]
        regs = [self.regions[r] for r in GROUPS[g]]
        out = []
        a0 = regs[0][0]
        rin = min(30, self._span(gs, a0) // 2)
        out.append((f"g{g}_in", (a0 - rin) % self.N, rin))
        for j, (r, (a, b)) in enumerate(zip(GROUPS[g], regs)):
            L = self._span(a, b)
            if j == 0 and len(regs) > 1:          # exit of the section's main corner (e.g. hairpin)
                r1 = min(30, self._span(b, regs[1][0]) // 2)
                out.append((f"g{g}_exit{r}", (b + r1) % self.N, r1))
        b1 = regs[-1][1]
        rout = min(30, self._span(b1, ge) // 2)
        out.append((f"g{g}_out", (b1 + rout) % self.N, rout))
        return [o for o in out if o[2] >= MIN_RADIUS]   # short bumps = curvature spikes

    def params_space(self, g):
        sp = self._params_space(g)
        if ONLY:
            sp = {k: v for k, v in sp.items() if k.startswith(ONLY)}
        return sp

    def _params_space(self, g):
        sp = {name: (-LAT_MAX, LAT_MAX) for name, _, _ in self.bump_specs(g)}
        for r in GROUPS[g]:
            if r in KINKS:
                continue
            sp[f"shift{r}"] = (-SHIFT_MAX, SHIFT_MAX)
            sp[f"cs{r}"] = (1 - CS_RANGE, 1 + CS_RANGE)
            if BRK_RANGE:
                sp[f"brk{r}"] = (1 - BRK_RANGE, 1 + BRK_RANGE)
            if HB_RANGE:
                sp[f"hb{r}"] = HB_RANGE
            if CAPK_RANGE:
                sp[f"ce{r}"] = CAPK_RANGE
                sp[f"cx{r}"] = CAPK_RANGE
            if CAPX_RANGE:
                sp[f"ee{r}"] = CAPX_RANGE
                sp[f"ex{r}"] = CAPX_RANGE
        if ELL_RANGE:
            sp[f"ell{g}"] = ELL_RANGE
        if XP_RANGE:
            sp[f"xp{g}"] = XP_RANGE
        if BK_RANGE:
            sp[f"bk{g}"] = BK_RANGE
        if RES_RANGE:
            sp[f"wr{g}"] = (-RES_RANGE[0], RES_RANGE[0])
            sp[f"we{g}"] = (-RES_RANGE[1], RES_RANGE[1])
            sp[f"wh{g}"] = (-RES_RANGE[2], RES_RANGE[2])
        if STEER_RANGE:
            sp[f"ff{g}"] = STEER_RANGE[0]
            sp[f"fb{g}"] = STEER_RANGE[1]
        return sp

    def ell_array(self, params, prefix="ell"):
        """Per-station multiplier from per-section params {prefix}{g} (e.g. ell0..ell5), 40-station ramps."""
        G = len(GROUPS)
        if not any(f"{prefix}{g}" in params for g in range(G)):
            return None
        vals = np.array([params.get(f"{prefix}{g}", 1.0) for g in range(G)])
        # piecewise constant per section, then a circular moving average for 40-station ramps
        sec = np.zeros(self.N, dtype=int)
        for g in range(G):
            s, e = self.bounds[g], self.bounds[(g + 1) % G]
            sec[(np.arange((e - s) % self.N) + s) % self.N] = g
        raw = vals[sec]
        if KINK_ZONE:                     # main-straight kinks keep their base arrays (boosts there crashed)
            z0, z1 = KINK_ZONE
            raw[z0:z1] = 1.0
        k = np.ones(41) / 41
        return np.convolve(np.r_[raw[-20:], raw, raw[:20]], k, mode="same")[20:-20]

    def corner_knots(self, params, pe, px, pad=30):
        """Per-station multiplier from per-corner entry ({pe}{r}: [a-pad, mid)) and exit ({px}{r}: [mid, b+pad])
        knots, 21-station ramps; None when no such params."""
        if not any(f"{p_}{r}" in params for r in range(len(self.regions)) for p_ in (pe, px)):
            return None
        raw = np.ones(self.N)
        for r, (a, b) in enumerate(self.regions):
            if r in KINKS:
                continue
            ve, vx = params.get(f"{pe}{r}", 1.0), params.get(f"{px}{r}", 1.0)
            if ve == 1.0 and vx == 1.0:
                continue
            L = self._span(a, b)
            for j in range(-pad, L // 2):
                raw[(a + j) % self.N] = ve
            for j in range(L // 2, L + pad):
                raw[(a + j) % self.N] = vx
        k = np.ones(21) / 21
        return np.convolve(np.r_[raw[-10:], raw, raw[:10]], k, mode="same")[10:-10]

    def warp(self, alpha, params):
        """Slide each corner's line shape along the track by shift{r} stations (late/early apex)."""
        D = np.zeros(self.N)
        for r, (a, b) in enumerate(self.regions):
            sh = params.get(f"shift{r}", 0.0)
            if sh:
                L = self._span(a, b)
                D += self.bump((a + L // 2) % self.N, L // 2 + 40, sh)
        if not D.any():
            return alpha
        x = self.st - D
        return np.interp(x, np.r_[self.st, self.N], np.r_[alpha, alpha[0]], period=self.N)

    def vp_for(self, params):
        """Retime settings for params (corner speed / brake / hand-brake multipliers folded in)."""
        vp = dict(self.vp)
        vp["corner_scales"] = [s * params.get(f"cs{r}", 1.0) for r, s in enumerate(vp["corner_scales"])]
        brk = dict(vp.get("corner_brakes", {}))          # multiply what earlier rounds folded in
        for r in range(len(self.regions)):
            if f"brk{r}" in params:
                brk[str(r)] = float(brk.get(str(r), 1.0)) * params[f"brk{r}"]
        if brk:
            vp["corner_brakes"] = brk
        hbb = dict(vp.get("hb_boost", {}))
        for r in range(len(self.regions)):
            if f"hb{r}" in params:
                hbb[str(r)] = float(hbb.get(str(r), 1.0)) * params[f"hb{r}"]
        if hbb:
            vp["hb_boost"] = hbb
        return vp

    def build(self, params, out):
        """params: flat dict over all sections (missing -> neutral). Writes a retimed line file."""
        base = self.base["alpha"]
        a0 = self.warp(base, params)
        if a0 is not base:          # clip, then smooth the change so clipping leaves no kinks
            dw = np.clip(a0, self.lo, self.hi) - base
            k = np.exp(-0.5 * (np.arange(-15, 16) / 5.0) ** 2)
            k /= k.sum()
            dw = np.convolve(np.r_[dw[-15:], dw, dw[:15]], k, mode="same")[15:-15]
            a0 = np.clip(base + dw, self.lo, self.hi)
        delta = np.zeros(self.N)
        for g in range(len(GROUPS)):
            for name, c, rad in self.bump_specs(g):
                amp = params.get(name, 0.0)
                if amp == 0.0 or rad < 1:
                    continue
                w = self.bump(c, rad, 1.0)
                m = w > 1e-3
                room = (self.hi - a0 - np.maximum(delta, 0)) if amp > 0 else (a0 - self.lo + np.minimum(delta, 0))
                amax = max(0.0, float(np.min(room[m] / w[m])))       # shrink the whole bump instead of clipping it
                delta += np.sign(amp) * min(abs(amp), amax) * w
        for c, rad, amp in params.get("_bumps", []):      # hand-placed extra bumps [station, radius, metres]
            delta += self.bump(c, rad, amp)
        alpha = np.clip(a0 + delta, self.lo, self.hi)
        d = dict(self.base)
        d["alpha"] = alpha
        d["line"] = d["center"] + alpha[:, None] * d["normals"]
        vp = self.vp_for(params)
        ea = self.ell_array(params)
        if ea is not None:                               # multiply the base line's scale, if any
            d["ell_scale"] = ea * self.base.get("ell_scale", 1.0)
        for pre, key in (("wr", "w_r"), ("we", "w_e1"), ("wh", "w_e2")):   # learned steering residual (additive)
            if any(f"{pre}{g}" in params for g in range(len(GROUPS))):
                arr = self.ell_array({f"{pre}{g}": 1.0 + params.get(f"{pre}{g}", 0.0) for g in range(len(GROUPS))},
                                     pre) - 1.0
                d[key] = arr + self.base.get(key, 0.0)
        for pre, key in (("ff", "ff_scale"), ("fb", "fb_scale"), ("bk", "bk_scale")):     # per-section steering ff / fb gains
            arr = self.ell_array(params, pre)
            if arr is not None:
                d[key] = arr * self.base.get(key, 1.0)
        if any(f"xp{g}" in params for g in range(len(GROUPS))):       # per-section cap exponent multiplier
            d["ell_exp"] = self.ell_array(params, "xp") * self.base.get("ell_exp", 2.0)
        ck = self.corner_knots(params, "ce", "cx")
        if ck is not None:
            d["ell_scale"] = ck * np.asarray(d.get("ell_scale", 1.0))
        ck = self.corner_knots(params, "ee", "ex")
        if ck is not None:
            d["ell_exp"] = ck * np.asarray(d.get("ell_exp", 2.0))
        for key, s0, s1, mul in params.get("_arr_mul", []):   # [array, start, end, factor] (stations, wraps)
            if key in d:
                d[key] = np.array(d[key], dtype=float)
                d[key][(np.arange((s1 - s0) % self.N) + s0) % self.N] *= mul
        geo = out.replace(".npz", ".geo.npz")
        np.savez(geo, **d)
        retime(geo, out, vp)
        os.remove(geo)
        return out

    def section_times(self, log, crashed=False):
        """{g: mean time of complete traversals}; lap-1 traversals only for sections after the launch."""
        a = np.load(log)
        d, c = a["data"], list(a["cols"])
        idx = d[:, c.index("idx")].astype(int)
        lap = np.cumsum(np.r_[0, np.diff(idx) < -self.N // 2])
        u = idx + self.N * lap
        u = np.maximum.accumulate(u)
        t = np.arange(len(u)) * 0.05
        res = {}
        G = len(GROUPS)
        for g in range(G):
            s, e = self.bounds[g], self.bounds[(g + 1) % G]
            if e < s:
                e += self.N
            times = []
            for k in range(0, 4):
                us, ue = s + k * self.N, e + k * self.N
                if us < 700:                            # skip traversals affected by the standing start
                    continue
                if u[-1] < ue or u[0] > us:
                    continue
                i0, i1 = np.searchsorted(u, us), np.searchsorted(u, ue)
                times.append(t[i1] - t[i0])
            if times:
                res[g] = float(np.mean(times))
        crash_g = None
        col = d[:, c.index("collision")] if "collision" in c else np.zeros(len(u))
        if crashed or np.any(col > 100):
            ui = (u[np.argmax(col > 100)] if np.any(col > 100) else u[-1]) % self.N
            for g in range(G):
                s, e = self.bounds[g], self.bounds[(g + 1) % G]
                if (ui - s) % self.N < (e - s) % self.N:
                    crash_g = g
        return res, crash_g


def neutral(k, lo, hi):
    """The no-change value of a parameter (clipped into its range)."""
    v = 1.0 if k.startswith(("cs", "brk", "ell", "hb", "ff", "fb", "xp", "bk", "ce", "cx", "ee", "ex")) else 0.0
    return float(min(max(v, lo), hi))


def run_race(line_file, port, log, extra=None):
    ov = {"_line": line_file}
    ov.update(extra or {})
    pf = log.replace(".npz", ".json")
    json.dump(ov, open(pf, "w"))
    p = subprocess.run([PY, os.path.join(HERE, "evaluate.py"), "--port", str(port), "--params", pf, "--log", log,
                        "--max-seconds", "600", "--abort-on-respawn"], capture_output=True, text=True, timeout=900)
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT"):
            return json.loads(ln[len("RESULT "):])
    return {"error": (p.stderr or p.stdout)[-400:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--ports", type=int, nargs="+", default=[2000, 2010, 2020, 2030])
    ap.add_argument("--groups", type=int, nargs="+", default=list(range(len(GROUPS))))
    ap.add_argument("--src", default=None, help="geometry line (default: submission provenance src)")
    ap.add_argument("--vp", default=None, help="json file with retime vp (default: submission provenance)")
    ap.add_argument("--extra", default=None, help="json of controller overrides applied in every race")
    ap.add_argument("--sampler", default="tpe", choices=["tpe", "cma"])
    ap.add_argument("--sigma", type=float, default=0.2, help="cma: initial step (fraction of each range)")
    ap.add_argument("--steer", type=float, nargs=4, default=None, help="ff lo hi fb lo hi: per-section steering")
    ap.add_argument("--res", type=float, nargs=3, default=None, help="learned steering residual bounds wr we wh")
    ap.add_argument("--only", nargs="+", default=None, help="search only params with these prefixes")
    ap.add_argument("--bk", type=float, nargs=2, default=None, help="enable bk{g} (beta_k multiplier) range")
    ap.add_argument("--xp", type=float, nargs=2, default=None, help="enable xp{g} (cap exponent) in this range")
    ap.add_argument("--micro", action="store_true", help="tiny random action noise in every race (chaos)")
    ap.add_argument("--noise-level", type=float, nargs=2, default=[0.002, 0.002], help="--micro steer/throttle std")
    ap.add_argument("--hb", type=float, nargs=2, default=None, help="enable hb{r} params in this range")
    ap.add_argument("--cs-range", type=float, default=None, help="+- fraction for cs{r} (default CS_RANGE)")
    ap.add_argument("--brk-range", type=float, default=None, help="+- fraction for brk{r} (default BRK_RANGE)")
    ap.add_argument("--capk", type=float, nargs=2, default=None, help="enable ce{r}/cx{r} cap-scale knots")
    ap.add_argument("--capx", type=float, nargs=2, default=None, help="enable ee{r}/ex{r} cap-exponent knots")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--build", default=None)
    ap.add_argument("--top", type=int, default=5, help="--build: average the params of the top-k trials")
    ap.add_argument("--last", type=int, default=0, help="--build: average the params of the last k trials instead")
    a = ap.parse_args()

    global HB_RANGE, STEER_RANGE, XP_RANGE, BK_RANGE, RES_RANGE, ONLY, CAPK_RANGE, CAPX_RANGE, CS_RANGE, BRK_RANGE
    if a.cs_range is not None:
        CS_RANGE = a.cs_range
    if a.brk_range is not None:
        BRK_RANGE = a.brk_range
    if a.capk:
        CAPK_RANGE = tuple(a.capk)
    if a.capx:
        CAPX_RANGE = tuple(a.capx)
    if a.res:
        RES_RANGE = tuple(a.res)
    if a.only:
        ONLY = tuple(a.only)
    if a.bk:
        BK_RANGE = tuple(a.bk)
    if a.xp:
        XP_RANGE = tuple(a.xp)
    if a.hb:
        HB_RANGE = tuple(a.hb)
    if a.steer:
        STEER_RANGE = ((a.steer[0], a.steer[1]), (a.steer[2], a.steer[3]))
    tr = Track(a.src, json.load(open(a.vp)) if a.vp else None)
    extra = json.loads(a.extra) if a.extra else None
    storage = f"sqlite:///{os.path.join(ROOT, 'runs', 'optuna_bo.db')}"
    studies = {}
    for g in a.groups:
        sp_g = tr.params_space(g)
        if a.sampler == "cma":     # local refinement around the incumbent (neutral params)
            x0 = {k: neutral(k, lo, hi) for k, (lo, hi) in sp_g.items()}
            sampler = optuna.samplers.CmaEsSampler(x0=x0, sigma0=a.sigma, seed=g, n_startup_trials=0,
                                                   warn_independent_sampling=False)
        else:
            sampler = optuna.samplers.TPESampler(multivariate=True, constant_liar=True, n_startup_trials=12,
                                                 seed=g)
        studies[g] = optuna.create_study(
            study_name=f"{a.study}_g{g}", storage=storage, direction="minimize", load_if_exists=True,
            sampler=sampler)
    space = {g: tr.params_space(g) for g in a.groups}

    if a.report or a.build:
        best = {}
        for g, st in studies.items():
            done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not done:
                continue
            base = [t.value for t in done if all(abs(t.params[k] - (1.0 if k.startswith(("cs", "brk", "ell", "hb", "ff", "fb", "xp", "bk")) else 0.0)) < 1e-9
                                                 for k in t.params)]
            if a.last:     # CMA search centre ~ mean of the last trials (not selected by noise)
                lastk = sorted(done, key=lambda t: t.number)[-a.last:]
            done.sort(key=lambda t: t.value)
            top = lastk if a.last else done[:a.top]
            mean_p = {k: float(np.mean([t.params[k] for t in top])) for k in top[0].params}
            best.update(mean_p)
            b0 = np.mean(base) if base else float("nan")
            print(f"section {g}: n={len(done)} baseline {b0:.3f}  best {top[0].value:.3f}  "
                  f"top{len(top)} mean {np.mean([t.value for t in top]):.3f}  "
                  + " ".join(f"{k}={v:+.3f}" for k, v in mean_p.items()))
        if a.build:
            tr.build(best, a.build)
            json.dump(best, open(a.build.replace(".npz", ".params.json"), "w"), indent=1)
            json.dump(tr.vp_for(best), open(a.build.replace(".npz", ".vp.json"), "w"), indent=1)   # for --vp
            print("built", a.build)
        return

    for g, st in studies.items():
        if not st.trials:
            st.enqueue_trial({k: neutral(k, *space[g][k]) for k in space[g]})
    out_dir = os.path.join(ROOT, "runs", "sweeps", a.study)
    os.makedirs(out_dir, exist_ok=True)
    lock = threading.Lock()
    counter = [0]
    results = open(os.path.join(out_dir, "results.jsonl"), "a")

    def worker(port):
        while True:
            with lock:
                if counter[0] >= a.trials:
                    return
                n = counter[0]
                counter[0] += 1
                trials = {g: st.ask() for g, st in studies.items()}
                params = {}
                for g, t in trials.items():
                    for k, (lo, hi) in space[g].items():
                        params[k] = t.suggest_float(k, lo, hi)
            tag = f"{a.study}_{port}_{n}"
            lf = os.path.join(out_dir, f"{tag}.line.npz")
            log = os.path.join(out_dir, f"{tag}.npz")
            try:
                tr.build(params, lf)
                ex = dict(extra or {})
                if a.micro:
                    ex["_noise"] = {"seed": 10000 + n, "steer": a.noise_level[0], "throttle": a.noise_level[1]}
                res = run_race(lf, port, log, ex)
                sec, crash_g = (tr.section_times(log, crashed=bool(res.get("respawns"))) if os.path.exists(log)
                                else ({}, None))
            except Exception as e:  # noqa: BLE001
                res, sec, crash_g = {"error": repr(e)}, {}, None
            with lock:
                for g, t in trials.items():
                    if g == crash_g:
                        studies[g].tell(t, sec.get(g, 999.0) + PENALTY if g in sec else 999.0)
                    elif g in sec:
                        studies[g].tell(t, sec[g])
                    else:
                        studies[g].tell(t, state=optuna.trial.TrialState.FAIL)
                rec = dict(n=n, port=port, res=res, sec=sec, crash_g=crash_g, params=params)
                results.write(json.dumps(rec) + "\n")
                results.flush()
                print(f"[{n}] {port} t={res.get('elapsed')} resp={res.get('respawns')} clear={res.get('min_clear')} "
                      f"crash_g={crash_g} " + " ".join(f"{g}:{v:.2f}" for g, v in sorted(sec.items())), flush=True)
            if os.path.exists(lf):
                os.remove(lf)

    ts = [threading.Thread(target=worker, args=(p,)) for p in a.ports]
    [t.start() for t in ts]
    [t.join() for t in ts]


if __name__ == "__main__":
    main()
