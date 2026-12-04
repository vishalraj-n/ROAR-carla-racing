"""Build ONE self-contained submission.py from a multi-file submission folder.

    python roar_racing/make_single_file.py [--src ROAR_Competition/competition_code_apex_rl]
                                           [--dst ROAR_Competition/competition_code]

The organisers take submission.py (plus the unmodified competition_runner.py / infrastructure.py), so the
final entry must not depend on any other file. The output folder gets:
  competition_runner.py, infrastructure.py   copied unchanged from --src (checked identical to the starter kit)
  submission.py                              --src/submission.py with
                                               - the controller modules inlined below the solution class
                                                 (vehicle_model.py, lqr_lateral.py, racing_controller.py, verbatim
                                                 except for their imports of each other),
                                               - racing_line.npz and rl_policy.npz embedded (zlib + base64, with
                                                 SHA-256 checks) and the two .json files embedded as text.
Behaviour is identical to --src: roar_racing/check_single_file.py replays a recorded race through both and
compares every control output exactly.
"""
import argparse
import ast
import base64
import hashlib
import os
import shutil
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["vehicle_model", "lqr_lateral", "racing_controller"]      # dependency order
BINARY = ["racing_line.npz", "rl_policy.npz"]
TEXT = ["controller_params.json", "rl_policy.json"]

# exact edits to submission.py (each must match exactly once): file loading -> embedded data
EDITS = [
    ("from racing_controller import RacingController, ControllerParams\n",
     "import base64\nimport hashlib\nimport io\nimport zlib\n"),
    ('        line = np.load(os.path.join(_HERE, "racing_line.npz"))\n',
     '        line = np.load(io.BytesIO(_embedded("racing_line.npz")))\n'),
    ('        params_file = os.path.join(_HERE, "controller_params.json")\n'
     '        if os.path.exists(params_file):\n'
     '            with open(params_file) as f:\n'
     '                for k, v in json.load(f).items():\n'
     '                    if hasattr(params, k):\n'
     '                        setattr(params, k, v)\n',
     '        for k, v in json.loads(_embedded("controller_params.json")).items():\n'
     '            if hasattr(params, k):\n'
     '                setattr(params, k, v)\n'),
    ('        # Without rl_policy.npz this folder drives exactly like competition_code_safe.\n'
     '        _pol = os.path.join(_HERE, "rl_policy.npz")\n'
     '        if os.path.exists(_pol):\n'
     '            from racing_controller import NumpyPolicy, station_mask\n'
     '            with open(os.path.join(_HERE, "rl_policy.json")) as f:\n'
     '                _rl = json.load(f)\n'
     '            self.controller.alpha = line["alpha"]\n'
     '            self.controller.fence_l, self.controller.fence_r = line["fence_left"], line["fence_right"]\n'
     '            self.controller.rl_policy = NumpyPolicy(_pol)\n'
     '            if _rl.get("mask"):\n'
     '                self.controller.rl_mask = station_mask(len(line["line"]), _rl["mask"])\n',
     '        _rl = json.loads(_embedded("rl_policy.json"))\n'
     '        self.controller.alpha = line["alpha"]\n'
     '        self.controller.fence_l, self.controller.fence_r = line["fence_left"], line["fence_right"]\n'
     '        self.controller.rl_policy = NumpyPolicy(io.BytesIO(_embedded("rl_policy.npz")))\n'
     '        if _rl.get("mask"):\n'
     '            self.controller.rl_mask = station_mask(len(line["line"]), _rl["mask"])\n'),
    ("_HERE = os.path.dirname(os.path.abspath(__file__))\n", ""),
    ("        # Precomputed min-curvature racing line + speed profile (see roar_racing/racing_line.py)\n",
     "        # Precomputed racing line + speed profile and controller parameters, embedded at the end of this file\n"),
]

BANNER = "# " + "=" * 110 + "\n"


def top_level_names(tree):
    """{name: kind} bound at module level; kind = 'def' or ('import', source)."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = "def"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out[n.id] = "def"
        elif isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = ("import", a.name)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                out[a.asname or a.name] = ("import", f"{node.module}.{a.name}")
    return out


def strip_local_imports(src, name):
    """Remove `from <local module> import ...` lines (inlined); keep `x as y` aliases as assignments."""
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    for node in sorted((n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module in MODULES),
                       key=lambda n: -n.lineno):
        indent = lines[node.lineno - 1][: len(lines[node.lineno - 1]) - len(lines[node.lineno - 1].lstrip())]
        alias = "".join(f"{indent}{a.asname} = {a.name}\n" for a in node.names if a.asname and a.asname != a.name)
        lines[node.lineno - 1: node.end_lineno] = [alias or f"{indent}# (inlined: from {node.module} import ...)\n"]
    return "".join(lines)


def embed_binary(name, raw):
    b64 = base64.encodebytes(zlib.compress(raw, 9)).decode()
    return (f'_EMBEDDED["{name}"] = ("{hashlib.sha256(raw).hexdigest()}", """\n{b64}""")\n')


def embed_text(name, text):
    if '"""' in text or "\\" in text:
        return f'_EMBEDDED_TEXT["{name}"] = {text!r}\n'
    return f'_EMBEDDED_TEXT["{name}"] = """{text}"""\n'


def build(src_dir, dst_dir):
    kit = os.path.join(ROOT, "ROAR_Competition", "competition_code_fast")
    for f in ("competition_runner.py", "infrastructure.py"):
        a, b = open(os.path.join(src_dir, f), "rb").read(), open(os.path.join(kit, f), "rb").read()
        assert a == b, f"{f} in {src_dir} differs from the starter kit copy"

    sub = open(os.path.join(src_dir, "submission.py")).read()
    for old, new in EDITS:
        assert sub.count(old) == 1, f"submission.py edit not found exactly once:\n{old}"
        sub = sub.replace(old, new)
    assert "racing_controller" not in sub.replace("racing_controller.py", ""), "leftover racing_controller import"

    parts = [("submission.py", sub)]
    body = []
    for m in MODULES:
        code = strip_local_imports(open(os.path.join(src_dir, m + ".py")).read(), m)
        parts.append((m + ".py", code))
        body.append(BANNER + f"# Inlined from {m}.py (verbatim apart from imports of the other inlined modules)\n"
                    + BANNER + code.rstrip() + "\n\n\n")

    # no name may be bound differently by two parts
    seen = {}
    for fname, code in parts:
        for n, kind in top_level_names(ast.parse(code)).items():
            if n in seen and (kind == "def" or seen[n][1] == "def" or seen[n][1] != kind):
                raise SystemExit(f"name clash: {n} bound in {seen[n][0]} and {fname}")
            seen.setdefault(n, (fname, kind))

    data = [BANNER, "# Embedded data. Built by roar_racing/make_single_file.py from the multi-file entry folder.\n",
            "#   racing_line.npz   precomputed racing line, speed profile and per-station controller arrays\n",
            "#   rl_policy.npz     learned residual (SAC actor weights, evaluated with numpy only)\n",
            "#   *.json            controller parameters and RL settings\n",
            "# Binary files are zlib-compressed + base64 and checked against their SHA-256 when loaded.\n", BANNER,
            "_EMBEDDED = {}\n_EMBEDDED_TEXT = {}\n\n\n",
            "def _embedded(name):\n"
            "    if name in _EMBEDDED_TEXT:\n"
            "        return _EMBEDDED_TEXT[name]\n"
            "    sha, b64 = _EMBEDDED[name]\n"
            "    raw = zlib.decompress(base64.b64decode(b64))\n"
            "    assert hashlib.sha256(raw).hexdigest() == sha, f\"embedded {name} is corrupted\"\n"
            "    return raw\n\n\n"]
    for f in TEXT:
        data.append(embed_text(f, open(os.path.join(src_dir, f)).read()))
    for f in BINARY:
        data.append(embed_binary(f, open(os.path.join(src_dir, f), "rb").read()))

    out = sub.rstrip() + "\n\n\n" + "".join(body) + "".join(data)
    ast.parse(out)
    os.makedirs(dst_dir, exist_ok=True)
    with open(os.path.join(dst_dir, "submission.py"), "w") as f:
        f.write(out)
    for f in ("competition_runner.py", "infrastructure.py"):
        shutil.copy2(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    print(f"wrote {os.path.join(dst_dir, 'submission.py')} ({len(out) / 1024:.0f} KB, {out.count(chr(10))} lines)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "ROAR_Competition", "competition_code_apex_rl"))
    ap.add_argument("--dst", default=os.path.join(ROOT, "ROAR_Competition", "competition_code"))
    a = ap.parse_args()
    build(a.src, a.dst)
