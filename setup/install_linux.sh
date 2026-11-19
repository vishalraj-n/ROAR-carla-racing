#!/usr/bin/env bash
# One-command setup for this repo on Linux (tested on Ubuntu 22.04, x86_64).
#
#   ./setup/install_linux.sh            # everything: system packages, Python env, Monza sim, Wine, test race
#   ./setup/install_linux.sh --no-apt   # skip apt (no sudo); wine, xvfb, unzip and curl must already be installed
#   ./setup/install_linux.sh --no-test  # skip the final test race
#   ./setup/install_linux.sh --monza-zip ~/Downloads/Monza_V1.1.zip   # use an already downloaded sim zip
#
# Safe to re-run: every step that is already done is skipped.
#
# What it sets up (all inside the repo folder, nothing else is touched except apt packages and ~/.local/bin/uv):
#   1. apt: wine (runs the Windows-only Monza build), xvfb (virtual screen for headless runs), unzip, curl
#   2. the ROAR_PY git submodule
#   3. uv (Python package manager) and .venv with Python 3.8 + pinned packages (requirements.txt) + ROAR_PY
#   4. carla/Monza: the official Monza v1.1 CARLA 0.9.12 build (1.85 GB download, ~5 GB unzipped)
#   5. tools/wineprefix: the Wine prefix the simulator runs in
#   6. a test: starts one simulator and drives the current submission for 3 laps (prints the race time)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DO_APT=1; DO_TEST=1; MONZA_ZIP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-apt) DO_APT=0 ;;
    --no-test) DO_TEST=0 ;;
    --monza-zip) MONZA_ZIP="$(realpath "$2")"; shift ;;
    -h|--help) sed -n 2,20p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done

MONZA_ID="1yb70hklLUsWAsQzeJ86_M6Bos2u2qbfH"           # official link from roar.gitbook.io (Monza_V1.1.zip)
MONZA_URL="https://drive.usercontent.google.com/download?id=${MONZA_ID}&export=download&confirm=t"
MONZA_SIZE=1853790394
MONZA_EXE="$ROOT/carla/Monza/CarlaUE4/Binaries/Win64/CarlaUE4.exe"

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m %s\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*"; exit 1; }

[ "$(uname -m)" = "x86_64" ] || die "needs an x86_64 machine (found $(uname -m))"

# ---------------------------------------------------------------- 1. system packages
say "1/6 system packages (wine, xvfb, unzip, curl)"
need_apt=0
for c in wine xvfb-run unzip curl git; do command -v "$c" >/dev/null || need_apt=1; done
if [ $need_apt = 0 ]; then
  ok "already installed ($(wine --version))"
elif [ $DO_APT = 1 ]; then
  command -v apt-get >/dev/null || die "not a Debian/Ubuntu system: install wine, xvfb, unzip, curl, git with your package manager, then re-run with --no-apt"
  sudo dpkg --add-architecture i386
  sudo apt-get update
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y wine wine64 xvfb unzip curl git ca-certificates
  ok "$(wine --version)"
else
  for c in wine xvfb-run unzip curl git; do command -v "$c" >/dev/null || echo "    missing: $c"; done
  die "install the missing packages (or re-run without --no-apt)"
fi

# ---------------------------------------------------------------- 2. submodule
say "2/6 ROAR_PY submodule"
if [ -f ROAR_PY/roar_py_carla/setup.py ]; then ok "present"
else git submodule update --init --recursive; ok "fetched"; fi

# ---------------------------------------------------------------- 3. python env
say "3/6 Python 3.8 environment (.venv)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
[ -x .venv/bin/python ] || uv venv --python 3.8 .venv
# isolate from e.g. a ROS PYTHONPATH (same as env.sh)
env -u PYTHONPATH PYTHONNOUSERSITE=1 uv pip install --python .venv/bin/python -q \
  -r requirements.txt -e ROAR_PY/roar_py_core -e ROAR_PY/roar_py_carla
env -u PYTHONPATH PYTHONNOUSERSITE=1 .venv/bin/python -c \
  "import carla, casadi, optuna, roar_py_carla, roar_py_interface; print('    ok python', __import__('sys').version.split()[0])"

# ---------------------------------------------------------------- 4. Monza simulator
say "4/6 Monza v1.1 simulator (carla/Monza)"
if [ -f "$MONZA_EXE" ]; then
  ok "present"
else
  mkdir -p downloads carla
  if [ -z "$MONZA_ZIP" ]; then
    MONZA_ZIP="$ROOT/downloads/Monza_V1.1.zip"
    have=$(stat -c %s "$MONZA_ZIP" 2>/dev/null || echo 0)
    if [ "$have" != "$MONZA_SIZE" ]; then
      echo "    downloading 1.85 GB from Google Drive (resumable: re-run the script if it stops) ..."
      curl -L --fail --retry 5 --progress-bar -C - -o "$MONZA_ZIP" "$MONZA_URL" || true
    fi
    have=$(stat -c %s "$MONZA_ZIP" 2>/dev/null || echo 0)
    if [ "$have" != "$MONZA_SIZE" ] || [ "$(head -c 2 "$MONZA_ZIP")" != "PK" ]; then
      echo "    direct download failed (got $have bytes); trying gdown ..."
      rm -f "$MONZA_ZIP"
      env -u PYTHONPATH uv pip install --python .venv/bin/python -q gdown
      .venv/bin/python -m gdown "$MONZA_ID" -O "$MONZA_ZIP" || true
      [ "$(head -c 2 "$MONZA_ZIP" 2>/dev/null)" = "PK" ] || die "could not download Monza. Download it in a browser:
    https://drive.google.com/file/d/${MONZA_ID}/view
  then re-run:  ./setup/install_linux.sh --monza-zip /path/to/Monza_V1.1.zip"
    fi
  fi
  echo "    unzipping (~5 GB) ..."
  unzip -q -o "$MONZA_ZIP" -d carla/
  [ -f "$MONZA_EXE" ] || die "unzip finished but $MONZA_EXE is missing (unexpected zip layout?)"
  [[ "$MONZA_ZIP" == "$ROOT/downloads/"* ]] && rm -f "$MONZA_ZIP" && rmdir downloads 2>/dev/null || true
  ok "installed"
fi

# ---------------------------------------------------------------- 5. wine prefix
say "5/6 Wine prefix (tools/wineprefix)"
if [ -f tools/wineprefix/system.reg ]; then
  ok "present"
else
  mkdir -p tools logs
  # mscoree/mshtml= : skip the Mono/Gecko install pop-ups (not needed by the simulator)
  run_x() { if [ -n "${DISPLAY:-}" ]; then "$@"; else xvfb-run -a "$@"; fi; }
  WINEPREFIX="$ROOT/tools/wineprefix" WINEDEBUG=-all WINEDLLOVERRIDES="mscoree,mshtml=" \
    run_x sh -c 'wineboot -i; wineserver -w' >/dev/null 2>&1 || true   # -w: wait until the registry is written
  [ -f tools/wineprefix/system.reg ] || die "wineboot failed to create tools/wineprefix"
  ok "created"
fi

# ---------------------------------------------------------------- 6. test race
if [ $DO_TEST = 0 ]; then say "6/6 test race skipped (--no-test)"; else
  say "6/6 test: start one simulator and race the current submission (takes ~1-2 min)"
  PORT=2000
  pgrep -f "CarlaUE4[.]exe.*-carla-rpc-port=$PORT " >/dev/null && die "a simulator is already running on port $PORT (scripts/sim_pool.sh stop)"
  mkdir -p logs
  nohup ./start_sim.sh $PORT > logs/sim_$PORT.log 2>&1 &
  trap 'pkill -f "CarlaUE4[.]exe.*-carla-rpc-port='$PORT' " || true' EXIT
  source env.sh
  ready=0
  for i in $(seq 1 60); do
    python -c "import carla; c=carla.Client('127.0.0.1',$PORT); c.set_timeout(5); c.get_world()" 2>/dev/null && { ready=1; break; }
    pgrep -f "CarlaUE4[.]exe" >/dev/null || break
    sleep 3
  done
  [ $ready = 1 ] || die "simulator did not start; see logs/sim_$PORT.log and carla/Monza/CarlaUE4/Saved/Logs/CarlaUE4.log"
  ok "simulator up on port $PORT"
  python roar_racing/evaluate.py --port $PORT --log runs/install_test.npz | tail -3
fi

say "done. Every new terminal:  source env.sh      then see README.md (Quick start)"
