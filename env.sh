# source this: sets up the ROAR racing python env (isolated from ROS2 PYTHONPATH)
unset PYTHONPATH
export PYTHONNOUSERSITE=1
_ROAR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_ROAR_ROOT/.venv/bin/activate"
export CARLA_ROOT="$_ROAR_ROOT/carla"
