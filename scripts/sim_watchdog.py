"""Restart crashed / hung simulators of the pool (the Wine build dies inside UE4 after ~1-2 h of racing).

    python scripts/sim_watchdog.py 2000 2010 2020 2030 &

Every 60 s each port gets a get_world() probe; a port whose server process is gone, or that fails three probes
in a row, is killed (scripts/stop_sim_port.sh) and restarted (start_sim.sh). Never starts extra ports.
"""
import os
import subprocess
import sys
import time

import carla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ports = [int(p) for p in sys.argv[1:]] or [2000, 2010, 2020, 2030]
fails = {p: 0 for p in ports}


def alive(port):
    r = subprocess.run(["pgrep", "-f", f"CarlaUE4[.]exe CarlaUE4 -carla-rpc-port={port} "], capture_output=True)
    return r.returncode == 0


def responds(port):
    try:
        c = carla.Client("127.0.0.1", port)
        c.set_timeout(45)
        c.get_world()
        return True
    except Exception:  # noqa: BLE001
        return False


def restart(port):
    print(time.strftime("%H:%M:%S"), "restarting sim", port, flush=True)
    subprocess.run([os.path.join(ROOT, "scripts", "stop_sim_port.sh"), str(port)])
    time.sleep(5)
    with open(os.path.join(ROOT, "logs", f"sim_{port}.log"), "w") as f:
        subprocess.Popen([os.path.join(ROOT, "start_sim.sh"), str(port)], stdout=f, stderr=subprocess.STDOUT,
                         start_new_session=True)
    for _ in range(120):
        time.sleep(5)
        if responds(port):
            print(time.strftime("%H:%M:%S"), "sim", port, "back up", flush=True)
            return
    print(time.strftime("%H:%M:%S"), "sim", port, "did not come back", flush=True)


while True:
    for p in ports:
        if not alive(p):
            fails[p] = 3
        elif responds(p):
            fails[p] = 0
        else:
            fails[p] += 1
        if fails[p] >= 3:
            restart(p)
            fails[p] = 0
    time.sleep(60)
