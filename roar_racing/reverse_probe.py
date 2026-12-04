"""Probe CARLA's response to reverse=1 while the car still moves forward (reverse braking), on the longest
straight, and how fast the automatic gearbox gives forward drive back afterwards.

    python roar_racing/reverse_probe.py --port 2030 [--out runs/reverse/probe.json]

Per test: speed and gear every 0.05 s tick. Tests:
  decel   from v0 in (70, 50, 30) m/s: hold one (reverse, throttle, brake) combination until < 5 m/s or 3 s
  recover from 60 m/s: reverse-brake for K ticks (or normal brake to the same speed), then reverse=0 and
          full throttle for 3 s (how long until the car accelerates again, and in which gear)
"""
import asyncio
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import carla  # noqa: E402
import roar_py_carla  # noqa: E402
from controller import RacingController, ControllerParams  # noqa: E402
from sysid import longest_straight  # noqa: E402


async def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 2000
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(
        os.path.dirname(HERE), "runs", "reverse", "probe.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    client = carla.Client("127.0.0.1", port)
    client.set_timeout(60.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    inst.clean_actors_not_registered()
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    r = np.load(os.path.join(HERE, "racing_line.npz"))
    line, kappa, ds, z = r["line"], r["kappa"], r["ds"], r["z"]
    i0, length = longest_straight(line, kappa, ds)
    hd = np.arctan2(*(line[(i0 + 1) % len(line)] - line[i0])[::-1])
    veh = world.spawn_vehicle("vehicle.tesla.model3", np.array([line[i0, 0], line[i0, 1], z[i0] + 0.5]),
                              np.array([0.0, 0.0, hd]), True)
    loc_s = veh.attach_location_in_world_sensor(); vel_s = veh.attach_velocimeter_sensor()
    rpy_s = veh.attach_roll_pitch_yaw_sensor()
    ctrl = RacingController(line, np.full(len(line), 200.0), kappa, ControllerParams())

    async def obs():
        await veh.receive_observation()
        return (np.asarray(loc_s.get_last_gym_observation()[:2]), float(rpy_s.get_last_gym_observation()[2]),
                float(np.linalg.norm(vel_s.get_last_gym_observation())))

    async def act(th, br, steer, rev=0):
        await veh.apply_action(dict(throttle=th, steer=steer, brake=br, hand_brake=0.0, reverse=rev))
        await world.step()

    def gear():
        return int(veh._base_actor.get_control().gear)

    async def reset_and_accelerate(v0):
        veh.set_transform(np.array([line[i0, 0], line[i0, 1], z[i0] + 0.5]), np.array([0, 0, hd]))
        veh.set_linear_3d_velocity(np.zeros(3)); veh.set_angular_velocity(np.zeros(3))
        ctrl.idx = None
        for _ in range(10):
            await world.step()
        first = True
        for _ in range(2000):
            p, yaw, v = await obs()
            _, st, _, _ = ctrl.step(p, yaw, v)
            if v >= v0:
                return
            await act(1.0, 0.0, st, rev=1 if first else 0)      # one-tick launch (same as the race controller)
            first = False

    async def hold(th, br, rev, ticks, stop_below=None):
        vs, gs = [], []
        for _ in range(ticks):
            p, yaw, v = await obs()
            _, st, _, _ = ctrl.step(p, yaw, v)
            vs.append(round(v, 3)); gs.append(gear())
            if stop_below is not None and v < stop_below:
                break
            await act(th, br, st, rev)
        return vs, gs

    res = {"decel": [], "recover": [], "pwm": []}

    async def launch_at(v0):
        """Teleport to the straight start already moving at v0, then 20 ticks at throttle 1 (wheels spin up)."""
        veh.set_transform(np.array([line[i0, 0], line[i0, 1], z[i0] + 0.3]), np.array([0, 0, hd]))
        veh.set_angular_velocity(np.zeros(3))
        veh.set_linear_3d_velocity(np.array([v0 * np.cos(hd), v0 * np.sin(hd), 0.0]))
        ctrl.idx = None
        for _ in range(20):
            p, yaw, v = await obs()
            _, st, _, _ = ctrl.step(p, yaw, v)
            await act(1.0, 0.0, st)

    if "--tail" in sys.argv:
        # reverse + brake for K ticks at speed, then a release pattern, then full throttle: how much speed is lost
        # AFTER the release (the locked/back-spinning wheels keep sliding) and for how long
        rows = []
        for v0 in (70.0, 60.0, 50.0, 40.0):
            for K in (3, 6, 10):
                for rel in ("unlock2", "throttle"):
                    await launch_at(v0)
                    vb, _ = await hold(0.0, 1.0, 1, K)
                    if rel == "unlock2":
                        v2, _ = await hold(0.0, 0.0, 0, 2)
                    else:
                        v2 = []
                    va, ga = await hold(1.0, 0.0, 0, 40)
                    vv = np.array(v2 + va)
                    acc = np.diff(vv) / 0.05
                    jpos = next((j for j, x in enumerate(acc) if x > 0.0), len(acc))
                    rows.append(dict(v0=v0, K=K, rel=rel, v_lock=vb, v_after=[round(float(x), 3) for x in vv]))
                    print(f"tail v0 {v0:.0f} K {K:2d} {rel:8s}: lock {vb[0]:.1f}->{vv[0]:.1f}, tail loss "
                          f"{vv[0] - vv[:jpos + 1].min():5.2f} m/s over {jpos} ticks, gears {ga[:6]}", flush=True)
        json.dump(rows, open(out.replace(".json", "_tail.json"), "w"))
        veh.close(); inst.clean_actors_not_registered()
        return
    if "--pwm" in sys.argv:
        # reverse on every k-th tick (else coast or brake) for 30 ticks from 60/40 m/s, then full throttle 2 s
        pats = ((1, "brake1"), (2, "brake1"), (3, "brake1"), (4, "brake1"), (6, "brake1"), (8, "brake1"),
                (0, "brake1")) if "--brake1" in sys.argv else ((1, "coast"), (2, "coast"), (3, "coast"), (4, "coast"),
                                                               (6, "coast"), (2, "brake"), (3, "brake"), (0, "brake"))
        for v0 in ((50.0, 35.0) if "--brake1" in sys.argv else (60.0, 40.0)):
            for k, off in pats:
                await reset_and_accelerate(v0)
                vs = []
                for t in range(30):
                    p, yaw, v = await obs()
                    _, st, _, _ = ctrl.step(p, yaw, v)
                    vs.append(v)
                    on = k > 0 and t % k == 0
                    brk = 1.0 if off == "brake1" else (1.0 if (off == "brake" and not on) else 0.0)
                    await act(0.0, brk, st, rev=1 if on else 0)
                va, _ = await hold(1.0, 0.0, 0, 20)
                acc = np.diff(np.array(va)) / 0.05
                tail = next((j for j, x in enumerate(acc) if x > 0.0), None)
                dec = -(vs[-1] - vs[2]) / (0.05 * 27)
                res["pwm"].append(dict(v0=v0, k=k, off=off, v=[round(x, 3) for x in vs], v_after=va))
                print(f"pwm v0 {v0:.0f} every {k} ({off}): mean decel {dec:5.1f} m/s2, after release decel for "
                      f"{tail} ticks, tail speed loss {va[0] - min(va):.2f} m/s", flush=True)
        json.dump(res, open(out.replace(".json", "_pwm.json"), "w"))
        veh.close(); inst.clean_actors_not_registered()
        return
    combos = [(0, 0.0, 1.0), (1, 1.0, 0.0), (1, 0.5, 0.0), (1, 0.2, 0.0), (1, 0.0, 0.0), (1, 1.0, 1.0), (1, 0.0, 1.0)]
    for v0 in (70.0, 50.0, 30.0):
        for rev, th, br in combos:
            await reset_and_accelerate(v0)
            vs, gs = await hold(th, br, rev, 60, stop_below=5.0)
            dec = [round(-(vs[k + 1] - vs[k]) / 0.05, 1) for k in range(len(vs) - 1)]
            res["decel"].append(dict(v0=v0, rev=rev, th=th, br=br, v=vs, gear=gs))
            print(f"decel v0 {v0:4.0f} rev {rev} th {th:.1f} br {br:.1f}: ticks {len(vs)} "
                  f"mean decel (after 3 ticks) {np.mean(dec[3:]) if len(dec) > 3 else float('nan'):5.1f}  "
                  f"first ticks {dec[:6]}  gears {sorted(set(gs))}", flush=True)
    for mode, k in (("rev", 6), ("rev", 12), ("rev", 20), ("brake", 12), ("brake", 24)):
        await reset_and_accelerate(60.0)
        if mode == "rev":
            vb, gb = await hold(1.0, 0.0, 1, k)
        else:
            vb, gb = await hold(0.0, 1.0, 0, k)
        va, ga = await hold(1.0, 0.0, 0, 60)
        acc = [round((va[j + 1] - va[j]) / 0.05, 1) for j in range(len(va) - 1)]
        first_pos = next((j for j, x in enumerate(acc) if x > 2.0), None)
        res["recover"].append(dict(mode=mode, ticks=k, v_brake=vb, g_brake=gb, v_after=va, g_after=ga))
        print(f"recover {mode:5s} {k:2d} ticks: {vb[0]:.1f} -> {va[0]:.1f} m/s, after release: first tick with accel > 2 "
              f"m/s2 = {first_pos}, v after 1 s {va[20]:.1f}, 3 s {va[-1]:.1f}, gears {ga[:12]}", flush=True)
    json.dump(res, open(out, "w"))
    veh.close(); inst.clean_actors_not_registered()


if __name__ == "__main__":
    asyncio.run(main())
