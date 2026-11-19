"""Measure deceleration vs (brake command, speed), incl. coasting (brake=0, throttle=0),
and steady-state throttle needed to hold speed.

    python roar_racing/brake_map.py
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

    async def act(th, br, steer):
        await veh.apply_action(dict(throttle=th, steer=steer, brake=br, hand_brake=0.0, reverse=0, target_gear=0))
        await world.step()

    async def reset():
        veh.set_transform(np.array([line[i0, 0], line[i0, 1], z[i0] + 0.5]), np.array([0, 0, hd]))
        veh.set_linear_3d_velocity(np.zeros(3)); veh.set_angular_velocity(np.zeros(3))
        ctrl.idx = None
        for _ in range(10):
            await world.step()

    if "--brake-curve" in sys.argv:
        # full brake (throttle 0, brake 1) from several start speeds down to 8 m/s; log every tick
        curves = []
        for v0, b in ((70.0, 1.0), (55.0, 1.0), (40.0, 1.0), (25.0, 1.0), (70.0, 0.0), (70.0, 0.5)):
            await reset()
            for _ in range(2000):
                p, yaw, v = await obs()
                _, st, _, _ = ctrl.step(p, yaw, v)
                if v >= v0:
                    break
                await act(1.0, 0.0, st)
            vs = []
            for k in range(400):
                p, yaw, v = await obs()
                _, st, _, _ = ctrl.step(p, yaw, v)
                vs.append(v)
                if v < 8.0:
                    break
                await act(0.0, b, st)
            curves.append(dict(v0=v0, brake=b, v=[round(float(x), 3) for x in vs]))
            print(v0, b, len(vs), np.round(vs[:12], 2), flush=True)
        json.dump(curves, open(os.path.join(os.path.dirname(HERE), "runs", "brake_curve.json"), "w"))
        veh.close(); inst.clean_actors_not_registered()
        return
    if "--throttle-map" in sys.argv:
        tmap = []
        for v0 in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0):
            for th in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
                await reset()
                for _ in range(1200):
                    p, yaw, v = await obs()
                    _, st, _, _ = ctrl.step(p, yaw, v)
                    if v >= v0:
                        break
                    await act(1.0, 0.0, st)
                vs = []
                for k in range(26):   # 1.3 s; actuator settles after ~0.5 s (delay 0.06 + tau 0.16)
                    p, yaw, v = await obs()
                    _, st, _, _ = ctrl.step(p, yaw, v)
                    vs.append(v)
                    await act(th, 0.0, st)
                vs = np.array(vs)
                acc = (vs[-1] - vs[12]) / (0.05 * (len(vs) - 1 - 12))
                tmap.append([round(float(np.mean(vs[12:])), 2), th, round(float(acc), 3)])
                print(json.dumps(tmap[-1]), flush=True)
        json.dump(tmap, open(os.path.join(os.path.dirname(HERE), "runs", "throttle_map_v2.json"), "w"))
        veh.close(); inst.clean_actors_not_registered()
        return
    results = []
    for v0 in (20.0, 40.0, 60.0):
        for b in (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
            await reset()
            # accelerate to v0
            for _ in range(800):
                p, yaw, v = await obs()
                _, st, _, _ = ctrl.step(p, yaw, v)
                if v >= v0:
                    break
                await act(1.0, 0.0, st)
            vs = []
            for k in range(16):  # 0.8 s
                p, yaw, v = await obs()
                _, st, _, _ = ctrl.step(p, yaw, v)
                vs.append(v)
                await act(0.0, b, st)
            vs = np.array(vs)
            # skip first 3 steps (lag), average decel over the rest
            dec = -(vs[-1] - vs[3]) / (0.05 * (len(vs) - 1 - 3))
            lag_dec = -(vs[3] - vs[0]) / 0.15
            results.append(dict(v0=v0, brake=b, decel=round(float(dec), 2), first_150ms_decel=round(float(lag_dec), 2)))
            print(json.dumps(results[-1]), flush=True)
    # steady throttle to hold speed
    hold = []
    for v0 in (20.0, 40.0, 60.0):
        await reset()
        for _ in range(800):
            p, yaw, v = await obs()
            _, st, _, _ = ctrl.step(p, yaw, v)
            if v >= v0:
                break
            await act(1.0, 0.0, st)
        for th in (0.2, 0.4, 0.6):
            vs = []
            for k in range(10):
                p, yaw, v = await obs()
                _, st, _, _ = ctrl.step(p, yaw, v)
                vs.append(v)
                await act(th, 0.0, st)
            hold.append(dict(v=round(float(np.mean(vs)), 1), throttle=th,
                             accel=round(float((vs[-1] - vs[2]) / (0.05 * 7)), 2)))
            print(json.dumps(hold[-1]), flush=True)
    json.dump(dict(brake=results, throttle=hold), open(os.path.join(os.path.dirname(HERE), "runs", "brake_map.json"), "w"), indent=1)
    veh.close()
    inst.clean_actors_not_registered()


if __name__ == "__main__":
    asyncio.run(main())
