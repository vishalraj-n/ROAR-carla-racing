"""Empirically find the true collision boundary: at several track locations, drive slowly
while drifting laterally toward the left/right fence; record the lateral offset (w.r.t. the
resampled centerline) of the car centre at the first collision event and what was hit.

    python roar_racing/probe_walls.py [--n 12]
"""
import argparse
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


async def probe(world, raw_world, r, i0, side, speed=8.0, drift=0.08):
    c, n = r["center"], r["normals"]
    N = len(c)
    hd = np.arctan2(*(c[(i0 + 1) % N] - c[i0])[::-1])
    a0 = 0.0
    pos = c[i0] + a0 * n[i0]
    veh = world.spawn_vehicle("vehicle.tesla.model3", np.array([pos[0], pos[1], r["z"][i0] + 0.5]),
                              np.array([0, 0, hd]), True)
    loc_s = veh.attach_location_in_world_sensor()
    vel_s = veh.attach_velocimeter_sensor()
    rpy_s = veh.attach_roll_pitch_yaw_sensor()
    hits = []
    bp = raw_world.get_blueprint_library().find("sensor.other.collision")
    col = raw_world.spawn_actor(bp, carla.Transform(), attach_to=veh._base_actor)
    col.listen(lambda e: hits.append((e.other_actor.type_id, list(e.other_actor.semantic_tags),
                                      float(np.sqrt(e.normal_impulse.x**2 + e.normal_impulse.y**2 + e.normal_impulse.z**2)))))
    # offset path: alpha(s) = drift * s * side, follow with pure pursuit
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    ahead = (np.arange(400) + i0) % N
    alpha = side * np.clip(drift * (s[np.minimum(np.arange(400) + i0, N - 1)] - s[i0]), 0, 12)
    path = c[ahead] + alpha[:, None] * n[ahead]
    ctrl = RacingController(path, np.full(len(path), speed), None, ControllerParams(la_min=5.0))
    for _ in range(10):
        await world.step()
    result = None
    for k in range(1200):
        await veh.receive_observation()
        p = np.asarray(loc_s.get_last_gym_observation()[:2])
        yaw = float(rpy_s.get_last_gym_observation()[2])
        v = float(np.linalg.norm(vel_s.get_last_gym_observation()))
        th, st, br, info = ctrl.step(p, yaw, v)
        if hits:
            j = int(np.argmin(np.linalg.norm(c - p, axis=1)))
            lat = float((p - c[j]) @ n[j])
            fence = float(r["fence_left"][j] if side > 0 else r["fence_right"][j])
            result = dict(i0=int(i0), side=side, idx=j, lat=round(lat, 2), fence_bbox=round(fence, 2),
                          gap=round(abs(fence - lat), 2), hit=hits[0][0], tags=hits[0][1],
                          impulse=round(hits[0][2], 1), yaw_err=round(float(np.rad2deg(
                              (yaw - np.arctan2(*(c[(j + 1) % N] - c[j])[::-1]) + np.pi) % (2 * np.pi) - np.pi)), 1))
            break
        await veh.apply_action(dict(throttle=th, steer=st, brake=br, hand_brake=0.0, reverse=0, target_gear=0))
        await world.step()
    col.stop(); col.destroy()
    veh.close()
    for _ in range(3):
        await world.step()
    return result


async def main_async(args):
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    inst.clean_actors_not_registered()
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    r = np.load(os.path.join(HERE, "racing_line.npz"))
    N = len(r["center"])
    out = []
    for i0 in np.linspace(0, N, args.n, endpoint=False).astype(int):
        for side in (+1, -1):
            res = await probe(world, client.get_world(), r, int(i0), side)
            print(json.dumps(res))
            if res:
                out.append(res)
    gaps = np.array([o["gap"] for o in out])
    print("car-centre-to-fence-bbox gap at contact: min %.2f median %.2f max %.2f" % (gaps.min(), np.median(gaps), gaps.max()))
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "runs", "wall_probe.json"), "w"), indent=1)
    inst.clean_actors_not_registered()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--n", type=int, default=12)
    asyncio.run(main_async(ap.parse_args()))
