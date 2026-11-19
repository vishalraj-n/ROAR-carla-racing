"""System identification of the CARLA tesla.model3 on the Monza map.

    python roar_racing/sysid.py [--host 127.0.0.1] [--port 2000] [--out runs/sysid.npz]

1. Dumps vehicle physics control (steering curve, tire friction, torque curve, gears, mass, drag).
2. Acceleration/braking runs on the longest straight of the racing line:
   full throttle from rest (pure-pursuit steering keeps it on the line), then
   full brake at several speeds. Fits a_acc(v) = a0 - a1 v - a2 v^2 and a_brake(v).
3. Steering gain: at fixed speeds, holds a small constant steer and measures yaw rate
   -> effective front-wheel angle per unit steer (includes CARLA's speed-dependent steering curve).
Same timestep settings as the competition runner (0.05 s control, 0.005 s physics substep).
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


def longest_straight(line, kappa, ds, kmax=0.002):
    straight = np.abs(kappa) < kmax
    best, cur, best_start, start = 0, 0, 0, 0
    for i in range(2 * len(straight)):
        if straight[i % len(straight)]:
            if cur == 0:
                start = i
            cur += ds[i % len(ds)]
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best_start % len(line), best


def dump_physics(actor):
    pc = actor.get_physics_control()
    d = dict(
        mass=pc.mass, drag=pc.drag_coefficient, max_rpm=pc.max_rpm, moi=pc.moi,
        final_ratio=pc.final_ratio, use_gear_autobox=pc.use_gear_autobox,
        gear_switch_time=pc.gear_switch_time, clutch_strength=pc.clutch_strength,
        center_of_mass=[pc.center_of_mass.x, pc.center_of_mass.y, pc.center_of_mass.z],
        torque_curve=[[p.x, p.y] for p in pc.torque_curve],
        steering_curve=[[p.x, p.y] for p in pc.steering_curve],
        forward_gears=[[g.ratio, g.down_ratio, g.up_ratio] for g in pc.forward_gears],
        wheels=[dict(tire_friction=w.tire_friction, damping=w.damping_rate,
                     max_steer=w.max_steer_angle, radius=w.radius,
                     max_brake_torque=w.max_brake_torque,
                     lat_stiff_max_load=w.lat_stiff_max_load, lat_stiff_value=w.lat_stiff_value,
                     long_stiff_value=w.long_stiff_value) for w in pc.wheels],
    )
    try:
        bb = actor.bounding_box
        d["bbox_extent"] = [bb.extent.x, bb.extent.y, bb.extent.z]
        wl = pc.wheels
        f = np.array([wl[0].position.x, wl[0].position.y, wl[0].position.z])
        b = np.array([wl[2].position.x, wl[2].position.y, wl[2].position.z])
        d["wheelbase_est"] = float(np.linalg.norm(f - b) / 100.0)  # wheel positions are in cm
    except Exception:
        pass
    return d


async def main_async(args):
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    inst.clean_actors_not_registered()
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    r = np.load(os.path.join(HERE, "racing_line.npz"))
    line, kappa, ds, z = r["line"], r["kappa"], r["ds"], r["z"]
    i0, length = longest_straight(line, kappa, ds)
    print(f"longest straight starts at idx {i0}, length {length:.0f} m")
    heading = np.arctan2(*(line[(i0 + 1) % len(line)] - line[i0])[::-1])

    def spawn(idx):
        hd = np.arctan2(*(line[(idx + 1) % len(line)] - line[idx])[::-1])
        v = world.spawn_vehicle("vehicle.tesla.model3",
                                np.array([line[idx, 0], line[idx, 1], z[idx] + 1.0]),
                                np.array([0.0, 0.0, hd]), True)
        return v

    veh = spawn(i0)
    loc_s = veh.attach_location_in_world_sensor()
    vel_s = veh.attach_velocimeter_sensor()
    rpy_s = veh.attach_roll_pitch_yaw_sensor()
    phys = dump_physics(veh._base_actor if hasattr(veh, "_base_actor") else veh.carla_actor)
    print(json.dumps(phys, indent=1))
    ctrl = RacingController(line, np.full(len(line), 200.0), kappa,
                            ControllerParams())
    for _ in range(30):
        await world.step()

    async def obs():
        await veh.receive_observation()
        p = loc_s.get_last_gym_observation(); y = rpy_s.get_last_gym_observation()
        v = vel_s.get_last_gym_observation()
        return np.asarray(p[:2]), float(y[2]), float(np.linalg.norm(v))

    log = []  # t, v, throttle, brake, steer, yaw
    t = 0.0
    s_start = 0.0
    end_s = length - 50.0  # leave margin before the corner
    travelled = 0.0
    phase = "accel"
    last_p = None
    brake_speeds = []
    while True:
        p, yaw, v = await obs()
        if last_p is not None:
            travelled += np.linalg.norm(p - last_p)
        last_p = p
        _, steer, _, _ = ctrl.step(p, yaw, v)
        # braking distance needed at ~10 m/s^2
        need = v * v / (2 * 8.0)
        if phase == "accel" and travelled + need > end_s:
            phase = "brake"
            brake_speeds.append(v)
        if phase == "accel":
            th, br = 1.0, 0.0
        else:
            th, br = 0.0, 1.0
            if v < 1.0:
                break
        await veh.apply_action(dict(throttle=th, steer=steer, brake=br, hand_brake=0.0,
                                    reverse=0, target_gear=0))
        await world.step()
        log.append([t, v, th, br, steer, yaw, travelled])
        t += 0.05
        if t > 200:
            break
    log = np.array(log)
    vv, tt = log[:, 1], log[:, 0]
    acc = np.gradient(vv, tt)
    m_acc = (log[:, 2] > 0.5) & (vv > 2)
    m_brk = (log[:, 3] > 0.5) & (vv > 3)
    fit = {}
    if m_acc.sum() > 10:
        A = np.stack([np.ones(m_acc.sum()), -vv[m_acc], -vv[m_acc] ** 2], 1)
        fit["a_acc"] = np.linalg.lstsq(A, acc[m_acc], rcond=None)[0].tolist()
        fit["v_reached"] = float(vv[m_acc].max())
    if m_brk.sum() > 5:
        fit["a_brake_mean"] = float(-acc[m_brk].mean())
        fit["a_brake_by_speed"] = [[float(a), float(b)] for a, b in
                                   zip(vv[m_brk][::5], -acc[m_brk][::5])]
    print("FIT", json.dumps(fit, indent=1))

    # ---- steering gain test: constant small steer pulses at several speeds
    steer_tests = []
    for v_set in args.steer_speeds:
        veh.close() if False else None
        veh.set_transform(np.array([line[i0, 0], line[i0, 1], z[i0] + 0.5]), np.array([0, 0, heading]))
        veh.set_linear_3d_velocity(np.zeros(3)); veh.set_angular_velocity(np.zeros(3))
        ctrl.idx = None
        for _ in range(20):
            await world.step()
        # speed up to v_set
        for _ in range(int(60 / 0.05)):
            p, yaw, v = await obs()
            _, steer, _, _ = ctrl.step(p, yaw, v)
            e = v_set - v
            await veh.apply_action(dict(throttle=float(np.clip(0.3 * e + 0.4, 0, 1)) if e > -0.3 else 0.0,
                                        steer=steer, brake=0.0 if e > -1 else 0.3,
                                        hand_brake=0.0, reverse=0, target_gear=0))
            await world.step()
            if abs(e) < 0.3:
                break
        steer_cmd = args.steer_cmd
        yaws, speeds = [], []
        for _ in range(int(args.steer_hold / 0.05)):
            p, yaw, v = await obs()
            yaws.append(yaw); speeds.append(v)
            e = v_set - v
            await veh.apply_action(dict(throttle=float(np.clip(0.3 * e + 0.4, 0, 1)), steer=steer_cmd,
                                        brake=0.0, hand_brake=0.0, reverse=0, target_gear=0))
            await world.step()
        yr = np.gradient(np.unwrap(yaws), 0.05)[len(yaws) // 2:].mean()
        vm = float(np.mean(speeds[len(speeds) // 2:]))
        delta = np.arctan(2.875 * yr / max(vm, 0.1))
        steer_tests.append(dict(v=vm, steer=steer_cmd, yaw_rate=float(yr),
                                eff_wheel_angle_per_unit_steer_deg=float(np.rad2deg(delta / steer_cmd))))
        print("STEER", steer_tests[-1])
    out = dict(physics=phys, fit=fit, steer_tests=steer_tests)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out.replace(".npz", ".json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez(args.out, log=log)
    veh.close()
    inst.clean_actors_not_registered()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "runs", "sysid.npz"))
    ap.add_argument("--steer-speeds", type=float, nargs="+", default=[10.0, 20.0, 30.0])
    ap.add_argument("--steer-cmd", type=float, default=0.03)
    ap.add_argument("--steer-hold", type=float, default=1.5)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
