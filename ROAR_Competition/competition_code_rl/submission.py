"""
Competition instructions:
Please do not change anything else but fill out the to-do sections.
"""

from typing import List, Tuple, Dict, Optional
import roar_py_interface
import numpy as np
import os
import json
from racing_controller import RacingController, ControllerParams

_HERE = os.path.dirname(os.path.abspath(__file__))

def normalize_rad(rad : float):
    return (rad + np.pi) % (2 * np.pi) - np.pi

def filter_waypoints(location : np.ndarray, current_idx: int, waypoints : List[roar_py_interface.RoarPyWaypoint]) -> int:
    def dist_to_waypoint(waypoint : roar_py_interface.RoarPyWaypoint):
        return np.linalg.norm(
            location[:2] - waypoint.location[:2]
        )
    for i in range(current_idx, len(waypoints) + current_idx):
        if dist_to_waypoint(waypoints[i%len(waypoints)]) < 3:
            return i % len(waypoints)
    return current_idx

class RoarCompetitionSolution:
    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle : roar_py_interface.RoarPyActor,
        camera_sensor : roar_py_interface.RoarPyCameraSensor = None,
        location_sensor : roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor : roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor : roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor : roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor : roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor
    
    async def initialize(self) -> None:
        # TODO: You can do some initial computation here if you want to.
        # Precomputed min-curvature racing line + speed profile (see roar_racing/racing_line.py)
        line = np.load(os.path.join(_HERE, "racing_line.npz"))
        params = ControllerParams()
        params_file = os.path.join(_HERE, "controller_params.json")
        if os.path.exists(params_file):
            with open(params_file) as f:
                for k, v in json.load(f).items():
                    if hasattr(params, k):
                        setattr(params, k, v)
        self.controller = RacingController(line["line"], line["v"], line["kappa"], params,
                                           ell_scale=line["ell_scale"] if "ell_scale" in line.files else None,
                                           env_scale=line["env_scale"] if "env_scale" in line.files else None)
        for _k in ("ff_scale", "fb_scale", "ell_exp", "bk_scale", "w_r", "w_e1", "w_e2"):
            if _k in line.files:
                setattr(self.controller, _k, line[_k])
        # Learned residual (SAC actor exported to numpy, see roar_racing/rl_train.py): a small reference shift and
        # speed-scale correction on top of the controller, only inside rl_policy.json's station mask.
        # Without rl_policy.npz this folder drives exactly like competition_code_safe.
        _pol = os.path.join(_HERE, "rl_policy.npz")
        if os.path.exists(_pol):
            from racing_controller import NumpyPolicy, station_mask
            with open(os.path.join(_HERE, "rl_policy.json")) as f:
                _rl = json.load(f)
            self.controller.alpha = line["alpha"]
            self.controller.fence_l, self.controller.fence_r = line["fence_left"], line["fence_right"]
            self.controller.rl_policy = NumpyPolicy(_pol)
            if _rl.get("mask"):
                self.controller.rl_mask = station_mask(len(line["line"]), _rl["mask"])
        vehicle_location = self.location_sensor.get_last_gym_observation()
        self.controller.localize(np.asarray(vehicle_location[:2]))
        self.last_info = None

    async def step(
        self
    ) -> None:
        """
        This function is called every world step.
        Note: You should not call receive_observation() on any sensor here, instead use get_last_observation() to get the last received observation.
        You can do whatever you want here, including apply_action() to the vehicle.
        """
        # TODO: Implement your solution here.
        vehicle_location = self.location_sensor.get_last_gym_observation()
        vehicle_rotation = self.rpy_sensor.get_last_gym_observation()
        vehicle_velocity = self.velocity_sensor.get_last_gym_observation()
        speed = float(np.linalg.norm(vehicle_velocity))

        throttle, steer, brake, info = self.controller.step(
            np.asarray(vehicle_location[:2]), float(vehicle_rotation[2]), speed,
            vel=np.asarray(vehicle_velocity[:2]))
        self.last_info = info

        control = {
            "throttle": throttle,
            "steer": steer,
            "brake": brake,
            "hand_brake": float(info.get("hand_brake", 0)),
            "reverse": int(info.get("reverse", 0)),
            "target_gear": 0
        }
        await self.vehicle.apply_action(control)
        return control
