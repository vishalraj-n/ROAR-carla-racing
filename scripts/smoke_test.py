import carla, time, roar_py_carla, roar_py_interface, asyncio, numpy as np
async def main():
    c=carla.Client('127.0.0.1',2000); c.set_timeout(60)
    inst=roar_py_carla.RoarPyCarlaInstance(c); w=inst.world
    inst.clean_actors_not_registered()
    print("map_name", w.map_name, "n_wp", len(w.maneuverable_waypoints))
    w.set_control_steps(0.05,0.005); w.set_asynchronous(False)
    t=time.time()
    for _ in range(40): await w.step()
    print("empty step rate: %.1f steps/s"%(40/(time.time()-t)))
    wp=w.maneuverable_waypoints
    v=w.spawn_vehicle("vehicle.tesla.model3", wp[0].location+np.array([0,0,1]), wp[0].roll_pitch_yaw, True)
    loc=v.attach_location_in_world_sensor()
    t=time.time()
    for _ in range(40):
        await v.receive_observation(); await w.step()
    print("car, no camera: %.1f steps/s"%(40/(time.time()-t)))
    print("car loc", loc.get_last_gym_observation(), "wp0", wp[0].location)
    cam=v.attach_camera_sensor(roar_py_interface.RoarPyCameraSensorDataRGB, np.array([-4.,0,3.]), np.array([0,0.17,0]), image_width=1024, image_height=768)
    t=time.time()
    for _ in range(10):
        await asyncio.wait_for(v.receive_observation(), 20); await w.step()
    print("with camera: %.1f steps/s"%(10/(time.time()-t)), "cam obs", type(cam.get_last_observation()))
    v.close(); inst.clean_actors_not_registered()
asyncio.run(main())
