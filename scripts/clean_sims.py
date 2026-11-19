"""Destroy leftover vehicles/sensors on every sim of the pool (a killed evaluate.py leaves its car parked
on the track, and the next run on that port crashes into it).  python scripts/clean_sims.py [N]"""
import sys
import carla
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
for k in range(n):
    port = 2000 + 10 * k
    try:
        c = carla.Client("127.0.0.1", port); c.set_timeout(10)
        w = c.get_world()
        acts = [a for a in w.get_actors() if a.type_id.startswith(("vehicle.", "sensor."))]
        c.apply_batch_sync([carla.command.DestroyActor(a.id) for a in acts])
        w.tick() if w.get_settings().synchronous_mode else None
        print(port, "destroyed", len(acts))
    except Exception as e:
        print(port, "error", e)
