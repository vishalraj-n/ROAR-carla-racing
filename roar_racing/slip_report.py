"""Per-location slip angle / scrub analysis of an evaluate.py log.

    python roar_racing/slip_report.py runs/x.npz [t0 t1]
Slip angle beta = heading of velocity (from positions) minus body yaw. Scrub = expected
accel from vehicle_model (throttle/brake) minus measured accel."""
import sys
import numpy as np
import vehicle_model as vm

d = np.load(sys.argv[1]); a = d["data"]; c = list(d["cols"])
v = a[:, c.index("speed")]; th = a[:, c.index("throttle")]; br = a[:, c.index("brake")]
yaw = a[:, c.index("yaw")]; P = a[:, :2]; cte = a[:, c.index("cte")]; vt = a[:, c.index("v_tgt")]
dP = np.gradient(P, axis=0)
hv = np.arctan2(dP[:, 1], dP[:, 0])
yawr = yaw if np.nanmax(np.abs(yaw)) < 7 else np.deg2rad(yaw)
beta = np.rad2deg(np.angle(np.exp(1j * (hv - yawr))))
acc = np.gradient(v) / 0.05
exp = np.array([np.interp(t, vm.TH_GRID, vm._row(s)) - (b * np.interp(s, vm.BRAKE_V, vm.BRAKE_EXTRA)) for s, t, b in zip(v, th, br)])
# lag-shift expected accel by 3 ticks (0.15 s actuator lag)
exp = np.r_[exp[:3], exp[:-3]]
scrub = exp - acc
t0, t1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(v))
for i in range(t0, t1, 4):
    print(f"{i} v={v[i]*3.6:6.1f} vt={vt[i]*3.6:6.1f} th={th[i]:.2f} br={br[i]:.2f} beta={beta[i]:+6.1f} cte={cte[i]:+5.2f} scrub={scrub[i]:+5.1f}")
