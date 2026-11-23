"""Speed-scheduled discrete LQR path tracking on an identified dynamic bicycle model.

Model (identified from CARLA logs, per unit mass, u = forward speed, vy = lateral velocity,
r = yaw rate, delta = front wheel angle, ROAR frame: left/CCW positive):
    ay    = vy_dot + u r = A11 vy/u + A12 r/u + B1 delta
    r_dot =               A21 vy/u + A22 r/u + B2 delta
Error states (Rajamani): x = [e1, e1_dot, e2, e2_dot], e1 = lateral offset (left +),
e2 = yaw - path heading. Control: delta = delta_ss(u, kappa) - K(u) (x - x_ss).
Pure numpy (Riccati iteration) so the submission needs no scipy.
"""
import numpy as np

A11, A12, B1 = -120.7, -20.8, 62.2
A21, A22, B2 = -0.7, -114.7, 37.9


def error_dynamics(u):
    u = max(u, 3.0)
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, A11 / u, -A11, A12 / u],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, A21 / u, -A21, A22 / u],
    ])
    B = np.array([[0.0], [B1], [0.0], [B2]])
    return A, B


def c2d(A, B, dt):
    """Zero-order-hold discretisation via matrix exponential of the augmented system."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * dt
    M[:n, n:] = B * dt
    # expm by scaling & squaring + Taylor
    norm = np.abs(M).sum(axis=1).max()
    s = max(0, int(np.ceil(np.log2(max(norm, 1e-12)))) + 1)
    Ms = M / (2 ** s)
    E = np.eye(n + m); term = np.eye(n + m)
    for k in range(1, 20):
        term = term @ Ms / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E[:n, :n], E[:n, n:]


def dlqr(Ad, Bd, Q, R, iters=2000, tol=1e-9):
    P = Q.copy()
    for _ in range(iters):
        BtP = Bd.T @ P
        K = np.linalg.solve(R + BtP @ Bd, BtP @ Ad)
        Pn = Q + Ad.T @ P @ (Ad - Bd @ K)
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(P))):
            P = Pn
            break
        P = Pn
    BtP = Bd.T @ P
    return np.linalg.solve(R + BtP @ Bd, BtP @ Ad)


def steady_state(u, kappa):
    """Steady cornering on curvature kappa at speed u: returns (delta_ss, vy_ss)."""
    u = max(u, 3.0)
    r = u * kappa
    # u^2 kappa = A11 vy/u + A12 kappa + B1 delta ;  0 = A21 vy/u + A22 kappa + B2 delta
    M = np.array([[A11 / u, B1], [A21 / u, B2]])
    rhs = np.array([u * r - A12 * kappa, -A22 * kappa])
    vy, delta = np.linalg.solve(M, rhs)
    return float(delta), float(vy)


class LQRLateral:
    def __init__(self, q=(1.0, 0.0, 4.0, 0.0), r=40.0, dt=0.05, speeds=None):
        self.speeds = np.arange(5.0, 81.0, 2.5) if speeds is None else np.asarray(speeds)
        Q = np.diag(q); R = np.array([[r]])
        self.K = np.array([dlqr(*c2d(*error_dynamics(u), dt), Q, R)[0] for u in self.speeds])

    def gain(self, u):
        return np.array([np.interp(u, self.speeds, self.K[:, i]) for i in range(4)])

    def delta(self, u, e1, e1d, e2, e2d, kappa_ff, ff=1.0, fb=1.0):
        d_ss, vy_ss = steady_state(u, kappa_ff)
        e2_ss = -vy_ss / max(u, 3.0)   # body slip shows up as a heading offset at steady state
        x = np.array([e1, e1d, e2 - e2_ss, e2d])
        return ff * d_ss - fb * float(self.gain(u) @ x)
