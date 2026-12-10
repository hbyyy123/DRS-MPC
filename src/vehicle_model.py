"""Unified vehicle physics: CasADi symbolic/discrete/linearized plant and Numba spatial solver."""

from __future__ import annotations

from types import SimpleNamespace

import casadi as ca
import numpy as np
from numba import njit

# Shared track-car parameters (unified across CasADi plant and spatial lap solver)
MASS = 800.0                 # kg
LF = 1.2                     # CG to front axle, m
LR = 1.6                     # CG to rear axle, m
WHEELBASE = LF + LR          # m
GRAVITY = 9.81               # m/s^2
RHO = 1.225                  # sea-level air density, kg/m^3

A_REF = 1.5                  # aerodynamic reference area, m^2
CL0 = 1.8                    # baseline downforce coefficient at alpha = 0
CL_ALPHA = 2.2               # per radian (CL spans 1.80 -> 3.14 over 0..35 deg)
CD0 = 0.65                   # DRS-open drag coefficient at alpha = 0
CD_HIGH = 1.15               # DRS-closed drag coefficient at alpha = 35 deg

LOW = 0.0
HIGH = float(np.deg2rad(35.0))
CD_ALPHA = (CD_HIGH - CD0) / HIGH

LAMBDA_R = 0.6               # rear share of aerodynamic downforce
CRR = 0.015                  # rolling resistance coefficient
MU_DRY = 1.50                # nominal dry tire-road friction coefficient

RATE = float(np.deg2rad(70.0))  # rear-wing actuator slew rate, rad/s
VMAX = 105.0                 # m/s
POWER = 680000.0             # wheel-level power limit, W
DRIVE = 16000.0              # peak wheel drive force cap, N
KB = 28000.0                 # tire-grip-limited brake force capacity, N

Q_AERO = 0.5 * RHO * A_REF
POLAR_K = CD_ALPHA * HIGH / ((CL0 + CL_ALPHA * HIGH) ** 2 - CL0 ** 2)


def build_casadi_model(ts: float = 0.01, mu: float = MU_DRY) -> SimpleNamespace:
    """Build Sofia/Alex/Edison's unified CasADi CT, Euler-DT, linearized, and piecewise models.

    Uses the exact same track-car aerodynamic polar, power limit, traction limit, and brake
    parameters as the spatial lap-time simulation, avoiding double-counting mu*Fz.
    """
    x = ca.SX.sym("x", 4)  # [X, Y, V, psi]
    u = ca.SX.sym("u", 4)  # [p_t, p_b, delta_f, alpha]
    _, _, V, psi = ca.vertsplit(x)
    pt, pb, delta_f, alpha = ca.vertsplit(u)

    cl = CL0 + CL_ALPHA * alpha
    cd = CD0 + POLAR_K * (cl ** 2 - CL0 ** 2)
    f_down = Q_AERO * V ** 2 * cl
    f_drag = Q_AERO * V ** 2 * cd
    fz = MASS * GRAVITY + f_down
    fz_rear = (LF / WHEELBASE) * MASS * GRAVITY + LAMBDA_R * f_down
    f_roll = CRR * fz

    f_drive_avail = ca.fmin(DRIVE, POWER / ca.fmax(1.0, V))
    f_req = f_drive_avail * pt - KB * pb
    f_tire = ca.fmin(f_req, mu * fz_rear)

    beta = ca.atan((LR / WHEELBASE) * ca.tan(delta_f))
    x_dot = V * ca.cos(psi + beta)
    y_dot = V * ca.sin(psi + beta)
    psi_dot = (V / LR) * ca.sin(beta)

    v_dot_drive = (f_req - f_roll - f_drag) / MASS
    v_dot_piecewise = (f_tire - f_roll - f_drag) / MASS

    f = ca.vertcat(x_dot, y_dot, v_dot_drive, psi_dot)
    f_pw = ca.vertcat(x_dot, y_dot, v_dot_piecewise, psi_dot)
    x_next = x + ts * f

    f_fun = ca.Function("f_fun", [x, u], [f], ["x", "u"], ["xdot"])
    f_pw_fun = ca.Function("f_pw_fun", [x, u], [f_pw], ["x", "u"], ["xdot"])
    fd_fun = ca.Function("fd_fun", [x, u], [x_next], ["x", "u"], ["x_next"])
    a_fun = ca.Function("A_fun", [x, u], [ca.jacobian(x_next, x)], ["x", "u"], ["A"])
    b_fun = ca.Function("B_fun", [x, u], [ca.jacobian(x_next, u)], ["x", "u"], ["B"])

    return SimpleNamespace(
        ts=ts,
        f_fun=f_fun,
        f_pw_fun=f_pw_fun,
        fd_fun=fd_fun,
        A_fun=a_fun,
        B_fun=b_fun,
    )


@njit
def drag_coefficient(angle: float, polar: bool) -> float:
    """Quadratic induced-drag polar (polar=True) or linear endpoint slope (polar=False)."""
    if polar:
        return CD0 + POLAR_K * ((CL0 + CL_ALPHA * angle) ** 2 - CL0 ** 2)
    return CD0 + CD_ALPHA * angle


for _stop_angle in (LOW, HIGH):
    assert np.isclose(drag_coefficient(_stop_angle, True), drag_coefficient(_stop_angle, False))


@njit
def limits(w: float, angle: float, wind2: float, grip: float, k: float, polar: bool) -> tuple[float, float, float]:
    """Return (max drive force, max brake force, aero+rolling loss) at kinetic state w = V^2."""
    pressure = Q_AERO * (w + wind2)
    down = pressure * (CL0 + CL_ALPHA * angle)
    loss = pressure * drag_coefficient(angle, polar) + CRR * (MASS * GRAVITY + down)
    rear = grip * (MASS * GRAVITY * LF / WHEELBASE + LAMBDA_R * down)
    available = np.sqrt(max(0.0, (grip * (MASS * GRAVITY + down)) ** 2 - (MASS * w * k) ** 2))
    drive = min(DRIVE, POWER / max(1.0, np.sqrt(w)), rear, available)
    return drive, min(KB, available), loss


@njit
def ceiling(angle: float, wind2: float, grip: float, k: float) -> float:
    """Steady lateral friction ceiling in w = V^2 (with 0.5% grid reserve)."""
    lift = Q_AERO * (CL0 + CL_ALPHA * angle)
    return min(
        VMAX ** 2,
        0.995 * grip * (MASS * GRAVITY + lift * wind2) / max(0.001, MASS * k - 0.995 * grip * lift),
    )


@njit
def backward(ds, k, wind2, grip, wing, cap, start, end, polar):
    """Backward braking pass solving friction-circle and brake-force envelopes."""
    for i in range(end - 1, start - 1, -1):
        lift = Q_AERO * (CL0 + CL_ALPHA * wing[i])
        resistance = Q_AERO * drag_coefficient(wing[i], polar) + CRR * lift
        scale = MASS / (2.0 * ds[i])
        a = scale - resistance
        b = scale * cap[i + 1] + resistance * wind2[i] + CRR * MASS * GRAVITY
        top = min(ceiling(wing[i], wind2[i], grip[i], k[i]), (KB + b) / a)
        c, d = grip[i] * lift, grip[i] * (MASS * GRAVITY + lift * wind2[i])
        lateral = MASS * k[i]
        if max(0.0, a * top - b) ** 2 + (lateral * top) ** 2 > (c * top + d) ** 2:
            z = b / a
            aa = a * a + lateral * lateral - c * c
            bb = lateral * lateral * z - c * (c * z + d)
            cc = (lateral * z) ** 2 - (c * z + d) ** 2
            top = z + (-bb + np.sqrt(max(0.0, bb * bb - aa * cc))) / aa
        cap[i] = top


@njit
def forward(ds, k, wind2, grip, wing, cap, start, end, w, speed, time, polar) -> float:
    """Forward acceleration pass subject to the backward braking ceiling cap."""
    if w > cap[start] + 1e-6:
        return np.inf
    speed[start], time[start] = np.sqrt(w), 0.0
    for i in range(start, end):
        drive, brake, loss = limits(w, wing[i], wind2[i], grip[i], k[i], polar)
        nxt = min(cap[i + 1], w + 2.0 * ds[i] * (drive - loss) / MASS)
        if nxt <= 0 or (nxt - w) * MASS / (2.0 * ds[i]) + loss < -brake - 1e-4:
            return np.inf
        speed[i + 1] = np.sqrt(nxt)
        time[i + 1] = time[i] + 2.0 * ds[i] / (speed[i] + speed[i + 1])
        w = nxt
    return time[end]


@njit
def actuate(ds, target, wing, start, end):
    """Apply conservative spatial actuator slew-rate limit (dt >= ds / VMAX)."""
    for i in range(start, end):
        step = RATE * ds[i] / VMAX
        wing[i + 1] = wing[i] + max(-step, min(step, target[i] - wing[i]))


@njit
def control(ds, k, wind2, grip, rule, block, v0, alpha0, choices, polar):
    """Evaluate baseline DRS (empty choices) or receding-horizon finite-set MPC."""
    n = len(ds)
    cmd = rule.copy()
    wing, cap, v, t = np.empty(n + 1), np.empty(n + 1), np.empty(n + 1), np.empty(n + 1)
    wing[0] = alpha0
    actuate(ds, cmd, wing, 0, n)
    cap[n] = ceiling(wing[n], wind2[n], grip[n], k[n])
    backward(ds, k, wind2, grip, wing, cap, 0, n, polar)
    if not len(choices):
        cost = forward(ds, k, wind2, grip, wing, cap, 0, n, v0 * v0, v, t, polar)
        return cost, v, t, wing, cmd

    trial, a, bound = cmd.copy(), wing.copy(), cap.copy()
    pv, pt = np.empty(n + 1), np.empty(n + 1)
    v[0], t[0] = v0, 0.0
    for i in range(0, n, block):
        stop, join, horizon = min(n, i + 6 * block), min(n, i + 15 * block), min(n, i + 30 * block)
        best = forward(ds, k, wind2, grip, wing, cap, i, horizon, v[i] ** 2, pv, pt, polar)
        trial[i:join] = rule[i:join]
        window = rule[max(0, i - 2 * block) : min(n, stop + 2 * block)]
        constant = window.min() == window.max()
        for shift, height in choices:
            if constant and shift != 0:
                continue
            if constant and window[0] == LOW and height != 1.0:
                continue
            for j in range(i, stop):
                trial[j] = height * rule[min(n - 1, max(0, j + int(shift * block)))]
            a[i] = wing[i]
            actuate(ds, trial, a, i, join)
            if join == n:
                bound[n] = ceiling(a[n], wind2[n], grip[n], k[n])
            elif abs(a[join] - wing[join]) > 1e-9:
                continue
            else:
                bound[join] = cap[join]
            backward(ds, k, wind2, grip, a, bound, i, join, polar)
            cost = forward(ds, k, wind2, grip, a, bound, i, horizon, v[i] ** 2, pv, pt, polar)
            if cost < best - 1e-10:
                best = cost
                cmd[i:join] = trial[i:join]
                wing[i : join + 1] = a[i : join + 1]
                cap[i : join + 1] = bound[i : join + 1]
        if not np.isfinite(best):
            return np.inf, v, t, wing, cmd
        end = min(i + block, n)
        elapsed = t[i]
        forward(ds, k, wind2, grip, wing, cap, i, end, v[i] ** 2, v, t, polar)
        t[i : end + 1] += elapsed
    return t[n], v, t, wing, cmd


def audit(r: SimpleNamespace, lap: float, polar: bool = True) -> np.ndarray:
    """Independently check all physical, kinematic, actuator, and timing constraints."""
    targets = np.rad2deg(r.cmd)
    assert np.all((targets >= 0) & (targets <= 35 + 1e-9))
    assert np.allclose(2 * targets, np.rint(2 * targets), atol=1e-8, rtol=0)
    w = r.v[:-1] ** 2
    pressure = Q_AERO * (w + r.wind2[:-1])
    down = pressure * (CL0 + CL_ALPHA * r.wing[:-1])
    drag = pressure * np.array([drag_coefficient(float(ang), polar) for ang in r.wing[:-1]])
    tire = MASS * np.diff(r.v ** 2) / (2.0 * r.ds) + drag + CRR * (MASS * GRAVITY + down)
    rear = r.grip[:-1] * (MASS * GRAVITY * LF / WHEELBASE + LAMBDA_R * down)
    p_t = tire.clip(0) / np.minimum(DRIVE, POWER / np.maximum(1.0, r.v[:-1]))
    p_b = (-tire).clip(0) / KB
    delta_f = np.arctan(WHEELBASE * r.k)
    assert max(delta_f) < np.deg2rad(30) and max(p_t + p_b) < 1.00001
    assert np.all(tire <= rear + 1e-3) and np.all(np.diff(r.t) > 0)
    assert np.all(np.hypot(tire, MASS * w * r.k[:-1]) <= r.grip[:-1] * (MASS * GRAVITY + down) + 1e-3)
    assert min(r.wing) >= -1e-9 and max(r.wing) <= HIGH + 1e-9
    assert np.all(np.abs(np.diff(r.wing)) <= RATE * np.diff(r.t) + 1e-8)
    assert np.isclose(r.s[-1], lap) and np.allclose(np.diff(r.t) * (r.v[1:] + r.v[:-1]) / 2.0, r.ds)
    r.down, r.drag = down, drag
    r.usage = np.hypot(tire, MASS * w * r.k[:-1]) / (r.grip[:-1] * (MASS * GRAVITY + down))
    r.brake = p_b
    return p_b
