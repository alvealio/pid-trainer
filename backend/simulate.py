import numpy as np
from .pid import PID
from .process_models import DeadTimeBuffer, fopdt, sopdt, integrator

def run_sim(req):
    t = np.arange(0.0, req.t_end + req.dt, req.dt)
    y = np.zeros_like(t)
    u = np.zeros_like(t)
    sp = np.full_like(t, req.sp, dtype=float)

    # dead-time on input
    dtb = DeadTimeBuffer(req.dead_time, req.dt)

    # controller
    pid = PID(req.Kp, req.Ki, req.Kd, req.tau_d, req.uMin, req.uMax, req.Kb, req.dom)

    # state for SOPDT
    x = np.array([0.0, 0.0])

    load = 0.0
    noise_std = float(req.noise_std)

    for i in range(1, len(t)):
        if t[i] >= req.load_at:
            load = req.load_step

        # controller
        u[i] = pid.step(sp[i], y[i-1], req.dt)

        # apply dead-time to control signal
        u_delayed = dtb.push(u[i])

        # process integration
        if req.model == "FOPDT":
            dy = fopdt(u_delayed + load, y[i-1], req.K, req.tau)
            y[i] = y[i-1] + req.dt * dy
        elif req.model == "SOPDT":
            dx = sopdt(u_delayed + load, x, req.K, req.tau, req.tau2)
            x = x + req.dt * dx
            y[i] = x[0]
        else:  # INTEGRATOR
            dy = integrator(u_delayed + load, y[i-1], req.K)
            y[i] = y[i-1] + req.dt * dy

        if noise_std > 0.0:
            y[i] += np.random.normal(0.0, noise_std)

    return t, y, u, sp