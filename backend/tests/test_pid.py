import math
import numpy as np

from backend.pid import PID

def run_controller(pid: PID, r_seq, y_seq, dt):
    """Run controller over sequences and return output array."""
    u = []
    for r, y in zip(r_seq, y_seq):
        u.append(pid.step(r, y, dt))
    return np.array(u)


def test_proportional_only_linear_response():
    """Proportional-only: output should be constant and linear with error."""
    pid = PID(Kp=2.0, Ki=0.0, Kd=0.0, tau_d=0.05, u_min=-1e9, u_max=1e9)
    dt = 0.1
    r = np.ones(50)
    y = np.zeros(50)
    u = run_controller(pid, r, y, dt)
    assert np.allclose(u, 2.0, atol=1e-9)


def test_integral_only_accumulates_linearly_with_time():
    """Integral-only: output should increase linearly with time for constant error."""
    Ki = 0.5
    pid = PID(Kp=0.0, Ki=Ki, Kd=0.0, tau_d=0.05, u_min=-1e9, u_max=1e9)
    dt = 0.1
    N = 100
    r = np.ones(N)
    y = np.zeros(N)
    u = run_controller(pid, r, y, dt)
    expected_last = Ki * (N * dt)
    assert math.isclose(u[-1], expected_last, rel_tol=1e-6, abs_tol=1e-9)
    assert np.all(np.diff(u) > -1e-12)


def test_derivative_on_measurement_vs_on_error():
    """Derivative on measurement should not spike on setpoint step, but on error should."""
    dt = 0.05
    steps = 10
    r = np.ones(steps)
    y = np.zeros(steps)
    pid_dom = PID(Kp=0.0, Ki=0.0, Kd=1.0, tau_d=0.01, u_min=-1e9, u_max=1e9, derivative_on_measurement=True)
    u_dom = run_controller(pid_dom, r, y, dt)
    pid_doe = PID(Kp=0.0, Ki=0.0, Kd=1.0, tau_d=0.01, u_min=-1e9, u_max=1e9, derivative_on_measurement=False)
    u_doe = run_controller(pid_doe, r, y, dt)
    assert abs(u_doe[1]) > abs(u_dom[1]) + 1e-3


def test_saturation_and_anti_windup_back_calculation():
    """Integral should not wind up unbounded when output is saturated."""
    dt = 0.1
    N = 200
    r = np.full(N, 100.0)
    y = np.zeros(N)
    pid = PID(Kp=1.0, Ki=1.0, Kd=0.0, tau_d=0.05, u_min=0.0, u_max=10.0, Kb=1.0)
    u = run_controller(pid, r, y, dt)
    assert np.allclose(u[5:], 10.0, atol=1e-6)
    r2 = np.zeros(N)
    y2 = np.zeros(N)
    u2 = run_controller(pid, r2, y2, dt)
    assert u2[-1] < 0.5


def test_reset_initializes_states_and_supports_bumpless_u0():
    """Reset should clear states and support bumpless transfer to a given output."""
    pid = PID(Kp=0.0, Ki=1.0, Kd=0.0, tau_d=0.05, u_min=0.0, u_max=100.0)
    _ = run_controller(pid, r_seq=np.ones(20), y_seq=np.zeros(20), dt=0.1)
    assert pid.u_prev > 0.0
    pid.reset(u0=25.0)
    assert pid.integral == 0.0
    assert pid.d_state == 0.0
    assert pid.u_prev == 25.0


def test_derivative_filter_behaves_sensibly_with_noise():
    """Filtered derivative should not produce NaNs or explode with modest noise."""
    rng = np.random.default_rng(42)
    dt = 0.02
    steps = 500
    r = np.zeros(steps)
    y = rng.normal(0.0, 0.1, size=steps)
    pid = PID(Kp=0.0, Ki=0.0, Kd=2.0, tau_d=0.05, u_min=-1e9, u_max=1e9, derivative_on_measurement=True)
    u = run_controller(pid, r, y, dt)
    assert np.isfinite(u).all()
    assert np.var(u) < 100.0


def test_zero_gains_gives_zero_output():
    """All gains zero should produce zero output regardless of input."""
    pid = PID(Kp=0.0, Ki=0.0, Kd=0.0, tau_d=0.05, u_min=-1e9, u_max=1e9)
    r = np.ones(10)
    y = np.zeros(10)
    u = run_controller(pid, r, y, dt=0.1)
    assert np.allclose(u, 0.0, atol=1e-9)


def test_negative_gains():
    """Negative gains should produce negative output for positive error."""
    pid = PID(Kp=-2.0, Ki=-1.0, Kd=-0.5, tau_d=0.05, u_min=-1e9, u_max=1e9)
    r = np.ones(10)
    y = np.zeros(10)
    u = run_controller(pid, r, y, dt=0.1)
    assert np.all(u < 0)


def test_varying_dt():
    """Controller should handle varying time steps without error."""
    pid = PID(Kp=1.0, Ki=0.5, Kd=0.1, tau_d=0.05, u_min=-1e9, u_max=1e9)
    r = np.ones(5)
    y = np.zeros(5)
    dts = [0.01, 0.05, 0.1, 0.2, 0.5]
    u = []
    for i in range(5):
        u.append(pid.step(r[i], y[i], dts[i]))
    u = np.array(u)
    assert np.isfinite(u).all()


def test_extreme_tau_d():
    """Extreme tau_d values should not cause instability or NaNs."""
    pid1 = PID(Kp=0.0, Ki=0.0, Kd=1.0, tau_d=1e-8, u_min=-1e9, u_max=1e9)
    u1 = run_controller(pid1, np.zeros(10), np.linspace(0, 1, 10), dt=0.1)
    assert np.isfinite(u1).all()
    pid2 = PID(Kp=0.0, Ki=0.0, Kd=1.0, tau_d=1e6, u_min=-1e9, u_max=1e9)
    u2 = run_controller(pid2, np.zeros(10), np.linspace(0, 1, 10), dt=0.1)
    assert np.all(np.abs(u2) < 1.0)


def test_nonzero_initial_conditions():
    """Reset with nonzero initial output should set u_prev and not stick."""
    pid = PID(Kp=1.0, Ki=1.0, Kd=0.0, tau_d=0.05, u_min=-1e9, u_max=1e9)
    pid.reset(u0=10.0)
    assert pid.u_prev == 10.0
    u = pid.step(0.0, 0.0, 0.1)
    assert u != 10.0