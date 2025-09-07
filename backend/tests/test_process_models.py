import numpy as np
from backend.process_models import DeadTimeBuffer, fopdt, sopdt, integrator

def test_dead_time_buffer_zero_delay():
    """DeadTimeBuffer with zero delay should return input immediately."""
    dtb = DeadTimeBuffer(delay_s=0.0, dt=0.1)
    assert dtb.push(42.0) == 42.0

def test_dead_time_buffer_with_delay():
    """DeadTimeBuffer should delay output by correct number of steps."""
    dtb = DeadTimeBuffer(delay_s=0.3, dt=0.1)
    vals = [1, 2, 3, 4]
    outs = [dtb.push(v) for v in vals]
    # First three outputs should be 0.0 (buffered), then 1
    assert outs[:3] == [0.0, 0.0, 0.0]
    assert outs[3] == 1

def test_fopdt_response():
    """fopdt should compute correct derivative."""
    u, y, K, tau = 2.0, 1.0, 3.0, 4.0
    dydt = fopdt(u, y, K, tau)
    expected = (-y + K*u) / tau
    assert np.isclose(dydt, expected)

def test_sopdt_response():
    """sopdt should compute correct second-order derivatives."""
    u, x, K, tau1, tau2 = 1.0, np.array([2.0, 0.5]), 2.0, 3.0, 4.0
    dx = sopdt(u, x, K, tau1, tau2)
    # dx[0] should be ydot, dx[1] should be yddot
    assert np.isclose(dx[0], 0.5)
    denom = tau1 * tau2
    expected_yddot = (-(tau1 + tau2)*x[1] - x[0] + K*u) / denom
    assert np.isclose(dx[1], expected_yddot)

def test_integrator_response():
    """Integrator should return K*u."""
    u, y, K = 2.0, 1.0, 3.0
    dydt = integrator(u, y, K)
    assert np.isclose(dydt, K*u)