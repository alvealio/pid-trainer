import numpy as np
from types import SimpleNamespace
from backend.simulate import run_sim

def test_run_sim_fopdt_basic():
    """run_sim should simulate FOPDT and return arrays of correct shape."""
    req = SimpleNamespace(
        t_end=1.0, dt=0.1, sp=1.0, dead_time=0.0, Kp=1.0, Ki=0.0, Kd=0.0,
        tau_d=0.05, uMin=-10, uMax=10, Kb=1.0, dom=True,
        model="FOPDT", K=1.0, tau=1.0, tau2=1.0,
        load_at=100.0, load_step=0.0, noise_std=0.0
    )
    t, y, u, sp = run_sim(req)
    assert t.shape == y.shape == u.shape == sp.shape
    assert np.all(np.isfinite(y))

def test_run_sim_sopdt_basic():
    """run_sim should simulate SOPDT and return arrays of correct shape."""
    req = SimpleNamespace(
        t_end=1.0, dt=0.1, sp=1.0, dead_time=0.0, Kp=1.0, Ki=0.0, Kd=0.0,
        tau_d=0.05, uMin=-10, uMax=10, Kb=1.0, dom=True,
        model="SOPDT", K=1.0, tau=1.0, tau2=2.0,
        load_at=100.0, load_step=0.0, noise_std=0.0
    )
    t, y, u, sp = run_sim(req)
    assert t.shape == y.shape == u.shape == sp.shape
    assert np.all(np.isfinite(y))

def test_run_sim_integrator_basic():
    """run_sim should simulate integrator and return arrays of correct shape."""
    req = SimpleNamespace(
        t_end=1.0, dt=0.1, sp=1.0, dead_time=0.0, Kp=1.0, Ki=0.0, Kd=0.0,
        tau_d=0.05, uMin=-10, uMax=10, Kb=1.0, dom=True,
        model="INTEGRATOR", K=1.0, tau=1.0, tau2=1.0,
        load_at=100.0, load_step=0.0, noise_std=0.0
    )
    t, y, u, sp = run_sim(req)
    assert t.shape == y.shape == u.shape == sp.shape
    assert np.all(np.isfinite(y))

def test_run_sim_with_noise():
    """run_sim should add noise if noise_std > 0."""
    req = SimpleNamespace(
        t_end=1.0, dt=0.1, sp=1.0, dead_time=0.0, Kp=1.0, Ki=0.0, Kd=0.0,
        tau_d=0.05, uMin=-10, uMax=10, Kb=1.0, dom=True,
        model="FOPDT", K=1.0, tau=1.0, tau2=1.0,
        load_at=100.0, load_step=0.0, noise_std=1.0
    )
    t, y, u, sp = run_sim(req)
    # Should be some variance in y due to noise
    assert np.var(y) > 0