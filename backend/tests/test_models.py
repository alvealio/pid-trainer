from backend.models import SimRequest, SimResponse, IMCRequest, IMCResponse

def test_sim_request_defaults():
    """SimRequest should set defaults and accept overrides."""
    req = SimRequest(Kp=1.0, Ki=2.0, Kd=0.5)
    assert req.Kp == 1.0
    assert req.Ki == 2.0
    assert req.Kd == 0.5
    assert req.tau_d == 0.05
    assert req.model == "FOPDT"
    assert req.uMin == 0.0
    assert req.uMax == 100.0

def test_sim_response_serialization():
    """SimResponse should serialize lists and meta dict."""
    resp = SimResponse(
        time=[0.0, 0.1, 0.2],
        y=[1.0, 1.1, 1.2],
        u=[0.0, 0.5, 1.0],
        sp=[1.0, 1.0, 1.0],
        meta={"foo": "bar"}
    )
    data = resp.model_dump()
    assert data["meta"]["foo"] == "bar"
    assert isinstance(data["y"], list)

def test_imc_request_and_response():
    """IMCRequest and IMCResponse should accept and serialize values."""
    req = IMCRequest(K=1.0, tau=2.0, theta=0.5, lamb=1.0)
    assert req.form == "PID"
    resp = IMCResponse(Kp=1.0, Ki=0.5, Kd=0.1)
    assert resp.Kd == 0.1