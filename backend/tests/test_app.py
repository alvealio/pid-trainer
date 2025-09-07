from fastapi.testclient import TestClient
from backend.app import app  # adjust if your FastAPI app is named differently

def test_root_endpoint():
    """Root endpoint should return 200."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200

def test_sim_endpoint():
    """Sim endpoint should accept SimRequest and return SimResponse."""
    client = TestClient(app)
    payload = {
        "Kp": 1.0, "Ki": 0.5, "Kd": 0.1,
        "tau_d": 0.05, "uMin": 0.0, "uMax": 10.0, "Kb": 1.0, "dom": True,
        "model": "FOPDT", "K": 1.0, "tau": 2.0, "tau2": 1.0, "dead_time": 0.0, "noise_std": 0.0,
        "sp": 1.0, "load_step": 0.0, "load_at": 10.0, "t_end": 1.0, "dt": 0.1
    }
    response = client.post("/sim", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "time" in data and "y" in data and "u" in data and "sp" in data

def test_imc_endpoint():
    """IMC endpoint should accept IMCRequest and return IMCResponse."""
    client = TestClient(app)
    payload = {
        "K": 1.0, "tau": 2.0, "theta": 0.5, "lamb": 1.0, "form": "PID"
    }
    response = client.post("/tune/imc", json=payload)  # <-- updated path
    assert response.status_code == 200
    data = response.json()
    assert "Kp" in data and "Ki" in data and "Kd" in data