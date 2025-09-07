from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from backend.models import SimRequest, SimResponse, IMCRequest, IMCResponse
from .simulate import run_sim
import pandas as pd
import io

app = FastAPI(title="PID Trainer API", version="0.1.0")

# CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "PID Trainer API"}

@app.post("/simulate", response_model=SimResponse)
def simulate(req: SimRequest):
    t, y, u, sp = run_sim(req)
    return SimResponse(
        time=t.tolist(),
        y=y.tolist(),
        u=u.tolist(),
        sp=sp.tolist(),
        meta={"model": req.model, "dt": req.dt}
    )

@app.post("/export")
def export_csv(req: SimRequest):
    t, y, u, sp = run_sim(req)
    df = pd.DataFrame({"time": t, "y": y, "u": u, "sp": sp})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=pid_sim.csv"}
    )

@app.post("/tune", response_model=IMCResponse)
def tune_imc(req: IMCRequest):
    # IMC for FOPDT: G(s)=K*exp(-θs)/(τs+1)
    # PI: Kc = (τ/(K*(λ+θ))), Ti = min(τ, 4*(λ+θ))
    # PID (with filter): Kc = ( (τ+θ/2) / (K*(λ+θ/2)) ), Ti = min(τ+θ/2, 4*(λ+θ/2)), Td = τ*θ/(2*(τ+θ/2))
    K, tau, theta, lam = req.K, req.tau, req.theta, req.lamb
    if req.form == "PI":
        Kc = tau / (K * (lam + theta))
        Ti = min(tau, 4.0*(lam + theta))
        return IMCResponse(Kp=Kc, Ki=Kc/Ti, Kd=0.0)
    else:
        num = (tau + theta/2.0)
        den = (lam + theta/2.0)
        Kc = num / (K * den)
        Ti = min(tau + theta/2.0, 4.0*den)
        Td = tau * theta / max(2.0*(tau + theta/2.0), 1e-6)
        return IMCResponse(Kp=Kc, Ki=Kc/Ti, Kd=Td)