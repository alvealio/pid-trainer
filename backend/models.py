from pydantic import BaseModel
from typing import Literal, Optional

class SimRequest(BaseModel):
    # Controller
    Kp: float
    Ki: float  # 1/s
    Kd: float  # s
    tau_d: float = 0.05      # derivative filter time constant
    uMin: float = 0.0
    uMax: float = 100.0
    Kb: float = 1.0          # anti-windup back-calculation gain
    dom: bool = True         # derivative on measurement

    # Process
    model: Literal["FOPDT", "SOPDT", "INTEGRATOR"] = "FOPDT"
    K: float = 1.0
    tau: float = 5.0
    tau2: float = 1.5        # used for SOPDT
    dead_time: float = 0.5
    noise_std: float = 0.0

    # Scenario
    sp: float = 1.0
    load_step: float = 0.0
    load_at: float = 10.0
    t_end: float = 50.0
    dt: float = 0.05

class SimResponse(BaseModel):
    time: list[float]
    y: list[float]
    u: list[float]
    sp: list[float]
    meta: dict

class IMCRequest(BaseModel):
    # FOPDT IMC tuner
    K: float
    tau: float
    theta: float     # dead time
    lamb: float      # closed-loop aggressiveness (bigger = slower)
    form: Literal["PI", "PID"] = "PID"

class IMCResponse(BaseModel):
    Kp: float
    Ki: float
    Kd: float