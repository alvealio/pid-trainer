import numpy as np
from collections import deque

class DeadTimeBuffer:
    def __init__(self, delay_s: float, dt: float):
        n = max(0, int(round(delay_s / dt)))
        self.buf = deque([0.0]*n, maxlen=n)
        self.n = n
    def push(self, val: float):
        if self.n == 0:
            return val
        self.buf.append(val)
        return self.buf[0]

def fopdt(u, y, K, tau):
    # dy/dt = (-y + K*u)/tau
    return ( -y + K*u ) / max(tau, 1e-9)

def sopdt(u, x, K, tau1, tau2):
    # x = [y, ydot];  yddot = ( - (tau1 + tau2)*ydot - y + K*u ) / (tau1*tau2)
    y, ydot = x
    denom = max(tau1*tau2, 1e-9)
    yddot = ( - (tau1 + tau2)*ydot - y + K*u ) / denom
    return np.array([ydot, yddot])

def integrator(u, y, K):
    # dy/dt = K*u
    return K*u