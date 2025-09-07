class PID:
    def __init__(self, Kp, Ki, Kd, tau_d, u_min, u_max, Kb=1.0, derivative_on_measurement=True):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.tau_d = max(tau_d, 1e-6)  # prevent division by zero
        self.u_min = u_min
        self.u_max = u_max
        self.Kb = Kb
        self.dom = derivative_on_measurement
        self.reset()
    
    def reset(self, u0 = 0.0):
        self.integral = 0.0
        self.d_state = 0.0
        self.e_prev = 0.0
        self.y_prev = 0.0
        self.u_prev = u0
    
    def step(self, sp, y, dt):
        e = sp - y

        # Integral
        self.integral += e * dt

        # Derivative w/ first-order filter
        if self.dom:
            dy = (y - self.y_prev) / dt
            alpha = dt / (self.tau_d + dt)
            self.d_state += alpha * (self.Kd * (-dy) - self.d_state)
            d_term = self.d_state
        else:
            de = (e - self.e_prev) / dt
            alpha = dt / (self.tau_d + dt)
            self.d_state += alpha * (self.Kd * de - self.d_state)
            d_term = self.d_state

        u_unsat = self.Kp * e + self.Ki * self.integral + d_term

        # Saturation
        u_sat = max(self.u_min, min(self.u_max, u_unsat))

        # Anti-windup
        aw = self.Kb * (u_sat - u_unsat)
        self.integral += aw * dt

        self.e_prev = e
        self.y_prev = y
        self.u_prev = u_sat

        return u_sat
