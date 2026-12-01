
import numpy as np
from src.config import Battery

def step(s, p_cmd, b: Battery):
    p = float(np.clip(p_cmd, -b.P, b.P))
    if p > 0:
        p = min(p, (b.smax - s) / (b.eta_c * b.dt))
        s2 = s + b.eta_c * p * b.dt
    else:
        p = max(p, -(s - b.smin) * b.eta_d / b.dt)
        s2 = s + p * b.dt / b.eta_d
    return p, s2

def step_cost(p, load, pv, price, sell, b: Battery):
    net = load - pv + p
    imp, exp = max(net, 0.0), max(-net, 0.0)
    return (price * imp - sell * exp + b.kappa * abs(p)) * b.dt, imp, exp
