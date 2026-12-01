
import numpy as np
import pandas as pd
from src import battery as bat
from src import lp
from src.config import Battery


def v_term_of(df):
    return float(df["price"].mean())

def metrics(df, p, s_final, b: Battery, v_term):
    p = np.asarray(p)
    net = df["load"].values - df["pv"].values + p
    imp, exp = np.maximum(net, 0), np.maximum(-net, 0)
    energy = (df["price"].values * imp - df["sell"].values * exp).sum() * b.dt
    deg = b.kappa * np.abs(p).sum() * b.dt
    cost = energy + deg
    adj = cost - v_term * (s_final - b.s0)
    return dict(cost=cost, energy_cost=energy, deg_cost=deg, adj_cost=adj,
                self_consumption=1 - exp.sum() / max(df["pv"].sum(), 1e-9),
                cycles=np.abs(p).sum() * b.dt / (2 * b.E))


def run_no_battery(df, b):
    return np.zeros(len(df)), b.s0


def run_rule(df, b: Battery):
    pr = df["price"].values
    pmin, pmax, pmed = pr.min(), pr.max(), np.median(pr)
    lo, hi = 0.5 * (pmin + pmed), 0.5 * (pmed + pmax)
    s, out = b.s0, []
    for t in range(len(df)):
        net = df["load"].values[t] - df["pv"].values[t]
        if net < 0:
            cmd = -net                         
        elif pr[t] >= hi:
            cmd = -min(net, b.P)                
        elif pr[t] <= lo:
            cmd = b.P                          
        else:
            cmd = 0.0
        p, s = bat.step(s, cmd, b)
        out.append(p)
    return np.array(out), s


def run_oracle(df, b: Battery, v_term):
    r = lp.solve_lp(df["load"].values, df["pv"].values, df["price"].values, df["sell"].values,
                    b, b.s0, v_term)
    return r["p"], r["s"][-1]


def run_mpc(df, b: Battery, v_term, H=24, perfect=False):
    lh = df["load"].values if perfect else df["load_hat"].values
    ph = df["pv"].values if perfect else df["pv_hat"].values
    pr, sl = df["price"].values, df["sell"].values
    T, s, out = len(df), b.s0, []
    for t in range(T):
        w = slice(t, min(t + H, T))
        r = lp.solve_lp(lh[w], ph[w], pr[w], sl[w], b, s, v_term)
        p, s = bat.step(s, r["p"][0], b)
        out.append(p)
    return np.array(out), s


def evaluate_all(df, b: Battery, H=24):
    v = v_term_of(df)
    runs = {
        "no_battery": run_no_battery(df, b),
        "rule": run_rule(df, b),
        "mpc_forecast": run_mpc(df, b, v, H, perfect=False),
        "mpc_perfect": run_mpc(df, b, v, H, perfect=True),
        "lp_oracle": run_oracle(df, b, v),
    }
    res = {k: metrics(df, p, sf, b, v) for k, (p, sf) in runs.items()}
    out = pd.DataFrame(res).T
    base, orc = out.loc["no_battery", "adj_cost"], out.loc["lp_oracle", "adj_cost"]
    out["saving_ratio_vs_LP"] = (base - out["adj_cost"]) / max(base - orc, 1e-9)
    return out, runs
