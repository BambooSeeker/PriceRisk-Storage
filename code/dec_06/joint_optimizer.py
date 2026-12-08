"""CVaR and deterministic incremental price feedback in one physical problem."""
from __future__ import annotations

import cvxpy as cp
import numpy as np


def cvar_loss(losses, alpha=.95):
    values = np.sort(np.asarray(losses, float))[::-1]
    mass = len(values)*(1-alpha)
    count = int(np.floor(mass))
    extra = mass-count
    return float((values[:count].sum() + (extra*values[count] if extra > 1e-12 else 0.))/mass)


def profits(schedule, samples, delta):
    net = schedule["discharge_mw"]-schedule["charge_mw"]
    return np.asarray(samples)@net + np.dot(delta, net) - 5.*np.sum(
        schedule["charge_mw"]+schedule["discharge_mw"])


def objective(schedule, samples, delta, risk_weight):
    values = profits(schedule, samples, delta)
    return float(values.mean()-risk_weight*cvar_loss(-values))


def solve_quadratic(samples, intercept, slope, risk_weight, center=None, radius=1.):
    """Solve in 1 MW units; deterministic impact enters both mean and CVaR."""
    samples = np.asarray(samples, float)
    count, horizon = samples.shape
    intercept, slope = np.asarray(intercept, float), np.asarray(slope, float)
    if np.any(slope > 1e-9):
        raise ValueError("Local response slopes must be nonpositive")
    center = np.zeros(horizon) if center is None else np.asarray(center, float)
    charge, discharge = cp.Variable(horizon, nonneg=True), cp.Variable(horizon, nonneg=True)
    soc, mode = cp.Variable(horizon+1), cp.Variable(horizon, boolean=True)
    net = discharge-charge
    constraints = [charge <= mode, discharge <= 1-mode,
        soc[0] == 0., soc[-1] == 0., soc >= 0., soc <= 1.,
        soc[1:] == soc[:-1]+.95*charge-discharge/.95,
        net-center <= radius, center-net <= radius]
    deterministic = cp.sum(cp.multiply(slope, cp.square(net)) + cp.multiply(intercept, net))
    deterministic -= 5.*cp.sum(charge+discharge)
    expression = samples.mean(0)@net + (1+risk_weight)*deterministic
    if risk_weight:
        eta = cp.Variable()
        excess = cp.Variable(count, nonneg=True)
        constraints.append(excess >= -samples@net-eta)
        expression -= risk_weight*(eta+cp.sum(excess)/(.05*count))
    problem = cp.Problem(cp.Maximize(expression/100.), constraints)
    problem.solve(solver="ECOS_BB", verbose=False, mi_max_iters=20000,
                  abstol=1e-8, reltol=1e-8, feastol=1e-8,
                  mi_abs_eps=1e-7, mi_rel_eps=1e-7)
    if problem.status != cp.OPTIMAL or charge.value is None:
        raise RuntimeError(f"Mixed-integer quadratic solver: {problem.status}")
    c, d, s = np.maximum(charge.value, 0.), np.maximum(discharge.value, 0.), np.asarray(soc.value[1:])
    residual = max(float(np.max(c*d)), float(np.max(np.abs(s-np.r_[0., s[:-1]]-.95*c+d/.95))),
                   abs(s[-1]), max(0., s.max()-1), max(0., -s.min()))
    if residual > 2e-5:
        raise RuntimeError(f"Quadratic solver physical residual: {residual}")
    return dict(charge_mw=c, discharge_mw=d, soc_mwh=s,
                solver_status=problem.status, physical_residual=residual,
                objective_eur=float(expression.value), solver_seconds=problem.solver_stats.solve_time)


def nonlinear_bid(samples, delta_function, risk_weight, initial, max_iter=200):
    """Trust-region local search, preserving the best feasible incumbent."""
    horizon = samples.shape[1]
    zero = dict(charge_mw=np.zeros(horizon), discharge_mw=np.zeros(horizon), soc_mwh=np.zeros(horizon))
    initial_value = objective(initial, samples, delta_function(initial["discharge_mw"]-initial["charge_mw"]), risk_weight)
    zero_value = objective(zero, samples, delta_function(np.zeros(horizon)), risk_weight)
    best = initial if initial_value >= zero_value else zero
    best_value = max(initial_value, zero_value)
    radius, traces = .25, []
    converged = False
    for iteration in range(max_iter):
        x0 = best["discharge_mw"]-best["charge_mw"]
        delta0 = delta_function(x0)
        step = 1e-4
        slope = np.minimum((delta_function(x0+step)-delta_function(x0-step))/(2*step), 0.)
        candidate = solve_quadratic(samples, delta0-slope*x0, slope,
                                    risk_weight, center=x0, radius=radius)
        x1 = candidate["discharge_mw"]-candidate["charge_mw"]
        predicted_gain = candidate["objective_eur"]-best_value
        candidate_value = objective(candidate, samples, delta_function(x1), risk_weight)
        actual_gain = candidate_value-best_value
        ratio = actual_gain/max(predicted_gain, 1e-10) if predicted_gain > 1e-8 else 0.
        accepted = actual_gain > 1e-7
        traces.append(dict(iteration=iteration+1, radius=radius,
            incumbent_objective=best_value, candidate_objective=candidate_value,
            predicted_gain=predicted_gain, actual_gain=actual_gain, ratio=ratio, accepted=accepted))
        if accepted:
            best, best_value = candidate, candidate_value
        if predicted_gain <= 1e-5 or (accepted and actual_gain < 1e-5 and predicted_gain < 1e-4):
            converged = True
            break
        if ratio < .1:
            radius *= .5
        elif ratio > .75 and np.max(np.abs(x1-x0)) > .8*radius:
            radius = min(2*radius, 1.)
        if radius < 1e-3:
            converged = True
            break
    result = dict(best)
    result["trust_converged"] = converged
    result["objective_eur"] = best_value
    return result, traces
