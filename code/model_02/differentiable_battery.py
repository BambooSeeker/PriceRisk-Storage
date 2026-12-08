"""Differentiable convex battery dispatch used by MODEL-02 training."""

from __future__ import annotations

import torch
from qpth.qp import QPFunction


def _qp_matrices(
    horizon: int,
    batch_size: int,
    mask: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    power_mw: float,
    energy_mwh: float,
    charge_efficiency: float,
    discharge_efficiency: float,
    regularization: float,
) -> tuple[torch.Tensor, ...]:
    n_state = horizon + 1
    n_variables = 2 * horizon + n_state
    charge = slice(0, horizon)
    discharge = slice(horizon, 2 * horizon)
    state = slice(2 * horizon, n_variables)

    q_matrix = torch.eye(n_variables, dtype=dtype, device=device) * regularization
    q_matrix = q_matrix.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    identity = torch.eye(n_variables, dtype=dtype, device=device)
    joint = torch.zeros((horizon, n_variables), dtype=dtype, device=device)
    joint[:, charge] = torch.eye(horizon, dtype=dtype, device=device)
    joint[:, discharge] = torch.eye(horizon, dtype=dtype, device=device)
    inequality = torch.cat((-identity, identity, joint), dim=0)
    inequality = inequality.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    valid = mask.to(dtype)
    state_upper = torch.zeros((batch_size, n_state), dtype=dtype, device=device)
    valid_counts = mask.sum(dim=1).to(torch.long)
    for row, count in enumerate(valid_counts.tolist()):
        state_upper[row, : count + 1] = energy_mwh
    upper = torch.cat(
        (valid * power_mw, valid * power_mw, state_upper), dim=1
    )
    inequality_rhs = torch.cat(
        (torch.zeros_like(upper), upper, valid * power_mw), dim=1
    )

    equality = torch.zeros((horizon + 2, n_variables), dtype=dtype, device=device)
    equality[0, state.start] = 1.0
    for period in range(horizon):
        row = period + 1
        equality[row, state.start + period + 1] = 1.0
        equality[row, state.start + period] = -1.0
        equality[row, charge.start + period] = -charge_efficiency
        equality[row, discharge.start + period] = 1.0 / discharge_efficiency
    equality[-1, state.stop - 1] = 1.0
    equality = equality.unsqueeze(0).expand(batch_size, -1, -1).contiguous()
    equality_rhs = torch.zeros(
        (batch_size, horizon + 2), dtype=dtype, device=device
    )
    return q_matrix, inequality, inequality_rhs, equality, equality_rhs


def differentiable_dispatch(
    prices: torch.Tensor,
    mask: torch.Tensor,
    degradation_cost: float,
    power_mw: float = 1.0,
    energy_mwh: float = 1.0,
    charge_efficiency: float = 0.95,
    discharge_efficiency: float = 0.95,
    regularization: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve a batched, strongly convex relaxation of physical battery dispatch."""
    if prices.ndim != 2 or mask.shape != prices.shape:
        raise ValueError("prices and mask must have shape (batch, horizon)")
    if not torch.isfinite(prices).all() or regularization <= 0:
        raise ValueError("prices must be finite and regularization must be positive")
    batch_size, horizon = prices.shape
    dtype, device = prices.dtype, prices.device
    q_matrix, inequality, inequality_rhs, equality, equality_rhs = _qp_matrices(
        horizon, batch_size, mask, dtype, device, power_mw, energy_mwh,
        charge_efficiency, discharge_efficiency, regularization,
    )
    linear = torch.cat(
        (
            prices + float(degradation_cost),
            -prices + float(degradation_cost),
            torch.zeros((batch_size, horizon + 1), dtype=dtype, device=device),
        ),
        dim=1,
    )
    solution = QPFunction(verbose=False, check_Q_spd=False)(
        q_matrix, linear, inequality, inequality_rhs, equality, equality_rhs
    )
    return solution[:, :horizon], solution[:, horizon:2 * horizon], solution[:, 2 * horizon:]


def battery_decision_loss(
    predicted_prices: torch.Tensor,
    realised_prices: torch.Tensor,
    mask: torch.Tensor,
    degradation_cost: float,
    **battery_kwargs,
) -> torch.Tensor:
    """Mean daily regret relative to the realised-price battery dispatch."""
    charge, discharge, _ = differentiable_dispatch(
        predicted_prices, mask, degradation_cost, **battery_kwargs
    )
    oracle_charge, oracle_discharge, _ = differentiable_dispatch(
        realised_prices.detach(), mask, degradation_cost, **battery_kwargs
    )
    valid = mask.to(predicted_prices.dtype)
    realised_profit = (
        realised_prices * (discharge - charge)
        - float(degradation_cost) * (charge + discharge)
    ) * valid
    oracle_profit = (
        realised_prices * (oracle_discharge - oracle_charge)
        - float(degradation_cost) * (oracle_charge + oracle_discharge)
    ) * valid
    realised_profit = realised_profit.sum(dim=1)
    oracle_profit = oracle_profit.sum(dim=1).detach()
    scale = oracle_profit.abs().clamp_min(0.1)
    return ((oracle_profit - realised_profit) / scale).mean()
