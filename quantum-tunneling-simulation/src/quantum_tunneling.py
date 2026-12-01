"""
Quantum tunneling simulator (1D) using the Crank–Nicolson method.

Dimensionless units are used: hbar = 1 and particle mass m = 1.
The Hamiltonian is H = -(1/2) d²/dx² + V(x).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import splu


@dataclass
class SimulationConfig:
    x_min: float = -80.0
    x_max: float = 80.0
    nx: int = 1601
    dt: float = 0.02
    n_steps: int = 2500
    x0: float = -25.0
    sigma: float = 4.0
    k0: float = 1.0
    barrier_height: float = 0.8
    barrier_left: float = 0.0
    barrier_width: float = 2.0
    save_every: int = 50


def make_grid(config: SimulationConfig):
    """Create the spatial grid and spacing."""
    x = np.linspace(config.x_min, config.x_max, config.nx)
    dx = x[1] - x[0]
    return x, dx


def rectangular_barrier(x, height: float, left: float, width: float):
    """Return a rectangular potential barrier."""
    right = left + width
    return np.where((x >= left) & (x <= right), height, 0.0)


def gaussian_wave_packet(x, x0: float, sigma: float, k0: float):
    """Normalized Gaussian wave packet moving initially toward +x."""
    psi = np.exp(-((x - x0) ** 2) / (4.0 * sigma**2)) * np.exp(1j * k0 * x)
    norm = np.sqrt(np.trapz(np.abs(psi) ** 2, x))
    return psi / norm


def build_crank_nicolson_solver(x, dx, dt, potential):
    """
    Build sparse matrices for:
      (I + i dt H/2) psi[n+1] = (I - i dt H/2) psi[n]
    Dirichlet boundary values are zero; only interior grid points are evolved.
    """
    n = len(x) - 2
    main = np.full(n, 1.0 / dx**2)
    off = np.full(n - 1, -0.5 / dx**2)
    kinetic = diags([off, main, off], [-1, 0, 1], format="csc")
    v = diags(potential[1:-1], 0, format="csc")
    hamiltonian = kinetic + v

    identity = eye(n, format="csc", dtype=complex)
    a_matrix = identity + 0.5j * dt * hamiltonian
    b_matrix = identity - 0.5j * dt * hamiltonian
    solver = splu(a_matrix)
    return solver, b_matrix


def evolve(config: SimulationConfig):
    """Run the time evolution and return snapshots and diagnostics."""
    x, dx = make_grid(config)
    potential = rectangular_barrier(
        x, config.barrier_height, config.barrier_left, config.barrier_width
    )
    psi = gaussian_wave_packet(x, config.x0, config.sigma, config.k0)

    solver, b_matrix = build_crank_nicolson_solver(
        x, dx, config.dt, potential
    )

    snapshots = [psi.copy()]
    times = [0.0]
    norm_history = [np.trapz(np.abs(psi) ** 2, x)]

    for step in range(1, config.n_steps + 1):
        interior = psi[1:-1]
        psi_next = solver.solve(b_matrix @ interior)
        psi = np.zeros_like(psi, dtype=complex)
        psi[1:-1] = psi_next

        if step % config.save_every == 0 or step == config.n_steps:
            snapshots.append(psi.copy())
            times.append(step * config.dt)
            norm_history.append(np.trapz(np.abs(psi) ** 2, x))

    return {
        "x": x,
        "potential": potential,
        "times": np.asarray(times),
        "snapshots": np.asarray(snapshots),
        "norm_history": np.asarray(norm_history),
        "config": config,
    }


def transmission_reflection(x, psi, barrier_left, barrier_width):
    """
    Estimate transmitted/reflected probabilities after the packet separates.
    Integrate to the right/left of the barrier. This is meaningful only once
    the reflected and transmitted packets are spatially separated.
    """
    barrier_right = barrier_left + barrier_width
    density = np.abs(psi) ** 2
    reflected = np.trapz(density[x < barrier_left], x[x < barrier_left])
    transmitted = np.trapz(density[x > barrier_right], x[x > barrier_right])
    inside = np.trapz(
        density[(x >= barrier_left) & (x <= barrier_right)],
        x[(x >= barrier_left) & (x <= barrier_right)]
    )
    return {
        "reflection": float(reflected),
        "transmission": float(transmitted),
        "inside_barrier": float(inside),
        "total": float(np.trapz(density, x)),
    }


def analytic_transmission(energy, barrier_height, barrier_width):
    """
    Exact transmission probability for a stationary plane wave incident on
    a rectangular barrier, with hbar=m=1. Supports E below and above V0.
    """
    energy = np.asarray(energy, dtype=float)
    result = np.ones_like(energy)
    valid = energy > 0
    below = valid & (energy < barrier_height)
    above = valid & (energy > barrier_height)
    equal = valid & np.isclose(energy, barrier_height, rtol=1e-10, atol=1e-12)

    if barrier_height <= 0 or barrier_width < 0:
        raise ValueError("Barrier height must be positive and width non-negative.")

    if np.any(below):
        e = energy[below]
        kappa = np.sqrt(2.0 * (barrier_height - e))
        denominator = 1.0 + (
            barrier_height**2 * np.sinh(kappa * barrier_width)**2
            / (4.0 * e * (barrier_height - e))
        )
        result[below] = 1.0 / denominator

    if np.any(above):
        e = energy[above]
        q = np.sqrt(2.0 * (e - barrier_height))
        denominator = 1.0 + (
            barrier_height**2 * np.sin(q * barrier_width)**2
            / (4.0 * e * (e - barrier_height))
        )
        result[above] = 1.0 / denominator

    if np.any(equal):
        result[equal] = 1.0 / (1.0 + barrier_height * barrier_width**2 / 2.0)

    return float(result) if result.ndim == 0 else result


def gaussian_energy_averaged_transmission(k0, sigma, barrier_height, barrier_width):
    """
    Approximate the plane-wave transmission averaged over the initial
    Gaussian packet's momentum probability distribution.
    For psi ~ exp[-(x-x0)^2/(4 sigma^2)] exp(i k0 x),
    momentum standard deviation is 1/(2 sigma).
    """
    sigma_k = 1.0 / (2.0 * sigma)
    k = np.linspace(max(1e-6, k0 - 7*sigma_k), k0 + 7*sigma_k, 4000)
    momentum_weight = np.exp(-2.0 * sigma**2 * (k - k0)**2)
    energy = 0.5 * k**2
    t_values = analytic_transmission(energy, barrier_height, barrier_width)
    return float(np.trapz(momentum_weight * t_values, k) /
                 np.trapz(momentum_weight, k))
