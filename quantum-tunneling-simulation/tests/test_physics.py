import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quantum_tunneling import (
    gaussian_wave_packet, analytic_transmission, SimulationConfig,
    make_grid, rectangular_barrier
)


def test_gaussian_is_normalized():
    x = np.linspace(-50, 50, 2001)
    psi = gaussian_wave_packet(x, x0=-10, sigma=3, k0=1)
    assert abs(np.trapz(np.abs(psi)**2, x) - 1.0) < 1e-10


def test_transmission_is_between_zero_and_one():
    values = analytic_transmission(
        np.array([0.2, 0.5, 0.9, 1.2]), 0.8, 2.0
    )
    assert np.all(values >= 0)
    assert np.all(values <= 1)


def test_barrier_shape():
    config = SimulationConfig()
    x, _ = make_grid(config)
    v = rectangular_barrier(x, 0.8, 0.0, 2.0)
    assert np.max(v) == 0.8
    assert np.min(v) == 0.0
