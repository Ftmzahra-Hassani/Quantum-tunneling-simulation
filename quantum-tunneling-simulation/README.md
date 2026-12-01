# Quantum Tunneling Simulation

A one-dimensional computational study of a Gaussian wave packet incident on a rectangular potential barrier. The time-dependent Schrödinger equation is solved using the Crank–Nicolson method.

## Physics model

Dimensionless units are used: `hbar = 1`, `m = 1`.

\[
i\frac{\partial \psi}{\partial t}
= -\frac{1}{2}\frac{\partial^2\psi}{\partial x^2}+V(x)\psi
\]

The initial state is a normalized Gaussian wave packet. The potential is a rectangular barrier.

## Setup

```bash
python -m venv .venv
```

Activate it:

- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter from the project root:

```bash
jupyter notebook
```

Open `notebooks/quantum_tunneling_analysis.ipynb` and run the cells from top to bottom.

## Project structure

- `src/quantum_tunneling.py`: physical model, Crank–Nicolson solver, observables, analytical transmission.
- `notebooks/quantum_tunneling_analysis.ipynb`: documented scientific workflow and plots.
- `results/`: generated outputs.

## Important numerical notes

- The solver uses a finite spatial grid with zero Dirichlet boundary values.
- Keep the wave packet away from the boundaries during the simulation to avoid artificial reflections.
- Reflection and transmission should be measured after the outgoing packets are spatially separated.
- The stationary analytical transmission coefficient is not exactly the same as the transmission of a finite-bandwidth wave packet. The notebook includes an approximate energy-averaged reference.
- A proper research report should include convergence tests with respect to both `dx` and `dt`.

## Units

All quantities are dimensionless. This avoids mixing SI scales into the numerical solver. A future extension can restore physical units for a specific particle and length/energy scale.

## License

MIT
