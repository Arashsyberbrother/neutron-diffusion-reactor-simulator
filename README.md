# 1D Neutron Diffusion Reactor Simulator

[![CI](https://github.com/Arashsyberbrother/neutron-diffusion-reactor-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/Arashsyberbrother/neutron-diffusion-reactor-simulator/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Solves the steady-state, one-energy-group 1D neutron diffusion eigenvalue problem ($-D\phi'' + \Sigma_a \phi = \frac{1}{k_{\text{eff}}}\nu\Sigma_f \phi$) for homogeneous bare and heterogeneous reflected slab cores using finite differences, harmonic interface diffusion coefficients, TDMA, and power iteration. Verified against the analytical bare-slab solution ($0.44\text{ pcm}$ error at $N=100$) with 2nd-order spatial convergence ($p = 2.000$).

## Key Results

![Heterogeneous Core-Reflector Flux and Power](results/figures/core_reflector_flux.png)

| Benchmark / Quantity | Value | Notes |
| :--- | :---: | :--- |
| **Homogeneous analytical $k_{\text{eff}}$** | `1.19121585` | $L=100\text{ cm}$, $D=1.0$, $\Sigma_a=0.02$, $\nu\Sigma_f=0.025$ |
| **Homogeneous numerical $k_{\text{eff}}$ ($N=100$)** | `1.19122027` | Error: $+4.41\times 10^{-6}$ ($0.44\text{ pcm}$) |
| **Spatial convergence order ($N \in [20, 640]$)** | `p = 2.000` | Matches $\mathcal{O}(\Delta x^2)$ ($R^2 = 1.0000$) |
| **Bare vs. reflected $k_{\text{eff}}$ ($80\text{ cm}$ fuel)** | `1.09012` → `1.13654` | Reflector savings $\Delta k = +0.04641$ ($+4641.1\text{ pcm}$) |
| **Core power peaking ($P_{\text{peak}}/\bar{P}$)** | `1.5708` → `1.2251` | 22.0% reduction with $20\text{ cm}$ reflectors |
| **Critical fuel thickness ($T_{\text{crit}}$)** | `24.9658 cm` | $k_{\text{eff}}(T_{\text{crit}}) = 0.99999873$ ($0.13\text{ pcm}$ residual) |

## Setup & Usage

```bash
git clone https://github.com/Arashsyberbrother/neutron-diffusion-reactor-simulator.git
cd neutron-diffusion-reactor-simulator
pip install -e .
```

Run tests and CLI commands:

```bash
# Run test suite (45 tests)
pytest

# Run all benchmarks and generate figures/tables
python -m neutron_diffusion.cli all

# Individual studies
python -m neutron_diffusion.cli baseline --cells 100 --length 100.0
python -m neutron_diffusion.cli convergence --cells 20 40 80 160 320 640
python -m neutron_diffusion.cli heterogeneous --cells 1200
python -m neutron_diffusion.cli reflector
python -m neutron_diffusion.cli critical-thickness
```

## Documentation

- [Neutron diffusion theory & analytical benchmark](docs/theory.md)
- [Finite-difference discretization & TDMA solver](docs/numerical_methods.md)

## Limitations & Notes

- **1D & one-group assumptions:** Restricted to 1D Cartesian slab geometry and a single energy group; spectral effects, transverse leakage, and thermal-hydraulic feedback are not modeled.
- **Diffusion breakdown:** Fick's law assumes isotropic scattering and weak absorption ($\Sigma_a \ll \Sigma_s$), which loses accuracy within a few mean free paths of vacuum boundaries or strong absorbers.
- **Educational scope:** Intended for numerical verification and reactor physics coursework, not production core design.

## License

MIT — see [LICENSE](LICENSE).
