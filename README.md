# iCFO: Informative calibration-free odds design for phase I bridging clinical trials

## 1. Overview

`icfo` implements the informative calibration-free odds (iCFO) design for phase I dose-finding and bridging clinical trials, alongside benchmark implementations of CFO, BOIN, iBOIN, iBOIN-R, and rMAP-BLRM. Posterior global-local borrowing weights and four-state adjacent-pair mixture weights evaluate in closed form without MCMC, ordered Beta probabilities are evaluated by one-dimensional log-scale numerical quadrature, and final MTD selection uses inverse-variance weighted isotonic regression (PAVA).

**Interactive Browser Application (GitHub Pages):** [https://bobzhanght.github.io/iCFO/](https://bobzhanght.github.io/iCFO/)  
The dashboard runs 100% client-side in double-precision JavaScript (zero backend server, zero patient data uploaded) and supports interim cohort decisions with uninformative CFO reference checks, multi-scenario batch operating-characteristic simulations, single-trial dynamic trajectories, final MTD selection, and protocol generation.

```text
iCFO/
├── .github/workflows/pages.yml   # Automated GitHub Pages deployment for web/
├── src/icfo/
│   ├── icfo.py                   # Closed-form global-local iCFO design
│   ├── cfo.py                    # Uninformative CFO design and universal thresholds
│   ├── boin.py                   # BOIN, iBOIN, and iBOIN-R comparators
│   ├── blrm.py                   # Calibrated rMAP-BLRM (2D quadrature + 2-chain MCMC)
│   ├── integrals.py              # Log-scale Gauss-Legendre ordered Beta integrals
│   ├── pava.py                   # Weighted isotonic regression (PAVA) MTD selection
│   ├── scenarios.py              # Fixed (S1-S12, P1-P4), random, and bridging scenarios
│   ├── _trial.py                 # Matched-stream trial simulator and batch runner
│   ├── _icfo_c.c                 # Optional C11 acceleration kernel for all designs
│   ├── _c_backend.py             # Automatic C11/Python backend dispatcher
│   └── build_c.py                # Cross-platform C11 shared-library builder
├── experiments/
│   ├── run_full_simulations.py   # Fixed, random, ablation, sensitivity, and timing runs
│   ├── real_trial_redesign.py    # Eribulin and edotecarin bridging redesigns
│   ├── verify_propositions.py    # Numerical corroboration checks for Propositions 1-3
│   ├── generate_figures.py       # Publication figures (PDF, color PNG, grayscale PNG)
│   └── generate_latex_tables.py  # LaTeX tables from archived simulation JSON outputs
├── web/                          # Self-contained GitHub Pages browser application
├── tests/                        # Unit, ADEMP, C11 parity, and JS parity test suites
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## 2. Quick Start

Install the package in editable mode from the repository root:

```bash
pip install -e ".[dev]"
```

Optional: compile the C11 shared library for $5\times$--$30\times$ faster batch simulations (if omitted, `backend="auto"` runs pure Python seamlessly):

```bash
python src/icfo/build_c.py
```

Run an interim cohort review and final MTD selection on bridging data (set `hist_m[k] = 0` for doses without historical observations):

```python
import numpy as np
from icfo.icfo import ICFO

# Eribulin bridging example: doses [0.7, 1.0, 1.4, 2.0] mg/m^2
design = ICFO(
    hist_x=[0, 0, 0, 1],
    hist_m=[0, 3, 0, 7],
    phi=0.30,
    m_max=6.0,
    pi_g=0.5,
    pi_l=0.8,
)

x = np.array([0, 0, 0, 3])           # cumulative current DLTs
m = np.array([3, 3, 3, 3])           # cumulative current patients
eliminated = np.zeros(4, dtype=bool)

next_dose = design.step(c=3, x=x, m=m, eliminated=eliminated)
omega, omega_g, omega_l = design.weights(x, m)
mtd = design.finish(x, m, eliminated)["mtd"]
print(f"next_dose={next_dose}, omega_g={omega_g:.3f}, omega_4={omega[3]:.3f}, mtd={mtd}")
```

## 3. Reproducing Simulations, Applications, and Tests

Run the test suite (Python core, ADEMP suite, and Node.js browser-engine parity):

```bash
pytest tests/test_core.py tests/test_m3_suite.py tests/test_web_engine.py
```

If you built the C11 native library via `python src/icfo/build_c.py`, run the full suite including C11 parity and speed checks:

```bash
pytest
```

Regenerate all simulation outputs, real bridging redesigns, figures, and LaTeX tables locally:

```bash
python experiments/run_full_simulations.py
python experiments/real_trial_redesign.py
python experiments/verify_propositions.py
python experiments/generate_figures.py
python experiments/generate_latex_tables.py
```

To preview the interactive dashboard locally without a server, open `web/index.html` directly in any modern browser.

## 4. Contact, Citation, and License

- **Correspondence:** Hengtao Zhang (`zhanght@gdou.edu.cn`), School of Computer Science and Engineering, Guangdong Ocean University, Yangjiang, Guangdong 529500, China.
- **License:** MIT License (see `LICENSE`).

```bibtex
@article{qu2026icfo,
  author  = {Qu, Yuanke and Zhang, Hengtao},
  title   = {{iCFO}: Informative calibration-free odds design for phase {I} bridging clinical trials},
  year    = {2026},
  note    = {Software and interactive dashboard available at \url{https://github.com/BobZhangHT/iCFO}}
}
```
