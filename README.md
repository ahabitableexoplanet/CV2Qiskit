# CV2Qiskit

**What if a qubit-based quantum computer could simulate the physics of light?**

CV2Qiskit is a hackathon project that translates continuous-variable (CV) quantum operations into discrete qubit circuits using Qiskit. It explores how bosonic states can be represented, compiled, and simulated on qubit-based architectures — and where that approach starts to break down.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Qiskit](https://img.shields.io/badge/Qiskit-Quantum%20Computing-6133BD)
![Project](https://img.shields.io/badge/Project-Quantum%20Hackathon-orange)

## The challenge

Optical quantum systems encode information in continuous variables, while most accessible quantum computing platforms use discrete qubits. Bridging these two representations requires approximating an infinite-dimensional quantum system within a finite register.

CV2Qiskit automates that translation and investigates a fundamental trade-off: **more qubits can improve the representation, but larger circuits are harder to execute under noise.**

## How it works

1. **Encode** a bosonic mode into a truncated Fock space of dimension $2^N$.
2. **Construct** continuous-variable gates using matrix exponentiation and SVD-based unitarization.
3. **Compile** the resulting matrices into Qiskit circuits.
4. **Simulate** ideal and noisy circuits, measure gate counts, and visualize the resulting quantum states.

## Features

- Displacement, squeezing, phase rotation, Kerr interaction, and two-mode beam splitters.
- Configurable qubit registers and numerical padding.
- Qiskit circuit synthesis with gate-count analysis.
- Superconducting-qubit-inspired decoherence modeling using Qiskit Aer.
- Quadrature probability distributions and 3D Wigner phase-space visualizations.

## Quick start

```bash
git clone https://github.com/ahabitableexoplanet/CV2Qiskit_Project.git
cd CV2Qiskit_Project
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy qiskit qiskit-aer matplotlib
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` (Command Prompt).

### Your first CV circuit

```python
from cv2qiskit.engine import CVMathEngine
from cv2qiskit.compiler import QubitSynthesizer
from qiskit.quantum_info import Statevector

engine = CVMathEngine(num_qubits=3)
compiler = QubitSynthesizer(num_qubits=3)

unitary, metrics = engine.squeezing(r=0.5)
circuit = compiler.synthesize_matrix(unitary, label="Squeeze")

print(circuit)
print(metrics)
print(Statevector.from_instruction(circuit))
```

## Try the experiments

| Demo | What it explores |
| --- | --- |
| `python demo_mvp.py` | A displaced squeezed state and its position probability distribution |
| `python demo_hardware_limits.py` | CNOT overhead and noisy state fidelity as the register grows |
| `python demo_wigner.py` | Phase-space reconstruction at strong squeezing, with Gaussian smoothing |
| `python demo_wigner_safe.py` | Phase-space reconstruction at lower squeezing |
| `python demo_wigner_extended.py` | Phase-space reconstruction with a larger Fock-space cutoff |

The demos save their plots locally. No quantum hardware account is required.

## Project structure

```
cv2qiskit/
  engine.py          Bosonic gate construction
  compiler.py        Qubit circuit synthesis
  noise_physics.py   Decoherence model
  tomography.py      Wigner reconstruction
tests/               Numerical and synthesis checks
demo_*.py            Simulation experiments
```

Run the existing verification scripts from the repository root:

```bash
python -m tests.test_engine
python -m tests.test_compiler
```

## What we explore

The project brings together quantum optics, numerical linear algebra, circuit synthesis, and hardware-inspired noise modeling. It is a prototype rather than a production compiler: the noise model is illustrative, fidelity is measured against the ideal finite-register state, and the Wigner quadrature normalization and two-mode leakage diagnostic require further refinement.

**Built for a quantum hackathon, with the goal of making continuous-variable quantum simulation more accessible through Qiskit.**
