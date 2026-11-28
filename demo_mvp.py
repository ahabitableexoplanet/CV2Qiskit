"""
demo_mvp.py
End-to-End MVP for cv2qiskit.
Generates a Displaced Squeezed State on discrete qubits and plots
the resulting continuous-variable probability distribution.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import eval_hermite

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from cv2qiskit.engine import CVMathEngine
from cv2qiskit.compiler import QubitSynthesizer


def get_position_wavefunction(statevector: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """
    Maps the discrete Fock-basis statevector back to the continuous position 
    quadrature (x) using Quantum Harmonic Oscillator eigenstates.
    """
    d = len(statevector)
    psi_x = np.zeros_like(x_grid, dtype=np.complex128)
    
    for n in range(d):
        if abs(statevector[n]) > 1e-10:
            norm = 1.0 / np.sqrt((2**n) * math.factorial(n) * np.sqrt(np.pi))
            psi_n = norm * np.exp(-x_grid**2 / 2.0) * eval_hermite(n, x_grid)
            
            psi_x += statevector[n] * psi_n
            
    return psi_x


def run_mvp():
    print("=" * 50)
    print("cv2qiskit MVP: Displaced Squeezed State")
    print("=" * 50)

    num_qubits = 3
    engine = CVMathEngine(num_qubits)
    compiler = QubitSynthesizer(num_qubits)

    alpha = 1.5
    r = 0.5
    
    print(f"Generating physics matrices (alpha={alpha}, r={r})...")
    u_disp, _ = engine.displacement(alpha)
    u_sq, _ = engine.squeezing(r, phi=0.0)

    print("Compiling to discrete IBM hardware gates...")
    qc = QuantumCircuit(num_qubits)
    
    qc_sq = compiler.synthesize_matrix(u_sq, label="Squeeze")
    qc_disp = compiler.synthesize_matrix(u_disp, label="Displace")
    
    qc.compose(qc_sq, inplace=True)
    qc.compose(qc_disp, inplace=True)
    
    costs = dict(qc.count_ops())
    print(f"Compilation successful! Hardware cost: {costs.get('cx', 0)} CNOTs.")

    print("Simulating ideal statevector...")
    state = Statevector.from_instruction(qc)
    discrete_amplitudes = np.asarray(state)
    
    leakage = np.abs(discrete_amplitudes[-1])**2
    print(f"Boundary leakage at |d-1>: {leakage:.2e}")

    print("Mapping to continuous position quadrature and plotting...")
    x_grid = np.linspace(-5, 5, 400)
    
    psi_simulated = get_position_wavefunction(discrete_amplitudes, x_grid)
    prob_density = np.abs(psi_simulated)**2
    
    vacuum_state = np.zeros(engine.d)
    vacuum_state[0] = 1.0
    psi_vacuum = get_position_wavefunction(vacuum_state, x_grid)
    prob_vacuum = np.abs(psi_vacuum)**2

    plt.figure(figsize=(10, 6))
    plt.plot(x_grid, prob_vacuum, '--', color='gray', label='Ideal Vacuum (Standard Limit)')
    plt.plot(x_grid, prob_density, '-', color='blue', linewidth=2, label=f'Simulated Displaced Squeezed State\n($\\alpha={alpha}$, $r={r}$)')
    
    plt.fill_between(x_grid, prob_density, color='blue', alpha=0.2)
    plt.title(f"Continuous-Variable Simulation on {num_qubits} Qubits", fontsize=14)
    plt.xlabel("Position Quadrature ($x$)", fontsize=12)
    plt.ylabel("Probability Density $|\psi(x)|^2$", fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.savefig("mvp_gaussian_plot.png", dpi=300)
    print("\nSuccess! Plot saved as 'mvp_gaussian_plot.png'.")

if __name__ == "__main__":
    run_mvp()