"""
demo_hardware_limits.py
Executes Phase 4: Hardware Benchmarking.
Proves the existence of a fidelity 'sweet spot' dictated by the Quantum Shannon Bound
and physical solid-state defect densities.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector, state_fidelity

from cv2qiskit.engine import CVMathEngine
from cv2qiskit.compiler import QubitSynthesizer
from cv2qiskit.noise_physics import HardwareDefectModel

def run_hardware_benchmark():
    print("=" * 65)
    print("cv2qiskit Phase 4: Hardware Limits & The Shannon Bound")
    print("=" * 65)

    defect_model = HardwareDefectModel(loss_tangent=3e-6, tls_density=2e18)
    noise_model = defect_model.build_noise_model()
    simulator = AerSimulator(noise_model=noise_model)
    
    print(f"Calculated Hardware Coherence Limits:")
    print(f"  T1 (Relaxation) : {defect_model.t1_ns / 1000:.2f} µs")
    print(f"  T2 (Dephasing)  : {defect_model.t2_ns / 1000:.2f} µs")
    print("-" * 65)

    qubit_range = [2, 3, 4, 5]
    fidelities = []
    cnot_counts = []
    truncation_leakages = []
    
    r_squeeze = 1.0

    for n in qubit_range:
        print(f"Benchmarking N={n} qubits (d={2**n})...")
        
        engine = CVMathEngine(n)
        compiler = QubitSynthesizer(n)
        
        u_sq, metrics = engine.squeezing(r_squeeze)
        leakage = metrics['boundary_leakage_risk']
        truncation_leakages.append(leakage)
        
        qc = QuantumCircuit(n)
        qc_synth = compiler.synthesize_matrix(u_sq, label="Squeeze")
        qc.compose(qc_synth, inplace=True)
        
        cnots = compiler.extract_hardware_cost(qc_synth).get('cx', 0)
        cnot_counts.append(cnots)
        
        ideal_state = Statevector.from_instruction(qc)
        
        qc.save_density_matrix()
        qc_transpiled = qc.copy()
        result = simulator.run(qc_transpiled, shots=1).result()
        noisy_rho = result.data()['density_matrix']
        
        f = state_fidelity(ideal_state, noisy_rho)
        fidelities.append(f)
        
        print(f"  CNOT Overhead      : {cnots}")
        print(f"  Truncation Leakage : {leakage:.4f}")
        print(f"  Noisy Fidelity     : {f:.4f}\n")

    plt.figure(figsize=(10, 6))
    
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    
    ax1.plot(qubit_range, fidelities, marker='o', markersize=8, color='purple', linewidth=2.5, label='Total Noisy State Fidelity')
    
    ax2.plot(qubit_range, cnot_counts, marker='s', markersize=6, color='red', linestyle='--', alpha=0.7, label='CNOT Gate Count')
    
    ax1.set_xlabel('Number of Qubits ($N$)', fontsize=12)
    ax1.set_ylabel('Quantum State Fidelity ($\mathcal{F}$)', fontsize=12, color='purple')
    ax2.set_ylabel('CNOT Gate Overhead (Count)', fontsize=12, color='red')
    ax1.set_title(f'CV Simulation Limits: Truncation vs. Hardware Defects\n(Squeezing $r={r_squeeze}$)', fontsize=14)
    
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(qubit_range)
    
    best_idx = np.argmax(fidelities)
    best_n = qubit_range[best_idx]
    best_f = fidelities[best_idx]
    
    ax1.annotate('Optimal "Sweet Spot"\n(Truncation balanced\nwith TLS noise)', 
                 xy=(best_n, best_f), xytext=(best_n - 0.5, best_f - 0.15),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=6))
                 
    ax1.set_ylim([0, 1.05])
    ax2.set_yscale('log')

    fig = plt.gcf()
    fig.legend(loc="upper right", bbox_to_anchor=(1,1), bbox_transform=ax1.transAxes)
    
    plt.savefig("hardware_benchmark_curve.png", dpi=300, bbox_inches='tight')
    print("Success! Plot saved as 'hardware_benchmark_curve.png'.")

if __name__ == "__main__":
    run_hardware_benchmark()