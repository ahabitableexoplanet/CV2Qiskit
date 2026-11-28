"""
tests/test_compiler.py
Execution script for verifying Phase 2 of cv2qiskit.
Ensures matrix synthesis adheres to the theoretical KAK bounds.
"""

import numpy as np
from cv2qiskit.engine import CVMathEngine
from cv2qiskit.compiler import QubitSynthesizer

def run_phase_2_verification():
    print("=" * 65)
    print("RUNNING PHASE 2 VERIFICATION: QubitSynthesizer")
    print("=" * 65)

    num_qubits = 2
    engine = CVMathEngine(num_qubits=num_qubits)
    compiler = QubitSynthesizer(num_qubits=num_qubits)

    r = 1.2
    phi = np.pi / 3
    print(f"\n[Test 1] Generating Squeezing Matrix S(r={r}, phi={phi:.2f})")
    u_sq, metrics = engine.squeezing(r=r, phi=phi)
    
    print("[Test 1] Synthesizing via KAK Decomposition to IBM basis gates...")
    physical_circuit = compiler.synthesize_matrix(u_sq, label="Squeeze")
    
    costs = compiler.extract_hardware_cost(physical_circuit)
    cnot_count = costs.get('cx', 0)
    single_q_pulses = sum(costs.get(g, 0) for g in ['rz', 'sx', 'x'])
    
    print(f"  - Entangling Gates (CNOT) : {cnot_count}")
    print(f"  - Single-Qubit Pulses     : {single_q_pulses}")
    print(f"  - Total Circuit Depth     : {physical_circuit.depth()}")

    assert cnot_count <= 3, f"KAK Bound violated! Expected <= 3 CNOTs, got {cnot_count}."
    print("✓ Hardware translation adheres perfectly to the SU(4) Weyl Chamber theoretical limits.")

    print("\n" + "=" * 65)
    print("ALL PHASE 2 CHECKS PASSED. Ready for Phase 3 (MVP Demo).")
    print("=" * 65)

if __name__ == "__main__":
    run_phase_2_verification()