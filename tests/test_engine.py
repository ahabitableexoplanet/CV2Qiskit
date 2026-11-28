"""
tests/test_engine.py
Execution script for verifying Phase 1 of cv2qiskit.
"""

import numpy as np
from cv2qiskit.engine import CVMathEngine


def run_phase_1_verification():
    print("=" * 65)
    print("RUNNING PHASE 1 VERIFICATION: CVMathEngine")
    print("=" * 65)

    num_qubits = 2
    engine = CVMathEngine(num_qubits=num_qubits, pad_qubits=2)
    d = engine.d
    id_mat = np.eye(d, dtype=np.complex128)

    print("\n[Test 1] Commutator [a, a^dag] Structure in target d=4:")
    comm = engine.a_target @ engine.adag_target - engine.adag_target @ engine.a_target
    print("Diagonal of [a, a^dag]:", np.diag(comm.real))
    assert np.allclose(np.diag(comm.real)[:d-1], 1.0), "Internal rungs must satisfy [a, a^dag] = 1."
    print("✓ Internal rungs obey bosonic algebra; boundary truncation correctly isolated.")

    print("\n[Test 2] Displacement Operator D(alpha=1.2 + 0.4j):")
    u_disp, metrics = engine.displacement(alpha=1.2 + 0.4j)
    
    assert u_disp.shape == (d, d), f"Expected shape {(d, d)}, got {u_disp.shape}"
    
    diff = np.max(np.abs(u_disp.conj().T @ u_disp - id_mat))
    print(f"  - Residual ||U^dag * U - I||_inf : {diff:.2e}")
    print(f"  - SVD scale distortion corrected: {metrics['svd_max_scale_distortion']:.4f}")
    print(f"  - Subspace boundary leakage risk : {metrics['boundary_leakage_risk']:.4f}")
    assert diff < 1e-7, "Gate violated unitarity tolerance!"
    print("✓ Displacement gate is strictly unitary.")

    print("\n[Test 3] Squeezing Operator S(r=0.8, phi=np.pi/4):")
    u_sq, metrics = engine.squeezing(r=0.8, phi=np.pi / 4)
    diff = np.max(np.abs(u_sq.conj().T @ u_sq - id_mat))
    print(f"  - Residual ||U^dag * U - I||_inf : {diff:.2e}")
    print(f"  - SVD scale distortion corrected: {metrics['svd_max_scale_distortion']:.4f}")
    assert diff < 1e-7, "Gate violated unitarity tolerance!"
    print("✓ Squeezing gate is strictly unitary.")

    print("\n[Test 4] Phase Rotation Operator R(theta=np.pi/3):")
    theta = np.pi / 3
    u_rot, metrics = engine.phase_rotation(theta=theta)
    expected_diag = np.exp(-1j * theta * np.arange(d))
    assert np.allclose(np.diag(u_rot), expected_diag), "Rotation diagonal mismatch."
    print("✓ Phase rotation matches exact analytical diagonal eigenvalues.")

    print("\n[Test 5] Two-Mode Beam Splitter BS(theta=np.pi/4, phi=0):")
    u_bs, metrics = engine.beam_splitter(theta=np.pi / 4, phi=0.0)
    d_2mode = d * d
    id_2mode = np.eye(d_2mode, dtype=np.complex128)
    diff = np.max(np.abs(u_bs.conj().T @ u_bs - id_2mode))
    print(f"  - Matrix shape                   : {u_bs.shape} (acting on {2*num_qubits} qubits)")
    print(f"  - Residual ||U^dag * U - I||_inf : {diff:.2e}")
    assert diff < 1e-7, "Beam splitter violated unitarity!"
    print("✓ 2-mode Beam Splitter gate is strictly unitary.")

    print("\n" + "=" * 65)
    print("ALL PHASE 1 CHECKS PASSED. Ready for Phase 2 (Qiskit Transpiler).")
    print("=" * 65)


if __name__ == "__main__":
    run_phase_1_verification()