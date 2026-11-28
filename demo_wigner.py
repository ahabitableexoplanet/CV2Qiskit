"""
demo_wigner.py
Executes Phase 5: 3D Wigner Phase Space Tomography.
Visualizes the continuous-variable state prepared by the discrete quantum circuit.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from cv2qiskit.engine import CVMathEngine
from cv2qiskit.compiler import QubitSynthesizer
from cv2qiskit.tomography import WignerTomography

def run_wigner_tomography():
    print("=" * 65)
    print("cv2qiskit Phase 5: Wigner Surface Reconstruction")
    print("=" * 65)

    num_qubits = 3
    engine = CVMathEngine(num_qubits)
    compiler = QubitSynthesizer(num_qubits)
    tomography = WignerTomography(engine)

    r_squeeze = 1.0
    print(f"Generating physical state: Squeezed Vacuum (r = {r_squeeze})")
    u_sq, metrics = engine.squeezing(r_squeeze, phi=0.0)
    
    qc = QuantumCircuit(num_qubits)
    qc_synth = compiler.synthesize_matrix(u_sq, label="Squeeze")
    qc.compose(qc_synth, inplace=True)

    print("Executing circuit and extracting density matrix...")
    state = Statevector.from_instruction(qc)
    rho = np.outer(state.data, state.data.conj())

    print("Calculating Wigner integrals via displaced parity trace...")
    grid_res = 60
    x_vec = np.linspace(-4, 4, grid_res)
    p_vec = np.linspace(-4, 4, grid_res)
    
    w_surface = tomography.calculate_wigner_grid(rho, x_vec, p_vec, filter_sigma=2.0)

    print("Rendering 3D phase space surface...")
    X, P = np.meshgrid(x_vec, p_vec)
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(X, P, w_surface, 
                           cmap=cm.RdBu_r, 
                           linewidth=0, 
                           antialiased=True,
                           rstride=1, cstride=1,
                           vmin=-np.max(w_surface), vmax=np.max(w_surface))
    
    ax.set_title(f'Wigner Function $W(x,p)$ for Squeezed Vacuum ($r={r_squeeze}$, $N={num_qubits}$ qubits)', fontsize=14)
    ax.set_xlabel('Position Quadrature $x$', fontsize=12)
    ax.set_ylabel('Momentum Quadrature $p$', fontsize=12)
    ax.set_zlabel('$W(x,p)$', fontsize=12)
    
    ax.contourf(X, P, w_surface, zdir='z', offset=np.min(w_surface) - 0.1, cmap=cm.RdBu_r, alpha=0.5)
    ax.set_zlim(np.min(w_surface) - 0.1, np.max(w_surface) + 0.1)
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Quasi-probability')
    
    plt.savefig("wigner_surface_3d.png", dpi=300, bbox_inches='tight')
    print("Success! Plot saved as 'wigner_surface_3d.png'.")

    integral = np.sum(w_surface) * (x_vec[1]-x_vec[0]) * (p_vec[1]-p_vec[0])
    print(f"Analytical Verification: Phase space integral = {integral:.4f} (Expected: ~1.0)")

if __name__ == "__main__":
    run_wigner_tomography()