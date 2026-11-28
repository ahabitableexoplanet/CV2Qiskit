"""
cv2qiskit.noise_physics
~~~~~~~~~~~~~~~~~~~~~~~
Maps solid-state material properties (dielectric loss, TLS density) to quantum 
decoherence rates, generating custom Qiskit NoiseModels for hardware benchmarking.
"""

import numpy as np
from qiskit_aer.noise import NoiseModel, thermal_relaxation_error

class HardwareDefectModel:
    """
    Physical noise model for superconducting transmons.
    Calculates energy relaxation (T1) and pure dephasing (T_phi) driven by 
    Two-Level System (TLS) material defects in the substrate oxide layer.
    """
    def __init__(
        self, 
        qubit_freq_ghz: float = 5.0, 
        loss_tangent: float = 2e-6, 
        participation_ratio: float = 0.01, 
        tls_density: float = 1e18, 
        temperature_k: float = 0.015,
        t_gate_1q_ns: float = 35.0,
        t_gate_2q_ns: float = 300.0
    ) -> None:
        
        self.omega_01 = 2 * np.pi * qubit_freq_ghz * 1e9
        self.tan_delta = loss_tangent
        self.p_ratio = participation_ratio
        
        self.rho_tls = tls_density
        self.T = temperature_k
        self.A_coupling = 1e-15
        
        self.t_gate_1q = t_gate_1q_ns
        self.t_gate_2q = t_gate_2q_ns
        
        t1_s, t2_s = self._calculate_relaxation_times()
        self.t1_ns = t1_s * 1e9
        self.t2_ns = t2_s * 1e9

    def _calculate_relaxation_times(self) -> tuple[float, float]:
        """
        Calculates physical relaxation limits:
        \Gamma_1 = \omega_{01} \cdot p \cdot \tan(\delta)
        \Gamma_\phi = A \cdot \rho_{TLS} \cdot T
        \Gamma_2 = \Gamma_1 / 2 + \Gamma_\phi
        """
        gamma_1 = self.omega_01 * self.p_ratio * self.tan_delta
        t1_seconds = 1.0 / gamma_1
        
        gamma_phi = self.A_coupling * self.rho_tls * self.T
        t_phi_seconds = 1.0 / gamma_phi if gamma_phi > 0 else float('inf')
        
        gamma_2 = (gamma_1 / 2.0) + gamma_phi
        t2_seconds = 1.0 / gamma_2
        
        t2_seconds = min(t2_seconds, 2 * t1_seconds)
        
        return t1_seconds, t2_seconds

    def build_noise_model(self) -> NoiseModel:
        """
        Constructs the Qiskit Aer NoiseModel applying the calculated physical 
        decoherence rates to native IBM quantum gates.
        """
        noise_model = NoiseModel()
        
        error_1q = thermal_relaxation_error(self.t1_ns, self.t2_ns, self.t_gate_1q)
        noise_model.add_all_qubit_quantum_error(error_1q, ['u1', 'u2', 'u3', 'rx', 'ry', 'rz', 'sx', 'x'])
        
        error_2q = thermal_relaxation_error(self.t1_ns, self.t2_ns, self.t_gate_2q)
        error_2q_tensor = error_2q.tensor(error_2q)
        noise_model.add_all_qubit_quantum_error(error_2q_tensor, ['cx'])
        
        return noise_model