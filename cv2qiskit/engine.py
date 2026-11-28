"""
cv2qiskit.engine
~~~~~~~~~~~~~~~~
Core algebraic engine for Continuous-Variable (CV) to discrete-qubit mapping.
Constructs truncated Fock-space representations of bosonic creation/annihilation
operators, exponentiates generator Lie algebras in a padded Hilbert subspace,
and performs polar re-unitarization via Singular Value Decomposition (SVD).
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from scipy.linalg import expm, svd


class CVMathEngine:
    """
    Mathematical engine that translates continuous-variable operators into
    dimension-restricted (2^N), strictly unitary discrete matrix gates.

    Parameters
    ----------
    num_qubits : int
        The target discrete register size (N). Generates gates of dimension d = 2^N.
    pad_qubits : int, default=2
        Additional virtual qubits used to enlarge the Hilbert space during matrix
        exponentiation: D_pad = 2^(num_qubits + pad_qubits). Prevents artificial
        hard-wall reflection at the truncation boundary.
    unitarity_tol : float, default=1e-7
        Absolute tolerance for the Frobenius norm ||U^dagger * U - I||.
    """

    def __init__(
        self,
        num_qubits: int,
        pad_qubits: int = 2,
        unitarity_tol: float = 1e-7
    ) -> None:
        if num_qubits < 1:
            raise ValueError("num_qubits must be at least 1.")
        if pad_qubits < 0:
            raise ValueError("pad_qubits cannot be negative.")

        self.num_qubits = num_qubits
        self.pad_qubits = pad_qubits
        self.unitarity_tol = unitarity_tol

        self.d: int = 2 ** num_qubits
        self.d_pad: int = 2 ** (num_qubits + pad_qubits)

        self.a_pad: np.ndarray = self._build_annihilation_operator(self.d_pad)
        self.adag_pad: np.ndarray = self.a_pad.conj().T
        self.n_pad: np.ndarray = self.adag_pad @ self.a_pad

        self.a_target: np.ndarray = self._build_annihilation_operator(self.d)
        self.adag_target: np.ndarray = self.a_target.conj().T
        self.n_target: np.ndarray = self.adag_target @ self.a_target


    @staticmethod
    def _build_annihilation_operator(dim: int) -> np.ndarray:
        r"""
        Constructs the truncated single-mode annihilation operator \hat{a}
        in the Fock basis: \hat{a} |n> = \sqrt{n} |n-1>.

        Matrix form (dim x dim):
            [ 0  \sqrt{1}     0       0     ... ]
            [ 0     0     \sqrt{2}    0     ... ]
            [ 0     0         0   \sqrt{3}  ... ]
        """
        a = np.zeros((dim, dim), dtype=np.complex128)
        indices = np.arange(1, dim)
        a[indices - 1, indices] = np.sqrt(indices)
        return a

    def _project_and_unitarize(
        self,
        u_padded: np.ndarray,
        target_dim: Optional[int] = None
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        r"""
        Extracts the target d x d subspace from the padded operator and executes
        a Polar Decomposition via SVD to recover strict unitarity:

            M = u_padded[:d, :d]
            M = U \Sigma V^\dagger \Longrightarrow U_{unitary} = U V^\dagger

        Returns
        -------
        u_unitary : np.ndarray
            The strictly unitary d x d matrix.
        metrics : dict
            Diagnostic metrics containing:
            - 'unitarity_residual': ||U^\dagger U - I||_\infty
            - 'svd_max_scale_distortion': max_i |1 - \sigma_i|
            - 'boundary_leakage_risk': sum_{j} |u_padded[d, j]|^2
        """
        d = target_dim if target_dim is not None else self.d

        m_sub = u_padded[:d, :d]

        u, s, vh = svd(m_sub, full_matrices=False)

        u_unitary = u @ vh

        identity = np.eye(d, dtype=np.complex128)
        unitarity_residual = float(np.max(np.abs(u_unitary.conj().T @ u_unitary - identity)))
        svd_distortion = float(np.max(np.abs(1.0 - s)))

        if u_padded.shape[0] > d:
            boundary_leakage = float(np.sum(np.abs(u_padded[d, :d]) ** 2)) / d
        else:
            boundary_leakage = 0.0

        metrics = {
            "unitarity_residual": unitarity_residual,
            "svd_max_scale_distortion": svd_distortion,
            "boundary_leakage_risk": boundary_leakage
        }

        if unitarity_residual > self.unitarity_tol:
            raise FloatingPointError(
                f"Polar re-unitarization failed tolerance check: "
                f"||U^dagger * U - I|| = {unitarity_residual:.2e} > {self.unitarity_tol:.2e}"
            )

        return u_unitary, metrics


    def displacement(self, alpha: complex) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Displacement Operator:
            \hat{D}(\alpha) = \exp(\alpha \hat{a}^\dagger - \alpha^* \hat{a})
        """
        if abs(alpha) == 0.0:
            return np.eye(self.d, dtype=np.complex128), {"unitarity_residual": 0.0}

        generator = alpha * self.adag_pad - np.conj(alpha) * self.a_pad
        u_padded = expm(generator)

        u_target, metrics = self._project_and_unitarize(u_padded)
        metrics["gate"] = f"D(alpha={alpha})"
        return u_target, metrics

    def squeezing(self, r: float, phi: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Single-Mode Squeezing Operator:
            \hat{S}(\xi) = \exp( 1/2 (\xi^* \hat{a}^2 - \xi (\hat{a}^\dagger)^2) )
            where \xi = r * exp(i * phi)
        """
        if r < 0:
            raise ValueError("Squeezing magnitude r must be non-negative.")
        if r == 0.0:
            return np.eye(self.d, dtype=np.complex128), {"unitarity_residual": 0.0}

        xi = r * np.exp(1j * phi)
        a2 = self.a_pad @ self.a_pad
        adag2 = self.adag_pad @ self.adag_pad

        generator = 0.5 * (np.conj(xi) * a2 - xi * adag2)
        u_padded = expm(generator)

        u_target, metrics = self._project_and_unitarize(u_padded)
        metrics["gate"] = f"S(r={r}, phi={phi})"
        return u_target, metrics

    def phase_rotation(self, theta: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Phase Rotation Operator:
            \hat{R}(\theta) = \exp(-i \theta \hat{a}^\dagger \hat{a}) = \exp(-i \theta \hat{n})
        Since \hat{n} is purely diagonal, this can be solved analytically
        without truncation leakage or matrix exponentiation.
        """
        diag_elements = np.exp(-1j * theta * np.diag(self.n_target))
        u = np.diag(diag_elements)
        metrics = {
            "unitarity_residual": float(np.max(np.abs(u.conj().T @ u - np.eye(self.d)))),
            "svd_max_scale_distortion": 0.0,
            "boundary_leakage_risk": 0.0,
            "gate": f"R(theta={theta})"
        }
        return u, metrics

    def kerr(self, kappa: float) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Kerr Non-linear Operator:
            \hat{K}(\kappa) = \exp(i \kappa (\hat{a}^\dagger \hat{a})^2) = \exp(i \kappa \hat{n}^2)
        Purely diagonal in the Fock basis.
        """
        n_sq = np.diag(self.n_target) ** 2
        diag_elements = np.exp(1j * kappa * n_sq)
        u = np.diag(diag_elements)
        metrics = {
            "unitarity_residual": float(np.max(np.abs(u.conj().T @ u - np.eye(self.d)))),
            "svd_max_scale_distortion": 0.0,
            "boundary_leakage_risk": 0.0,
            "gate": f"K(kappa={kappa})"
        }
        return u, metrics

    def beam_splitter(self, theta: float, phi: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Two-Mode Beam Splitter Operator:
            \hat{B}(\theta, \phi) = \exp( \theta (e^{i \phi} \hat{a}^\dagger \hat{b} - e^{-i \phi} \hat{a} \hat{b}^\dagger) )
        Acts across two modes, returning a unitary of dimension d^2 x d^2 (requiring 2*N qubits).
        Computed over a 2-mode padded tensor product space.
        """
        d_mode = self.d
        d_pad = self.d_pad

        id_pad = np.eye(d_pad, dtype=np.complex128)
        a_pad = self.a_pad
        adag_pad = self.adag_pad

        a_m = np.kron(a_pad, id_pad)
        adag_m = np.kron(adag_pad, id_pad)
        b_m = np.kron(id_pad, a_pad)
        bdag_m = np.kron(id_pad, adag_pad)

        generator = theta * (np.exp(1j * phi) * adag_m @ b_m - np.exp(-1j * phi) * a_m @ bdag_m)
        u_padded_2mode = expm(generator)

        u_4d = u_padded_2mode.reshape(d_pad, d_pad, d_pad, d_pad)
        u_sub_4d = u_4d[:d_mode, :d_mode, :d_mode, :d_mode]
        u_sub = u_sub_4d.reshape(d_mode * d_mode, d_mode * d_mode)

        u_final, metrics = self._project_and_unitarize(u_sub, target_dim=d_mode * d_mode)
        metrics["gate"] = f"BS(theta={theta}, phi={phi})"
        return u_final, metrics


    def estimate_state_leakage(self, statevector: np.ndarray) -> float:
        """
        Calculates the population residing in the highest energy state |d-1>.
        High population indicates that the state has hit the truncation ceiling.
        """
        if len(statevector) != self.d:
            raise ValueError(f"Statevector size {len(statevector)} != target dimension {self.d}")
        return float(np.abs(statevector[-1]) ** 2)