"""
cv2qiskit.tomography
~~~~~~~~~~~~~~~~~~~~
Reconstructs the Wigner quasi-probability distribution W(x, p).
Includes digital Gaussian filtering to suppress boundary truncation artifacts,
simulating the effect of classical homodyne detection noise.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from cv2qiskit.engine import CVMathEngine

class WignerTomography:
    def __init__(self, engine: CVMathEngine):
        self.engine = engine
        self.d = engine.d
        self.parity_op = np.diag([(-1)**n for n in range(self.d)])

    def calculate_wigner_grid(
        self, 
        density_matrix: np.ndarray, 
        x_vec: np.ndarray, 
        p_vec: np.ndarray,
        filter_sigma: float = 0.0
    ) -> np.ndarray:
        """
        Computes the Wigner function and optionally applies a Gaussian filter.
        
        Parameters:
        filter_sigma : float
            Standard deviation of the Gaussian filter. Setting this > 0 smooths out
            the high-frequency truncation ripples (unphysical negative valleys).
        """
        if density_matrix.shape != (self.d, self.d):
            raise ValueError(f"Density matrix must be {self.d}x{self.d}")

        wigner_surface = np.zeros((len(p_vec), len(x_vec)), dtype=np.float64)
        
        for j, p in enumerate(p_vec):
            for i, x in enumerate(x_vec):
                alpha = (x + 1j * p) / np.sqrt(2)
                
                D_alpha, _ = self.engine.displacement(alpha)
                D_dag = D_alpha.conj().T
                
                displaced_parity = D_alpha @ self.parity_op @ D_dag
                
                w_val = (2.0 / np.pi) * np.trace(density_matrix @ displaced_parity)
                wigner_surface[j, i] = w_val.real
                
        if filter_sigma > 0:
            wigner_surface = gaussian_filter(wigner_surface, sigma=filter_sigma)
            
        return wigner_surface