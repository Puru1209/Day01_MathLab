"""
core/linear_algebra.py
Robust Linear Algebra Engine for MathLab.
Covers: Linear transformations, Eigenvalues, SVD, and Numerically-Safe Inversion.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np


class LinearAlgebraEngine:
    """Production-grade mathematical engine for linear algebra operations."""

    @staticmethod
    def validate_matrix(A: np.ndarray) -> np.ndarray:
        """
        Ensures input is a valid 2D numerical NumPy array with finite values.
        Prevents NaN/Inf errors from propagating silently through calculations.
        """
        arr = np.asarray(A, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D matrix, but got array of shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Matrix contains non-finite values (NaN or Inf).")
        return arr

    @classmethod
    def analyze_matrix(cls, A: np.ndarray) -> Dict[str, Any]:
        """
        Computes key structural properties: Determinant, Trace, Rank, and Condition Number.
        Uses singular values to detect ill-conditioned matrices before inversion.
        """
        A = cls.validate_matrix(A)
        m, n = A.shape
        is_square = (m == n)

        # Singular values give true geometric scaling factors
        s = np.linalg.svd(A, compute_uv=False)
        rank = int(np.sum(s > 1e-10))

        # Condition number: ratio of largest to smallest singular value
        # kappa > 1e4 indicates severe numerical instability in floating point arithmetic
        cond_number = float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
        is_ill_conditioned = cond_number > 1e4

        det = float(np.linalg.det(A)) if is_square else None
        trace = float(np.trace(A)) if is_square else None

        return {
            "shape": (m, n),
            "is_square": is_square,
            "rank": rank,
            "determinant": det,
            "trace": trace,
            "condition_number": cond_number,
            "is_ill_conditioned": is_ill_conditioned,
            "singular_values": s.tolist(),
        }

    @classmethod
    def robust_inverse(cls, A: np.ndarray, tolerance: float = 1e-12) -> Tuple[np.ndarray, str]:
        """
        Numerically safe inversion.
        If the matrix is well-conditioned square, computes exact inverse.
        If singular or rectangular, computes Moore-Penrose Pseudoinverse via SVD.
        NEVER crashes on singular matrices.
        """
        A = cls.validate_matrix(A)
        analysis = cls.analyze_matrix(A)

        if analysis["is_square"] and not analysis["is_ill_conditioned"] and abs(analysis["determinant"]) > tolerance:
            # Safe for analytical inverse
            inv_A = np.linalg.inv(A)
            method_used = "Standard Inversion (np.linalg.inv)"
        else:
            # Fallback to Moore-Penrose Pseudoinverse via SVD: A+ = V * Sigma+ * U^T
            inv_A = np.linalg.pinv(A, rcond=tolerance)
            method_used = "Moore-Penrose Pseudoinverse (SVD-stabilized)"

        return inv_A, method_used

    @classmethod
    def eigen_decomposition(cls, A: np.ndarray) -> Dict[str, Any]:
        """
        Computes eigenvalues and eigenvectors for square matrices.
        Eigenvectors are directions where transformation A only scales by lambda: A*v = lambda*v.
        """
        A = cls.validate_matrix(A)
        if A.shape[0] != A.shape[1]:
            raise ValueError("Eigen-decomposition requires a square matrix.")

        eigenvalues, eigenvectors = np.linalg.eig(A)

        # Sort from largest to smallest magnitude for consistency (like PCA)
        idx = np.argsort(np.abs(eigenvalues))[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        return {
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "is_real": bool(np.all(np.isreal(eigenvalues))),
        }

    @classmethod
    def compute_svd(cls, A: np.ndarray, k: Optional[int] = None) -> Dict[str, Any]:
        """
        Singular Value Decomposition: A = U * Sigma * V^T.
        Supports Truncated SVD (rank-k approximation) used in dimensionality reduction.
        """
        A = cls.validate_matrix(A)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)

        total_energy = float(np.sum(s**2))

        if k is not None and k < len(s):
            # Truncate to top k singular values
            U_k = U[:, :k]
            s_k = s[:k]
            Vt_k = Vt[:k, :]
            A_reconstructed = U_k @ np.diag(s_k) @ Vt_k
            energy_retained = float(np.sum(s_k**2)) / (total_energy + 1e-12)
        else:
            A_reconstructed = U @ np.diag(s) @ Vt
            energy_retained = 1.0

        return {
            "U": U,
            "singular_values": s,
            "Vt": Vt,
            "reconstructed": A_reconstructed,
            "energy_retained": energy_retained,
        }

    @classmethod
    def transform_grid_2d(cls, A: np.ndarray, grid_range: float = 2.0, num_points: int = 15) -> Dict[str, np.ndarray]:
        """
        Transforms a 2D Cartesian coordinate grid using matrix A.
        Returns original coordinates and transformed coordinates for visualization.
        """
        A = cls.validate_matrix(A)
        if A.shape != (2, 2):
            raise ValueError("Grid transformation visualizer requires a 2x2 matrix.")

        x = np.linspace(-grid_range, grid_range, num_points)
        y = np.linspace(-grid_range, grid_range, num_points)
        xx, yy = np.meshgrid(x, y)

        # Reshape to (2, N) where each column is [x_i, y_i]^T
        points = np.vstack([xx.ravel(), yy.ravel()])
        # Apply transformation: points_transformed = A @ points
        points_transformed = A @ points

        return {
            "orig_x": xx,
            "orig_y": yy,
            "transformed_x": points_transformed[0, :].reshape(xx.shape),
            "transformed_y": points_transformed[1, :].reshape(yy.shape),
        }