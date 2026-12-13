"""
core/optimization.py
Multivariate Calculus and Optimization Suite for MathLab.
Implements: Numerical Gradients, Hessian, GD, Momentum, RMSprop, and Adam with Trajectory Tracking.
"""

from typing import Callable, Dict, Any, List, Tuple
import numpy as np


class LossFunctions:
    """Benchmark mathematical optimization landscapes used in ML research."""

    @staticmethod
    def quadratic_bowl(w: np.ndarray) -> float:
        """
        Ill-conditioned quadratic ravine: f(x, y) = 0.5 * x^2 + 10 * y^2.
        Tests whether an optimizer oscillates across the steep y-axis.
        """
        return float(0.5 * w[0] ** 2 + 10.0 * w[1] ** 2)

    @staticmethod
    def rosenbrock(w: np.ndarray, a: float = 1.0, b: float = 100.0) -> float:
        """
        Rosenbrock 'Banana' function: f(x, y) = (a - x)^2 + b * (y - x^2)^2.
        Global minimum is at (a, a^2) = (1, 1). Finding the valley is easy; converging to (1,1) is hard.
        """
        return float((a - w[0]) ** 2 + b * (w[1] - w[0] ** 2) ** 2)

    @staticmethod
    def beale(w: np.ndarray) -> float:
        """
        Beale function: Multimodal surface with sharp corners and flat regions.
        Global minimum at (3, 0.5) where f(x, y) = 0.
        """
        x, y = w[0], w[1]
        term1 = (1.5 - x + x * y) ** 2
        term2 = (2.25 - x + x * (y ** 2)) ** 2
        term3 = (2.625 - x + x * (y ** 3)) ** 2
        return float(term1 + term2 + term3)


class OptimizationEngine:
    """Calculus and numerical optimization engine with trajectory tracking."""

    @staticmethod
    def compute_gradient(func: Callable[[np.ndarray], float], w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """
        Computes gradient vector using central finite differences: O(eps^2) accuracy.
        grad[i] = (f(w + eps*e_i) - f(w - eps*e_i)) / (2 * eps)
        """
        w = np.asarray(w, dtype=np.float64)
        grad = np.zeros_like(w)
        for i in range(len(w)):
            w_plus = w.copy()
            w_minus = w.copy()
            w_plus[i] += eps
            w_minus[i] -= eps
            grad[i] = (func(w_plus) - func(w_minus)) / (2.0 * eps)
        return grad

    @staticmethod
    def compute_hessian(func: Callable[[np.ndarray], float], w: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """
        Computes 2nd-order curvature matrix (Hessian).
        H[i, j] = d^2 f / (dw_i dw_j) using central differences.
        """
        w = np.asarray(w, dtype=np.float64)
        n = len(w)
        hessian = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            for j in range(n):
                w_pp = w.copy()
                w_pm = w.copy()
                w_mp = w.copy()
                w_mm = w.copy()

                w_pp[i] += eps
                w_pp[j] += eps

                w_pm[i] += eps
                w_pm[j] -= eps

                w_mp[i] -= eps
                w_mp[j] += eps

                w_mm[i] -= eps
                w_mm[j] -= eps

                hessian[i, j] = (func(w_pp) - func(w_pm) - func(w_mp) + func(w_mm)) / (4.0 * eps * eps)

        return hessian

    @classmethod
    def run_optimization(
        cls,
        func: Callable[[np.ndarray], float],
        initial_w: np.ndarray,
        optimizer: str = "adam",
        lr: float = 0.05,
        max_iters: int = 100,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> Dict[str, Any]:
        """
        Runs optimization with full trajectory recording and divergence guards.
        Supported algorithms: 'gd', 'momentum', 'rmsprop', 'adam'.
        """
        w = np.asarray(initial_w, dtype=np.float64).copy()
        trajectory: List[List[float]] = [w.tolist()]
        losses: List[float] = [func(w)]
        grad_norms: List[float] = []

        # Internal state variables for optimizers
        v = np.zeros_like(w)  # 1st moment / velocity
        s = np.zeros_like(w)  # 2nd raw moment (RMSprop / Adam)
        diverged = False

        for t in range(1, max_iters + 1):
            grad = cls.compute_gradient(func, w)
            grad_norm = float(np.linalg.norm(grad))
            grad_norms.append(grad_norm)

            # Divergence guard: prevent NaN or explosion
            if not np.isfinite(grad_norm) or grad_norm > 1e6 or not np.isfinite(w).all():
                diverged = True
                break

            # Optimizer Step Rules
            if optimizer.lower() == "gd":
                # Vanilla Gradient Descent: w = w - lr * grad
                w -= lr * grad

            elif optimizer.lower() == "momentum":
                # Momentum: v = beta1 * v + (1 - beta1) * grad; w = w - lr * v
                v = beta1 * v + (1.0 - beta1) * grad
                w -= lr * v

            elif optimizer.lower() == "rmsprop":
                # RMSprop: s = beta2 * s + (1 - beta2) * (grad^2); w = w - lr * grad / (sqrt(s) + eps)
                s = beta2 * s + (1.0 - beta2) * (grad ** 2)
                w -= lr * grad / (np.sqrt(s) + eps)

            elif optimizer.lower() == "adam":
                # Adam: Adaptive Moment Estimation with bias correction
                v = beta1 * v + (1.0 - beta1) * grad
                s = beta2 * s + (1.0 - beta2) * (grad ** 2)
                # Bias-corrected moments
                v_corrected = v / (1.0 - beta1 ** t)
                s_corrected = s / (1.0 - beta2 ** t)
                w -= lr * v_corrected / (np.sqrt(s_corrected) + eps)

            else:
                raise ValueError(f"Unknown optimizer: {optimizer}")

            current_loss = func(w)
            trajectory.append(w.tolist())
            losses.append(current_loss)

            # Early stopping check if gradient is near zero (converged to stationary point)
            if grad_norm < 1e-5:
                break

        return {
            "optimizer": optimizer,
            "converged": not diverged,
            "iterations_run": len(trajectory) - 1,
            "final_weights": w.tolist(),
            "final_loss": losses[-1],
            "trajectory": trajectory,
            "losses": losses,
            "grad_norms": grad_norms,
        }