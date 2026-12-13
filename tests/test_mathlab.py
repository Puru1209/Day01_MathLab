"""
tests/test_mathlab.py
Automated Mathematical Verification & Edge-Case Test Suite for MathLab.
Covers: Linear Algebra axioms, SymPy Gradient/Hessian Checking, Optimizer Divergence Guards,
and Log-Space Probability Stability.
"""

import numpy as np
import pytest
import sympy as sp

from core.linear_algebra import LinearAlgebraEngine
from core.optimization import LossFunctions, OptimizationEngine
from core.probability import ProbabilityEngine


# =====================================================================
# 1. LINEAR ALGEBRA ROBUSTNESS & AXIOM TESTS
# =====================================================================

class TestLinearAlgebraEngine:

    def test_rejects_invalid_inputs(self):
        """Guard must reject 1D arrays and NaN/Inf values upfront."""
        with pytest.raises(ValueError, match="2D matrix"):
            LinearAlgebraEngine.validate_matrix(np.array([1.0, 2.0, 3.0]))

        with pytest.raises(ValueError, match="non-finite"):
            LinearAlgebraEngine.validate_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))

    def test_well_conditioned_inverse(self):
        """Well-conditioned square matrix should use standard inverse and satisfy A @ A^-1 = I."""
        A = np.array([[4.0, 1.0], [2.0, 3.0]])
        inv_A, method = LinearAlgebraEngine.robust_inverse(A)
        assert "Standard Inversion" in method
        assert np.allclose(A @ inv_A, np.eye(2), atol=1e-10)

    def test_singular_matrix_moore_penrose_axiom(self):
        """Singular matrix must NOT crash; must fall back to SVD pseudoinverse satisfying A @ A+ @ A = A."""
        singular = np.array([[1.0, 2.0], [2.0, 4.0]])
        inv_A, method = LinearAlgebraEngine.robust_inverse(singular)
        assert "Pseudoinverse" in method
        assert np.allclose(singular @ inv_A @ singular, singular, atol=1e-10)

    def test_eigen_identity(self):
        """Verify fundamental eigenvalue equation: A * v = lambda * v."""
        A = np.array([[3.0, 1.0], [0.0, 2.0]])
        res = LinearAlgebraEngine.eigen_decomposition(A)
        for i in range(len(res["eigenvalues"])):
            lam = res["eigenvalues"][i]
            v = res["eigenvectors"][:, i]
            assert np.allclose(A @ v, lam * v, atol=1e-10)

    def test_svd_reconstruction_and_truncation(self):
        """Full SVD must reconstruct A exactly; rank-1 SVD must retain <= 100% energy."""
        A = np.array([[3.0, 2.0, 2.0], [2.0, 3.0, -2.0]])
        full_svd = LinearAlgebraEngine.compute_svd(A)
        assert np.allclose(full_svd["reconstructed"], A, atol=1e-10)
        assert np.isclose(full_svd["energy_retained"], 1.0)

        rank1_svd = LinearAlgebraEngine.compute_svd(A, k=1)
        assert 0.0 < rank1_svd["energy_retained"] < 1.0


# =====================================================================
# 2. CALCULUS (SYMPY GRADIENT CHECK) & OPTIMIZATION TESTS
# =====================================================================

class TestOptimizationEngine:

    def test_gradient_and_hessian_against_sympy(self):
        """
        Gold-standard Gradient Check:
        Symbolically differentiate Rosenbrock using SymPy and prove our numerical
        central-difference Gradient and Hessian match the exact analytical calculus.
        """
        x_sym, y_sym = sp.symbols("x y")
        rosen_expr = (1 - x_sym) ** 2 + 100 * (y_sym - x_sym ** 2) ** 2

        # Exact symbolic gradient & Hessian
        exact_grad_expr = [sp.diff(rosen_expr, v) for v in (x_sym, y_sym)]
        exact_hess_expr = sp.hessian(rosen_expr, (x_sym, y_sym))

        test_point = np.array([-1.2, 0.8])
        subs = {x_sym: test_point[0], y_sym: test_point[1]}

        exact_grad = np.array([float(g.subs(subs)) for g in exact_grad_expr])
        exact_hess = np.array(exact_hess_expr.subs(subs).tolist(), dtype=np.float64)

        num_grad = OptimizationEngine.compute_gradient(LossFunctions.rosenbrock, test_point)
        num_hess = OptimizationEngine.compute_hessian(LossFunctions.rosenbrock, test_point)

        assert np.allclose(num_grad, exact_grad, rtol=1e-5, atol=1e-5)
        assert np.allclose(num_hess, exact_hess, rtol=1e-3, atol=1e-3)

    @pytest.mark.parametrize("opt_name,lr", [
        ("gd", 0.05),
        ("momentum", 0.05),
        ("rmsprop", 0.1),
        ("adam", 0.15),
    ])
    def test_all_optimizers_reduce_loss(self, opt_name, lr):
        """Every supported optimizer must converge and substantially lower loss on quadratic bowl."""
        start = np.array([-1.5, 1.5])
        initial_loss = LossFunctions.quadratic_bowl(start)
        res = OptimizationEngine.run_optimization(
            LossFunctions.quadratic_bowl, start, optimizer=opt_name, lr=lr, max_iters=150
        )
        assert res["converged"] is True
        assert res["final_loss"] < initial_loss * 0.01

    def test_divergence_guard_catches_exploding_lr(self):
        """An absurdly high learning rate must trigger the Divergence Guard gracefully instead of crashing."""
        start = np.array([-2.0, 2.0])
        res = OptimizationEngine.run_optimization(
            LossFunctions.quadratic_bowl, start, optimizer="gd", lr=10.0, max_iters=100
        )
        assert res["converged"] is False


# =====================================================================
# 3. PROBABILITY, BAYES & LOG-SPACE STABILITY TESTS
# =====================================================================

class TestProbabilityEngine:

    def test_bayes_discrete_underflow_resistance(self):
        """Log-Sum-Exp must compute exact normalized posteriors even at 1e-250 likelihoods."""
        res = ProbabilityEngine.bayes_discrete([0.01, 0.99], [1e-250, 1e-252])
        assert np.isclose(sum(res["posteriors"]), 1.0, atol=1e-12)
        assert res["posteriors"][0] > res["posteriors"][1]

    def test_beta_binomial_boundary_map_edge_case(self):
        """When alpha_post <= 1 and beta_post > 1, MAP must safely clamp to 0.0 (not negative)."""
        res = ProbabilityEngine.beta_binomial_update(alpha_prior=0.5, beta_prior=2.0, successes=0, trials=2)
        assert res["map"] == 0.0
        assert res["mle"] == 0.0

    def test_gaussian_map_shrinks_toward_prior(self):
        """MAP with Gaussian prior N(0, tau^2) must shrink MLE toward 0 (L2/Ridge behavior)."""
        data = np.array([4.0, 5.0, 6.0, 5.0])
        res = ProbabilityEngine.gaussian_mle_vs_map(data, prior_mean=0.0, prior_std=1.0, known_std=2.0)
        assert np.isclose(res["mle_mean"], 5.0)
        assert 0.0 < res["map_mean"] < res["mle_mean"]
        assert np.all(np.isfinite(res["log_likelihood_grid"]))