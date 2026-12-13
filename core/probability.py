"""
core/probability.py
Robust Probability, Bayesian Inference, and MLE vs MAP Engine for MathLab.
Uses log-space arithmetic and Log-Sum-Exp stabilization to eliminate floating-point underflow.
"""

from typing import Dict, Any, Optional
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta as beta_dist
from scipy.stats import norm as norm_dist


class ProbabilityEngine:
    """Numerically stable probability and statistical estimation engine."""

    @staticmethod
    def _safe_log(arr: np.ndarray) -> np.ndarray:
        """
        Computes log(x) safely: returns -inf where x == 0 without throwing RuntimeWarning.
        """
        arr = np.asarray(arr, dtype=np.float64)
        with np.errstate(divide="ignore"):
            return np.where(arr > 0.0, np.log(arr), -np.inf)

    @classmethod
    def bayes_discrete(
        cls,
        priors: np.ndarray,
        likelihoods: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Computes discrete Bayesian posterior in log-space using the Log-Sum-Exp trick:
            log P(H_i | E) = log P(E | H_i) + log P(H_i) - logsumexp(log P(E | H_j) + log P(H_j))
        Prevents numerical underflow even when probabilities are extremely tiny (e.g., 1e-300).
        """
        priors = np.asarray(priors, dtype=np.float64)
        likelihoods = np.asarray(likelihoods, dtype=np.float64)

        if priors.ndim != 1 or likelihoods.ndim != 1:
            raise ValueError("Priors and likelihoods must be 1D arrays.")
        if priors.shape != likelihoods.shape:
            raise ValueError(f"Shape mismatch: priors {priors.shape} vs likelihoods {likelihoods.shape}.")
        if np.any(priors < 0) or np.any(likelihoods < 0):
            raise ValueError("Probabilities and likelihoods must be non-negative.")
        if np.sum(priors) <= 0:
            raise ValueError("Sum of priors must be strictly positive.")

        # Normalize priors defensively in case user inputs unnormalized weights
        priors_norm = priors / np.sum(priors)

        log_priors = cls._safe_log(priors_norm)
        log_likelihoods = cls._safe_log(likelihoods)
        log_unnormalized_post = log_priors + log_likelihoods

        if np.all(np.isneginf(log_unnormalized_post)):
            raise ValueError("Evidence P(E) is zero: no hypothesis has non-zero prior * likelihood.")

        # Log-Sum-Exp computes log(sum(exp(x))) without overflowing or underflowing
        log_evidence = float(logsumexp(log_unnormalized_post))
        log_posteriors = log_unnormalized_post - log_evidence
        posteriors = np.exp(log_posteriors)

        return {
            "priors": priors_norm.tolist(),
            "likelihoods": likelihoods.tolist(),
            "posteriors": posteriors.tolist(),
            "log_evidence": log_evidence,
            "evidence": float(np.exp(log_evidence)),
        }

    @classmethod
    def beta_binomial_update(
        cls,
        alpha_prior: float,
        beta_prior: float,
        successes: int,
        trials: int,
        num_points: int = 300,
    ) -> Dict[str, Any]:
        """
        Conjugate Beta-Binomial Bayesian update for estimating a probability theta in [0, 1].
        Prior:      Beta(alpha, beta)
        Likelihood: Binomial(k successes in n trials)
        Posterior:  Beta(alpha + k, beta + n - k)
        """
        if alpha_prior <= 0 or beta_prior <= 0:
            raise ValueError("Beta prior parameters alpha and beta must be strictly positive (> 0).")
        if trials < 0 or successes < 0 or successes > trials:
            raise ValueError("Require 0 <= successes <= trials.")

        failures = trials - successes
        alpha_post = alpha_prior + successes
        beta_post = beta_prior + failures

        # MLE estimate (purely from observed data)
        mle = float(successes / trials) if trials > 0 else None

        # Posterior Mean (Expected value under posterior)
        posterior_mean = float(alpha_post / (alpha_post + beta_post))

        # MAP estimate (Mode of Beta posterior) with boundary edge-case protection
        if alpha_post > 1.0 and beta_post > 1.0:
            map_est = float((alpha_post - 1.0) / (alpha_post + beta_post - 2.0))
        elif alpha_post <= 1.0 and beta_post > 1.0:
            map_est = 0.0
        elif alpha_post > 1.0 and beta_post <= 1.0:
            map_est = 1.0
        else:
            # U-shaped or flat uniform distribution: fallback to posterior mean
            map_est = posterior_mean

        # Grid for smooth plotting (avoid exact 0 and 1 where Beta PDF can blow up to inf)
        theta = np.linspace(0.001, 0.999, num_points)
        prior_pdf = beta_dist.pdf(theta, alpha_prior, beta_prior)
        posterior_pdf = beta_dist.pdf(theta, alpha_post, beta_post)

        # Normalized log-space likelihood curve for visual comparison on the same y-scale
        if trials > 0:
            log_lik = successes * np.log(theta) + failures * np.log(1.0 - theta)
            log_lik_shifted = log_lik - np.max(log_lik)
            likelihood_scaled = np.exp(log_lik_shifted)
            # Scale peak to match posterior peak for clean visualization
            likelihood_scaled = likelihood_scaled * (np.max(posterior_pdf) / (np.max(likelihood_scaled) + 1e-12))
        else:
            likelihood_scaled = np.ones_like(theta)

        return {
            "alpha_post": float(alpha_post),
            "beta_post": float(beta_post),
            "mle": mle,
            "map": map_est,
            "posterior_mean": posterior_mean,
            "theta_grid": theta,
            "prior_pdf": prior_pdf,
            "likelihood_curve": likelihood_scaled,
            "posterior_pdf": posterior_pdf,
        }

    @classmethod
    def gaussian_mle_vs_map(
        cls,
        data: np.ndarray,
        prior_mean: float = 0.0,
        prior_std: float = 1.0,
        known_std: Optional[float] = None,
        num_points: int = 300,
    ) -> Dict[str, Any]:
        """
        Compares MLE vs MAP for estimating the mean of a Normal distribution.
        Demonstrates why MAP with a Gaussian prior N(0, tau^2) is mathematically equivalent
        to L2 (Ridge) Regularization! Uses log-space likelihood to prevent underflow on large n.
        """
        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 1 or len(data) == 0:
            raise ValueError("Data must be a non-empty 1D array.")
        if not np.all(np.isfinite(data)):
            raise ValueError("Data contains non-finite values (NaN or Inf).")
        if prior_std <= 0:
            raise ValueError("Prior standard deviation must be strictly positive (> 0).")

        n = len(data)
        sample_mean = float(np.mean(data))

        if known_std is not None:
            if known_std <= 0:
                raise ValueError("Known data standard deviation must be strictly positive (> 0).")
            data_std = float(known_std)
        else:
            # Sample std with floor guard if all data points are identical
            data_std = float(np.std(data, ddof=1)) if n > 1 else 1.0
            data_std = max(data_std, 1e-6)

        # Precision (inverse variance) weights
        data_precision = n / (data_std ** 2)
        prior_precision = 1.0 / (prior_std ** 2)

        # Exact closed-form estimates
        mle_mean = sample_mean
        posterior_var = 1.0 / (data_precision + prior_precision)
        posterior_std = float(np.sqrt(posterior_var))
        map_mean = float((data_precision * sample_mean + prior_precision * prior_mean) * posterior_var)

        # Effective L2 shrinkage lambda = sigma^2 / tau^2
        l2_lambda = float((data_std ** 2) / (prior_std ** 2))

        # Log-space log-likelihood evaluated across candidate means (never underflows!)
        span = max(3.5 * prior_std, 3.5 * data_std / np.sqrt(n), abs(sample_mean - prior_mean) + 2.0)
        center = 0.5 * (sample_mean + prior_mean)
        mu_grid = np.linspace(center - span, center + span, num_points)

        # Vectorized log-likelihood: sum_i log N(x_i | mu, data_std)
        log_likelihood_grid = np.sum(
            norm_dist.logpdf(data[:, None], loc=mu_grid[None, :], scale=data_std),
            axis=0,
        )
        prior_pdf = norm_dist.pdf(mu_grid, loc=prior_mean, scale=prior_std)
        posterior_pdf = norm_dist.pdf(mu_grid, loc=map_mean, scale=posterior_std)

        return {
            "n_samples": n,
            "mle_mean": mle_mean,
            "map_mean": map_mean,
            "posterior_std": posterior_std,
            "l2_regularization_lambda": l2_lambda,
            "mu_grid": mu_grid,
            "prior_pdf": prior_pdf,
            "posterior_pdf": posterior_pdf,
            "log_likelihood_grid": log_likelihood_grid,
        }