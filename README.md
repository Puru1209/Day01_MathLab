# 📐 MathLab — Interactive Mathematical Foundations of AI & ML

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://day01mathlab-puruiitb.streamlit.app)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/Pytest-14%20Passed-brightgreen)

**Day 01 / 30 — End-to-End AI & ML Engineering Series**

An interactive mathematical laboratory built from first principles to visualize and verify the core mathematical engines powering modern machine learning: **Linear Algebra & SVD**, **Multivariate Calculus (SymPy)**, **Numerical Optimization**, and **Log-Space Bayesian Inference**.

---

## 🏗️ System Architecture

```text
Day01_MathLab/
├── core/
│   ├── linear_algebra.py   # Transformations, Eigenvalues, Truncated SVD, Moore-Penrose Inverse
│   ├── optimization.py     # Central-Diff Gradient/Hessian, GD, Momentum, RMSprop, Adam
│   └── probability.py      # Log-Space Bayes (Log-Sum-Exp), Beta-Binomial, Gaussian MLE vs MAP
├── tests/
│   └── test_mathlab.py     # 14 automated tests incl. SymPy analytical gradient checking
├── app.py                  # Thin Streamlit + Plotly interactive presentation layer
└── requirements.txt        # Pinned dependencies for reproducible cloud deployment
```

---

## 🛡️ Engineering Robustness Highlights

| Challenge | Standard Tutorial Approach | MathLab Production Approach |
| :--- | :--- | :--- |
| **Singular Matrices** | Calls `np.linalg.inv(A)` → crashes with `LinAlgError` | Monitors condition number $\kappa(A)$; auto-falls back to **SVD Moore-Penrose Pseudoinverse** |
| **Probability Underflow** | Multiplies raw probabilities $\prod P(x_i) \to 0.0$ | Computes in **Log-Space** + **Log-Sum-Exp** (tested stable at $10{,}000$ samples & $10^{-250}$ likelihoods) |
| **Exploding Gradients** | Crashes with `OverflowError` on high learning rates | Built-in **Divergence Guard** halts gracefully and reports instability without crashing |
| **Derivative Accuracy** | Unverified forward finite differences $O(h)$ | **Central Finite Differences $O(h^2)$** cross-verified against exact **SymPy** analytical calculus |

---

## 🚀 Run Locally

```bash
git clone https://github.com/Puru1209/Day01_MathLab.git
cd Day01_MathLab
pip install -r requirements.txt

# 1. Run automated mathematical verification suite (14 tests)
python -m pytest -v

# 2. Launch interactive dashboard
python -m streamlit run app.py
```