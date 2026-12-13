"""
app.py
MathLab — Interactive Mathematical Foundations of AI/ML.
Thin Streamlit presentation layer powered by tested engines in core/.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import sympy as sp

from core.linear_algebra import LinearAlgebraEngine
from core.optimization import LossFunctions, OptimizationEngine
from core.probability import ProbabilityEngine

# ---------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="MathLab | Mathematical Foundations of AI",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("📐 MathLab — Mathematical Foundations of AI & ML")
st.caption(
    "Interactive mathematical laboratory demonstrating Linear Algebra, SVD, "
    "Multivariate Calculus, Numerical Optimization, and Bayesian Inference."
)


# ---------------------------------------------------------------------
# Helpers & Cached Computations
# ---------------------------------------------------------------------
def _grid_to_polyline(X: np.ndarray, Y: np.ndarray):
    """Converts a 2D meshgrid into None-separated line coordinates for fast Plotly rendering."""
    xs, ys = [], []
    rows, cols = X.shape
    for r in range(rows):
        xs.extend(X[r, :].tolist() + [None])
        ys.extend(Y[r, :].tolist() + [None])
    for c in range(cols):
        xs.extend(X[:, c].tolist() + [None])
        ys.extend(Y[:, c].tolist() + [None])
    return xs, ys


@st.cache_data
def generate_structured_matrix(size: int = 20) -> np.ndarray:
    """Generates a deterministic 2D geometric pattern matrix for SVD compression demos."""
    t = np.linspace(-3, 3, size)
    xx, yy = np.meshgrid(t, t)
    pattern = (
        np.sin(xx) * np.cos(yy)
        + 0.5 * np.exp(-((xx - 1.0) ** 2 + (yy + 1.0) ** 2))
        - 0.6 * np.exp(-((xx + 1.2) ** 2 + (yy - 1.0) ** 2))
    )
    return pattern


@st.cache_data
def compute_surface_grid(func_name: str, resolution: int = 65):
    """Caches 2D/3D loss surface evaluations so optimizer slider updates stay instant."""
    configs = {
        "Quadratic Ravine": (LossFunctions.quadratic_bowl, (-2.5, 2.5), (-2.5, 2.5)),
        "Rosenbrock Valley": (LossFunctions.rosenbrock, (-2.0, 2.0), (-1.0, 3.0)),
        "Beale Function": (LossFunctions.beale, (-4.0, 4.0), (-4.0, 4.0)),
    }
    func, x_lim, y_lim = configs[func_name]
    x = np.linspace(x_lim[0], x_lim[1], resolution)
    y = np.linspace(y_lim[0], y_lim[1], resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(resolution):
        for j in range(resolution):
            Z[i, j] = func(np.array([X[i, j], Y[i, j]]))
    return X, Y, Z, x_lim, y_lim


# ---------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Linear Algebra & SVD",
    "2. Calculus & Curvature (SymPy)",
    "3. 3D Optimizer Arena",
    "4. Probability, Bayes & MAP",
])


# =====================================================================
# TAB 1: LINEAR ALGEBRA, EIGENVECTORS & SVD COMPRESSION
# =====================================================================
with tab1:
    st.subheader("2D Linear Transformations, Eigen-Decomposition & Robust Inversion")

    presets = {
        "Custom": (1.5, 0.5, 0.0, 1.0),
        "Horizontal Shear": (1.0, 1.2, 0.0, 1.0),
        "90° Rotation (Complex Eigenvalues)": (0.0, -1.0, 1.0, 0.0),
        "Symmetric Stretch (Real Orthogonal Eigenvectors)": (2.0, 0.8, 0.8, 1.2),
        "Singular Collapse (Det = 0 → Triggers Pseudoinverse)": (1.0, 2.0, 2.0, 4.0),
    }

    col_ctrl, col_viz = st.columns([1, 2])

    with col_ctrl:
        preset_choice = st.selectbox("Choose a Matrix Preset", list(presets.keys()))
        p = presets[preset_choice]

        c1, c2 = st.columns(2)
        a11 = c1.slider("a₁₁", -3.0, 3.0, float(p[0]), 0.1)
        a12 = c2.slider("a₁₂", -3.0, 3.0, float(p[1]), 0.1)
        a21 = c1.slider("a₂₁", -3.0, 3.0, float(p[2]), 0.1)
        a22 = c2.slider("a₂₂", -3.0, 3.0, float(p[3]), 0.1)

        A = np.array([[a11, a12], [a21, a22]], dtype=np.float64)
        analysis = LinearAlgebraEngine.analyze_matrix(A)
        inv_A, inv_method = LinearAlgebraEngine.robust_inverse(A)
        eig = LinearAlgebraEngine.eigen_decomposition(A)

        m1, m2, m3 = st.columns(3)
        m1.metric("Determinant", f"{analysis['determinant']:.3f}")
        m2.metric("Rank", f"{analysis['rank']} / 2")
        cond_str = "∞" if np.isinf(analysis["condition_number"]) else f"{analysis['condition_number']:.2f}"
        m3.metric("Condition κ(A)", cond_str)

        if analysis["is_ill_conditioned"]:
            st.warning(f"⚠️ Ill-conditioned or singular matrix detected! Auto-switched to: **{inv_method}**")
        else:
            st.success(f"✅ Well-conditioned matrix. Used: **{inv_method}**")

        st.markdown("**Computed Inverse / Pseudoinverse:**")
        st.code(np.array2string(inv_A, precision=4, suppress_small=True))

        if eig["is_real"]:
            vals = np.real(eig["eigenvalues"])
            st.info(f"**Real Eigenvalues:** λ₁ = `{vals[0]:.3f}`, λ₂ = `{vals[1]:.3f}` (shown in gold on the plot)")
        else:
            st.info(
                "**Complex Eigenvalues detected!** Pure rotations do not leave any real vector "
                "on its original line, so no real eigenvectors exist to plot."
            )

    with col_viz:
        grid = LinearAlgebraEngine.transform_grid_2d(A, grid_range=2.0, num_points=9)
        ox, oy = _grid_to_polyline(grid["orig_x"], grid["orig_y"])
        tx, ty = _grid_to_polyline(grid["transformed_x"], grid["transformed_y"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", name="Original Grid", line=dict(color="rgba(160,160,160,0.35)", width=1)))
        fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines", name="Transformed Grid (A·x)", line=dict(color="#00D4FF", width=1.8)))

        # Transformed basis vectors e1 (red) and e2 (green)
        fig.add_trace(go.Scatter(x=[0, a11], y=[0, a21], mode="lines+markers", name="A·e₁", line=dict(color="#FF4B4B", width=4)))
        fig.add_trace(go.Scatter(x=[0, a12], y=[0, a22], mode="lines+markers", name="A·e₂", line=dict(color="#2ECC71", width=4)))

        # Plot real eigenvectors if available
        if eig["is_real"]:
            for idx in range(2):
                v = np.real(eig["eigenvectors"][:, idx])
                lam = np.real(eig["eigenvalues"][idx])
                fig.add_trace(go.Scatter(
                    x=[0, v[0] * lam], y=[0, v[1] * lam],
                    mode="lines+markers",
                    name=f"Eigenvector v{idx+1} (λ={lam:.2f})",
                    line=dict(color="#FFD700", width=3, dash="dash"),
                ))

        fig.update_layout(
            title="Geometric Effect of Matrix A on 2D Space",
            xaxis=dict(range=[-6, 6], zeroline=True, scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[-6, 6], zeroline=True),
            height=520,
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("SVD Low-Rank Matrix Compression (A ≈ Uₖ Σₖ Vₖᵀ)")
    matrix_20 = generate_structured_matrix(20)
    rank_k = st.slider("Select SVD Rank k (number of singular values kept)", 1, 20, 3)
    svd_res = LinearAlgebraEngine.compute_svd(matrix_20, k=rank_k)

    c_svd1, c_svd2, c_svd3 = st.columns([1, 1, 1])
    c_svd1.metric("Energy / Variance Retained", f"{svd_res['energy_retained'] * 100:.2f}%")
    orig_params = 20 * 20
    comp_params = rank_k * (20 + 20 + 1)
    c_svd2.metric("Storage Values Used", f"{comp_params} vs {orig_params} original")
    c_svd3.metric("Reconstruction RMSE", f"{np.sqrt(np.mean((matrix_20 - svd_res['reconstructed'])**2)):.4f}")

    fig_svd = make_subplots(rows=1, cols=3, subplot_titles=("Original 20×20 Matrix", f"Rank-{rank_k} Reconstruction", "Singular Value Spectrum"))
    fig_svd.add_trace(go.Heatmap(z=matrix_20, colorscale="Viridis", showscale=False), row=1, col=1)
    fig_svd.add_trace(go.Heatmap(z=svd_res["reconstructed"], colorscale="Viridis", showscale=False), row=1, col=2)
    fig_svd.add_trace(go.Bar(
        x=list(range(1, 21)),
        y=svd_res["singular_values"],
        marker_color=["#00D4FF" if i < rank_k else "#444" for i in range(20)],
        name="σᵢ",
    ), row=1, col=3)
    fig_svd.update_layout(height=360, template="plotly_dark", showlegend=False)
    st.plotly_chart(fig_svd, use_container_width=True)


# =====================================================================
# TAB 2: SYMBOLIC CALCULUS (SYMPY), JACOBIAN, HESSIAN & CURVATURE
# =====================================================================
with tab2:
    st.subheader("Exact Symbolic Calculus (SymPy) vs Numerical Gradient Checking")

    x_sym, y_sym = sp.symbols("x y")
    sym_functions = {
        "Quadratic Ravine": 0.5 * x_sym**2 + 10 * y_sym**2,
        "Saddle Surface (Indefinite Hessian)": x_sym**2 - y_sym**2,
        "Rosenbrock Valley": (1 - x_sym)**2 + 100 * (y_sym - x_sym**2)**2,
        "Beale Function": (1.5 - x_sym + x_sym * y_sym)**2 + (2.25 - x_sym + x_sym * y_sym**2)**2 + (2.625 - x_sym + x_sym * y_sym**3)**2,
    }

    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        fn_choice = st.selectbox("Select Multivariate Function f(x, y)", list(sym_functions.keys()))
        px = st.slider("Evaluate at x", -2.5, 2.5, 0.5, 0.1)
        py = st.slider("Evaluate at y", -2.5, 2.5, 0.5, 0.1)

        expr = sym_functions[fn_choice]
        grad_expr = [sp.diff(expr, x_sym), sp.diff(expr, y_sym)]
        hess_expr = sp.hessian(expr, (x_sym, y_sym))

        # Evaluate symbolic expressions
        subs = {x_sym: px, y_sym: py}
        exact_grad = np.array([float(g.subs(subs)) for g in grad_expr])
        exact_hess = np.array(hess_expr.subs(subs).tolist(), dtype=np.float64)

        # Evaluate numerical engine for direct comparison
        f_num = sp.lambdify((x_sym, y_sym), expr, "numpy")
        w_pt = np.array([px, py], dtype=np.float64)
        num_grad = OptimizationEngine.compute_gradient(lambda w: float(f_num(w[0], w[1])), w_pt)
        num_hess = OptimizationEngine.compute_hessian(lambda w: float(f_num(w[0], w[1])), w_pt)

        # Classify curvature via Hessian eigenvalues
        h_eigs = np.linalg.eigvalsh(exact_hess)
        if np.all(h_eigs > 1e-6):
            curv_label = "🟢 Positive Definite — Locally Convex (Bowl / Minimum Curvature)"
        elif np.all(h_eigs < -1e-6):
            curv_label = "🔴 Negative Definite — Locally Concave (Peak / Maximum Curvature)"
        elif h_eigs[0] < -1e-6 and h_eigs[1] > 1e-6:
            curv_label = "🟠 Indefinite — Saddle Curvature (Curves Up & Down Simultaneously)"
        else:
            curv_label = "⚪ Semidefinite — Flat / Degenerate Curvature Direction"

        st.markdown(f"**Local Geometry Diagnosis:**\n\n{curv_label}")
        st.caption(f"Hessian Eigenvalues: `[{h_eigs[0]:.3f}, {h_eigs[1]:.3f}]`")

    with col_s2:
        st.markdown("**Exact Symbolic Function:**")
        st.latex(f"f(x, y) = {sp.latex(expr)}")

        st.markdown("**Exact Symbolic Gradient $\\nabla f(x, y)$:**")
        st.latex(r"\nabla f(x, y) = \begin{bmatrix} " + sp.latex(grad_expr[0]) + r" \\ " + sp.latex(grad_expr[1]) + r" \end{bmatrix}")

        st.markdown("**Exact Symbolic Hessian $H(x, y)$:**")
        st.latex(r"H(x, y) = " + sp.latex(hess_expr))

        st.markdown("**Gradient Check: SymPy Analytical vs NumPy Central-Difference**")
        st.dataframe([
            {
                "Component": "∂f/∂x",
                "SymPy Exact": f"{exact_grad[0]:.8f}",
                "NumPy Central-Diff": f"{num_grad[0]:.8f}",
                "Abs Error": f"{abs(exact_grad[0] - num_grad[0]):.2e}",
            },
            {
                "Component": "∂f/∂y",
                "SymPy Exact": f"{exact_grad[1]:.8f}",
                "NumPy Central-Diff": f"{num_grad[1]:.8f}",
                "Abs Error": f"{abs(exact_grad[1] - num_grad[1]):.2e}",
            },
        ], use_container_width=True)


# =====================================================================
# TAB 3: 3D & 2D OPTIMIZER ARENA
# =====================================================================
with tab3:
    st.subheader("Live Optimizer Race: GD vs Momentum vs RMSprop vs Adam")

    col_o1, col_o2, col_o3, col_o4 = st.columns(4)
    surface_name = col_o1.selectbox("Loss Landscape", ["Quadratic Ravine", "Rosenbrock Valley", "Beale Function"])
    lr = col_o2.slider("Learning Rate (α)", 0.001, 0.500, 0.05, 0.001, format="%.3f")
    max_iters = col_o3.slider("Max Iterations", 20, 300, 120, 10)
    selected_opts = col_o4.multiselect(
        "Competing Optimizers",
        ["gd", "momentum", "rmsprop", "adam"],
        default=["gd", "momentum", "rmsprop", "adam"],
    )

    c_start1, c_start2 = st.columns(2)
    start_x = c_start1.slider("Starting x₀", -2.0, 2.0, -1.5, 0.1)
    start_y = c_start2.slider("Starting y₀", -1.0, 2.5, 1.5, 0.1)

    func_map = {
        "Quadratic Ravine": LossFunctions.quadratic_bowl,
        "Rosenbrock Valley": LossFunctions.rosenbrock,
        "Beale Function": LossFunctions.beale,
    }
    target_func = func_map[surface_name]
    X, Y, Z, x_lim, y_lim = compute_surface_grid(surface_name)
    Z_log = np.log1p(np.maximum(Z, 0.0))

    opt_colors = {"gd": "#FF4B4B", "momentum": "#FFA500", "rmsprop": "#A855F7", "adam": "#00D4FF"}
    results = {}
    summary_rows = []

    for opt in selected_opts:
        res = OptimizationEngine.run_optimization(
            target_func,
            initial_w=np.array([start_x, start_y]),
            optimizer=opt,
            lr=lr,
            max_iters=max_iters,
        )
        results[opt] = res
        summary_rows.append({
            "Optimizer": opt.upper(),
            "Status": "✅ Converged / Stable" if res["converged"] else "🛑 Diverged (Caught by Guard)",
            "Steps Run": res["iterations_run"],
            "Final Loss": f"{res['final_loss']:.6f}",
            "Final (x, y)": f"({res['final_weights'][0]:.3f}, {res['final_weights'][1]:.3f})",
        })

    if summary_rows:
        st.dataframe(summary_rows, use_container_width=True)

    p1, p2 = st.columns(2)

    # 2D Contour Race
    with p1:
        fig_2d = go.Figure()
        fig_2d.add_trace(go.Contour(
            x=X[0, :], y=Y[:, 0], z=Z_log,
            colorscale="Cividis", showscale=False, contours=dict(coloring="heatmap"),
        ))
        for opt, res in results.items():
            traj = np.array(res["trajectory"])
            fig_2d.add_trace(go.Scatter(
                x=traj[:, 0], y=traj[:, 1], mode="lines+markers",
                name=opt.upper(),
                line=dict(color=opt_colors[opt], width=3),
                marker=dict(size=4),
            ))
        fig_2d.update_layout(
            title="2D Log-Loss Contour & Trajectories",
            xaxis=dict(range=list(x_lim), title="x"),
            yaxis=dict(range=list(y_lim), title="y"),
            height=460,
            template="plotly_dark",
        )
        st.plotly_chart(fig_2d, use_container_width=True)

    # 3D Interactive Surface Race
    with p2:
        fig_3d = go.Figure()
        fig_3d.add_trace(go.Surface(x=X, y=Y, z=Z_log, colorscale="Viridis", opacity=0.72, showscale=False))
        for opt, res in results.items():
            traj = np.array(res["trajectory"])
            # Clip display coordinates inside surface box for clean 3D rendering
            mask = (
                (traj[:, 0] >= x_lim[0]) & (traj[:, 0] <= x_lim[1])
                & (traj[:, 1] >= y_lim[0]) & (traj[:, 1] <= y_lim[1])
            )
            traj_vis = traj[mask]
            if len(traj_vis) > 0:
                z_vis = np.log1p(np.maximum([target_func(pt) for pt in traj_vis], 0.0)) + 0.08
                fig_3d.add_trace(go.Scatter3d(
                    x=traj_vis[:, 0], y=traj_vis[:, 1], z=z_vis,
                    mode="lines+markers",
                    name=opt.upper(),
                    line=dict(color=opt_colors[opt], width=5),
                    marker=dict(size=3),
                ))
        fig_3d.update_layout(
            title="Interactive 3D Loss Surface (Drag to Rotate)",
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="log(1 + Loss)"),
            height=460,
            template="plotly_dark",
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    # Loss Convergence Curve
    fig_loss = go.Figure()
    for opt, res in results.items():
        fig_loss.add_trace(go.Scatter(
            y=res["losses"], mode="lines", name=opt.upper(),
            line=dict(color=opt_colors[opt], width=2.5),
        ))
    fig_loss.update_layout(
        title="Loss Convergence Curve (Log Scale)",
        xaxis_title="Iteration",
        yaxis_title="Loss f(w)",
        yaxis_type="log",
        height=300,
        template="plotly_dark",
    )
    st.plotly_chart(fig_loss, use_container_width=True)


# =====================================================================
# TAB 4: PROBABILITY, BAYESIAN UPDATING & MLE VS MAP
# =====================================================================
with tab4:
    st.subheader("Bayesian Updating & Why MAP with a Gaussian Prior = L2 (Ridge) Regularization")

    prob_mode = st.radio(
        "Select Probability Lab",
        ["Beta-Binomial Bayesian Updating (Coin / CTR)", "Gaussian MLE vs MAP (L2 Regularization Link)"],
        horizontal=True,
    )

    if prob_mode.startswith("Beta-Binomial"):
        c_b1, c_b2 = st.columns([1, 2])
        with c_b1:
            alpha_p = st.slider("Prior α (Pseudo-Successes)", 0.5, 20.0, 2.0, 0.5)
            beta_p = st.slider("Prior β (Pseudo-Failures)", 0.5, 20.0, 2.0, 0.5)
            trials = st.slider("Observed Trials (n)", 0, 100, 10, 1)
            successes = st.slider("Observed Successes (k)", 0, max(trials, 1), min(8, trials), 1) if trials > 0 else 0

            bb = ProbabilityEngine.beta_binomial_update(alpha_p, beta_p, successes, trials)

            st.metric("MLE Estimate (k / n)", f"{bb['mle']:.3f}" if bb["mle"] is not None else "N/A")
            st.metric("MAP Estimate (Posterior Mode)", f"{bb['map']:.3f}")
            st.metric("Posterior Mean E[θ | Data]", f"{bb['posterior_mean']:.3f}")
            st.caption(f"Updated Posterior: Beta(α={bb['alpha_post']:.1f}, β={bb['beta_post']:.1f})")

        with c_b2:
            fig_bb = go.Figure()
            fig_bb.add_trace(go.Scatter(x=bb["theta_grid"], y=bb["prior_pdf"], name="Prior Beta(α, β)", line=dict(color="#94A3B8", dash="dash", width=2)))
            if trials > 0:
                fig_bb.add_trace(go.Scatter(x=bb["theta_grid"], y=bb["likelihood_curve"], name="Scaled Likelihood", line=dict(color="#F59E0B", dash="dot", width=2)))
            fig_bb.add_trace(go.Scatter(x=bb["theta_grid"], y=bb["posterior_pdf"], name="Posterior Beta(α+k, β+n-k)", fill="tozeroy", line=dict(color="#00D4FF", width=3)))

            if bb["mle"] is not None:
                fig_bb.add_vline(x=bb["mle"], line_dash="dot", line_color="#F59E0B", annotation_text="MLE")
            fig_bb.add_vline(x=bb["map"], line_dash="solid", line_color="#00D4FF", annotation_text="MAP", annotation_position="top left")

            fig_bb.update_layout(
                title="Prior → Likelihood → Posterior Belief Update",
                xaxis_title="Parameter θ (Probability of Success)",
                yaxis_title="Density",
                height=460,
                template="plotly_dark",
            )
            st.plotly_chart(fig_bb, use_container_width=True)

    else:
        c_g1, c_g2 = st.columns([1, 2])
        with c_g1:
            n_samples = st.slider("Sample Size (n)", 2, 500, 10, 1)
            true_mu = st.slider("True Data Mean", -5.0, 5.0, 3.5, 0.5)
            data_sigma = st.slider("Data Noise Std (σ)", 0.5, 5.0, 2.0, 0.1)
            prior_tau = st.slider("Gaussian Prior Std (τ) around 0", 0.2, 5.0, 1.0, 0.1)

            rng = np.random.default_rng(42)
            samples = rng.normal(loc=true_mu, scale=data_sigma, size=n_samples)
            gm = ProbabilityEngine.gaussian_mle_vs_map(samples, prior_mean=0.0, prior_std=prior_tau, known_std=data_sigma)

            st.metric("MLE Mean (Unregularized)", f"{gm['mle_mean']:.3f}")
            st.metric("MAP Mean (Shrunk Toward 0)", f"{gm['map_mean']:.3f}")
            st.metric("Effective L2 Ridge λ = σ² / τ²", f"{gm['l2_regularization_lambda']:.2f}")
            st.info(
                "Notice: With **small n** or **tight prior τ**, MAP pulls the estimate strongly toward 0 "
                "(preventing overfitting). As **n grows large**, data overwhelms the prior and MAP → MLE!"
            )

        with c_g2:
            fig_g = make_subplots(rows=2, cols=1, subplot_titles=("Prior vs Posterior Density (MLE vs MAP Shrinkage)", "Log-Space Log-Likelihood Curve (Underflow-Proof)"), vertical_spacing=0.16)
            fig_g.add_trace(go.Scatter(x=gm["mu_grid"], y=gm["prior_pdf"], name="Prior N(0, τ²)", line=dict(color="#94A3B8", dash="dash")), row=1, col=1)
            fig_g.add_trace(go.Scatter(x=gm["mu_grid"], y=gm["posterior_pdf"], name="Posterior N(μ_MAP, σ_post²)", fill="tozeroy", line=dict(color="#00D4FF", width=3)), row=1, col=1)
            fig_g.add_vline(x=gm["mle_mean"], line_dash="dot", line_color="#F59E0B", annotation_text="MLE", row=1, col=1)
            fig_g.add_vline(x=gm["map_mean"], line_dash="solid", line_color="#00D4FF", annotation_text="MAP", row=1, col=1)

            fig_g.add_trace(go.Scatter(x=gm["mu_grid"], y=gm["log_likelihood_grid"], name="Log-Likelihood", line=dict(color="#2ECC71", width=2.5)), row=2, col=1)
            fig_g.update_layout(height=540, template="plotly_dark")
            fig_g.update_xaxes(title_text="Candidate Mean μ", row=2, col=1)
            fig_g.update_yaxes(title_text="Log-Likelihood", row=2, col=1)
            st.plotly_chart(fig_g, use_container_width=True)