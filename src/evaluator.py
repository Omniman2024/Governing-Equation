import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.library import FEATURE_NAMES

def format_equation(coefs, tol=1e-2):
    """Formats a 28-element coefficient vector into a readable ODE string"""
    terms = []
    for name, w in zip(FEATURE_NAMES, coefs):
        if abs(w) >= tol:
            sign = "+" if w >= 0 else "-"
            terms.append(f"{sign} {abs(w):.4f}*{name}")
    if not terms:
        return "d2theta/dt2 = 0"
    eq = " ".join(terms)
    return "d2theta/dt2 = " + (eq[2:] if eq.startswith("+ ") else eq)

def evaluate_solvers(coef_df, X_raw, alpha_true):
    """Computes sparsity (active terms) and acceleration RMSE per solver"""
    alpha_centered = alpha_true - np.mean(alpha_true)
    rows = []
    for solver in coef_df.columns:
        w = coef_df[solver].values
        active_terms = int(np.sum(np.abs(w) > 1e-2))
        pred = X_raw @ w
        pred_centered = pred - np.mean(pred)
        accel_rmse = float(np.sqrt(np.mean((pred_centered - alpha_centered) ** 2)))
        rows.append({"Solver": solver, "Active Terms": active_terms, "Accel RMSE": accel_rmse})
    return pd.DataFrame(rows).set_index("Solver")

def plot_feature_scatter(theta, omega, alpha, g_over_L, b_over_m, out_path, title=None):
    """Reproduces Fig. 2.11: 3x3 scatter grid of acceleration vs. dictionary terms."""
    panels = [(theta, r"$\theta$"),(theta**3, r"$\theta^3$"),(np.sin(theta), r"$\sin\theta$"),(omega, r"$\dot{\theta}$"),(omega**2, r"$\dot{\theta}^2$"),((theta**2) * omega, r"$\theta^2\dot{\theta}$"),(b_over_m * omega + g_over_L * np.sin(theta), r"$\frac{b}{m}\dot{\theta} + \frac{g}{L}\sin\theta$"),(b_over_m * omega + g_over_L * (theta - (theta**3) / 6.0),r"$\frac{b}{m}\dot{\theta} + \frac{g}{L}\theta - \frac{g}{6L}\theta^3$"),(b_over_m * omega + g_over_L * (theta - (theta**3) / 6.0 + (theta**5) / 120.0),r"$\frac{b}{m}\dot{\theta} + \frac{g}{L}\theta - \frac{g}{6L}\theta^3 + \frac{g}{120L}\theta^5$")]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), sharey=True)
    for idx, (ax, (x_vals, xlabel)) in enumerate(zip(axes.flat, panels)):
        ax.scatter(x_vals, alpha, s=2.5, color="black", alpha=0.7, edgecolors="none")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
        if idx % 3 == 0:
            ax.set_ylabel(r"$\ddot{\theta}$", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=12, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

def plot_coefficient_magnitudes(coef_df, g_over_L, b_over_m, out_path, title=None, ylim=None):
    """Reproduces Fig. 2.12: |coefficient| across the 21 dictionary elements vs. true values."""
    subset_terms = [("theta", r"$\theta$"),("theta^2", r"$\theta^2$"),("theta^3", r"$\theta^3$"),("theta^4", r"$\theta^4$"),("theta^5", r"$\theta^5$"),("cos(theta)", r"$\cos\theta$"),("sin(theta)", r"$\sin\theta$"),("sin^2(theta)", r"$\sin^2\theta$"),("cos^2(theta)", r"$\cos^2\theta$"),("omega", r"$\dot{\theta}$"),("omega^2", r"$\dot{\theta}^2$"),("omega^3", r"$\dot{\theta}^3$"),("omega^4", r"$\dot{\theta}^4$"),("omega^5", r"$\dot{\theta}^5$"),("cos(omega)", r"$\cos\dot{\theta}$"),("sin(omega)", r"$\sin\dot{\theta}$"),("sin^2(omega)", r"$\sin^2\dot{\theta}$"),("cos^2(omega)", r"$\cos^2\dot{\theta}$"),("theta*omega", r"$\theta\dot{\theta}$"),("theta^2*omega", r"$\theta^2\dot{\theta}$"),("theta*omega^2", r"$\theta\dot{\theta}^2$")]
    keys = [k for k, _ in subset_terms]
    labels = [lbl for _, lbl in subset_terms]
    x = np.arange(len(keys))
    true_vals = np.zeros(len(keys))
    true_vals[keys.index("sin(theta)")] = g_over_L
    true_vals[keys.index("omega")] = b_over_m
    fig, ax= plt.subplots(figsize=(11, 4.2))
    ax.scatter(x, true_vals, marker="o", s=45, facecolors="none", edgecolors="C0", linewidths=1.2, label="true")
    solver_styles = [("Lasso", "lasso", dict(marker="^", s=45, facecolors="none", edgecolors="C1", linewidths=1.2)),("ElNet (a=0.9)", r"elnet $\alpha = 0.9$", dict(marker="*", s=50, color="C2")),("ElNet (a=0.5)", r"elnet $\alpha = 0.5$", dict(marker="p", s=45, facecolors="none", edgecolors="C3", linewidths=1.2)),("Ridge", "ridge", dict(marker=">", s=45, facecolors="none", edgecolors="C4", linewidths=1.2)),("OLS", "least squares", dict(marker=".", s=35, color="C5"))]
    for col_name, legend_label, style in solver_styles:
        vals = np.abs(coef_df.loc[keys, col_name].values)
        ax.scatter(x, vals, label=legend_label, **style)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=70, fontsize=9)
    ax.set_ylabel("|coefficient|", fontsize=10)
    if ylim is not None:
        ax.set_ylim(ylim)
    if title:
        ax.set_title(title, fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()