"""Runs the 5 book regression solvers on the noisy small-angle pendulum dataset"""
import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.library import build_dictionary, normalize_system
from src.solvers import fit_all_solvers, summarize_active_terms
from src.evaluator import (evaluate_solvers,format_equation,plot_feature_scatter,plot_coefficient_magnitudes)

def save_csv_fresh(df, filepath):
    """Creates parent directories, removes any existing file, and saves the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath)

def main():
    data_path = os.path.join("data", "noisy", "small_angle_noisy.npz")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Noisy dataset not found at {data_path}. Run `python scripts/generate_noisy_data.py` first")
    data = np.load(data_path)
    theta = data["sample_theta"]
    omega = data["sample_omega"]
    alpha_true = data["sample_alpha_true"]
    sigma = float(data["sigma"])
    g_over_L = abs(float(data["true_coeffs"][0]))
    b_over_m = abs(float(data["true_coeffs"][1]))
    X_raw = build_dictionary(theta, omega)
    targets = {"backward_diff": data["sample_alpha_bwd"],"central_diff": data["sample_alpha_ctr"]}
    out_dir = os.path.join("results", "noisy")
    plot_dir = os.path.join(out_dir, "plots")
    for method_name, y_target in targets.items():
        print("\n" + "=" * 70)
        print(f"NOISY BENCHMARK (sigma = {sigma:.1e}) | Derivative Method: {method_name}")
        print("=" * 70)
        system = normalize_system(X_raw, y_target)
        print(f"Condition number of normalized Theta: {system.condition_number():.3e}")
        coef_df = fit_all_solvers(system, seed=42)
        metrics_df = evaluate_solvers(coef_df, X_raw, alpha_true)
        print("\n--- Active Coefficients (|w| > 0.05) ---")
        print(summarize_active_terms(coef_df, tol=0.05).round(4))
        print("\n--- Evaluation Metrics ---")
        print(metrics_df.round(6))
        print("\n--- Discovered Equations (Elastic Net vs. Lasso) ---")
        for name in ["ElNet (a=0.9)", "Lasso"]:
            print(f"  {name:14s}: {format_equation(coef_df[name].values, tol=1e-2)}")
        coef_path = os.path.join(out_dir, f"coefficients_{method_name}.csv")
        metrics_path = os.path.join(out_dir, f"metrics_{method_name}.csv")
        save_csv_fresh(coef_df, coef_path)
        save_csv_fresh(metrics_df, metrics_path)
        scatter_path = os.path.join(plot_dir, f"fig2_11_scatter_{method_name}.png")
        coef_plot_path = os.path.join(plot_dir, f"fig2_12_coeffs_{method_name}.png")
        plot_feature_scatter(theta, omega, y_target, g_over_L, b_over_m, scatter_path,title=f"Noisy (sigma={sigma:.1e}, {method_name}): Acceleration vs. Dictionary Features")
        plot_coefficient_magnitudes(coef_df, g_over_L, b_over_m, coef_plot_path,title=f"Noisy (sigma={sigma:.1e}, {method_name}): Learned vs. True Coefficients (Zoomed)",ylim=(-0.2, 5.0))
        print(f"\nSaved CSVs : {coef_path}, {metrics_path}")
        print(f"Saved Plots: {scatter_path}, {coef_plot_path}")

if __name__ == "__main__":
    main()