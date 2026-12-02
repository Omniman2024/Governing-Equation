"""Generates a single noisy small-angle pendulum dataset with zero-mean Gaussian noise"""
import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.simulator import save_dataset


def add_noise_and_sample(clean_data, sigma, samples_per_traj=10, seed=42):
    """Adds zero-mean Gaussian noise to clean trajectories and computes noisy finite differences"""
    np.random.seed(seed)
    theta_clean = clean_data["theta"]
    omega_clean = clean_data["omega"]
    alpha_true = clean_data["alpha_true"]
    dt = float(clean_data["dt"])
    n_trajectories, n_steps = theta_clean.shape
    theta_noisy = theta_clean + np.random.normal(0.0, sigma, size=theta_clean.shape)
    omega_noisy = omega_clean + np.random.normal(0.0, sigma, size=omega_clean.shape)
    sample_theta, sample_omega = [], []
    sample_alpha_true, sample_alpha_bwd, sample_alpha_ctr = [], [], []
    interior_indices = np.arange(1, n_steps - 1)
    for i in range(n_trajectories):
        idx = np.random.choice(interior_indices, size=samples_per_traj, replace=False)
        sample_theta.append(theta_noisy[i, idx])
        sample_omega.append(omega_noisy[i, idx])
        sample_alpha_true.append(alpha_true[i, idx])
        bwd = (omega_noisy[i, idx] - omega_noisy[i, idx - 1]) / dt
        ctr = (omega_noisy[i, idx + 1] - omega_noisy[i, idx - 1]) / (2.0 * dt)
        sample_alpha_bwd.append(bwd)
        sample_alpha_ctr.append(ctr)
    return {"t": clean_data["t"],"dt": clean_data["dt"],"sigma": np.array(sigma),"true_coeffs": clean_data["true_coeffs"],"sample_theta": np.concatenate(sample_theta),"sample_omega": np.concatenate(sample_omega),"sample_alpha_true": np.concatenate(sample_alpha_true),"sample_alpha_bwd": np.concatenate(sample_alpha_bwd),"sample_alpha_ctr": np.concatenate(sample_alpha_ctr)}

def main():
    clean_path = os.path.join("data", "raw", "small_angle_clean.npz")
    if not os.path.exists(clean_path):
        raise FileNotFoundError(f"Clean dataset not found at {clean_path}. Run `python scripts/generate_data.py` first")
    clean_data = np.load(clean_path)
    sigma = 1e-3
    print(f"Generating noisy dataset (zero-mean Gaussian, sigma = {sigma})...")
    noisy_dataset = add_noise_and_sample(clean_data, sigma=sigma, samples_per_traj=10, seed=42)
    out_path = os.path.join("data", "noisy", "small_angle_noisy.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
        print(f"Removed existing file: {out_path}")
    save_dataset(noisy_dataset, out_path)
    alpha_true = noisy_dataset["sample_alpha_true"]
    bwd_rmse = np.sqrt(np.mean((noisy_dataset["sample_alpha_bwd"] - alpha_true) ** 2))
    ctr_rmse = np.sqrt(np.mean((noisy_dataset["sample_alpha_ctr"] - alpha_true) ** 2))
    print(f"Created new dataset: {out_path}")
    print(f"Backward Diff RMSE : {bwd_rmse:.6f}")
    print(f"Central Diff RMSE  : {ctr_rmse:.6f}")

if __name__ == "__main__":
    main()