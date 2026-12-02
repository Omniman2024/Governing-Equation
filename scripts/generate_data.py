"""Generates the clean small-angle damped pendulum dataset and saves it as .npz"""
import os
import sys
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.simulator import PendulumParams, SimConfig, simulate_trajectories, save_dataset

def main():
    params = PendulumParams(b=0.1, m=0.25, g=9.81, L=2.5)
    config = SimConfig(n_trajectories=100,t_span=(0.0, 10.0),dt=0.02,theta0_range=(-0.1, 0.1),omega0_range=(0.0, 0.0),samples_per_traj=10,seed=42)
    print("Simulating clean pendulum trajectories...")
    dataset = simulate_trajectories(params, config)
    out_path = os.path.join("data", "raw", "small_angle_clean.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if os.path.exists(out_path):
        os.remove(out_path)
        print(f"Removed existing file: {out_path}")

    save_dataset(dataset, out_path)

    alpha_true = dataset["sample_alpha_true"]
    bwd_rmse = np.sqrt(np.mean((dataset["sample_alpha_bwd"] - alpha_true) ** 2))
    ctr_rmse = np.sqrt(np.mean((dataset["sample_alpha_ctr"] - alpha_true) ** 2))

    print(f"Created new dataset: {out_path}")
    print(f"Trajectories shape : {dataset['theta'].shape}")
    print(f"Regression samples : {len(alpha_true)}")
    print(f"True coeffs        : -g/L = {params.c_sin_theta:.4f}, -b/m = {params.c_omega:.4f}")
    print(f"Backward Diff RMSE : {bwd_rmse:.6e}")
    print(f"Central Diff RMSE  : {ctr_rmse:.6e}")

if __name__ == "__main__":
    main()