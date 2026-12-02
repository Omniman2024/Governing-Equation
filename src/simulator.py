import os
import numpy as np
from scipy.integrate import solve_ivp


class PendulumParams:
    """Physical parameters"""
    def __init__(self, b=0.1, m=0.25, g=9.81, L=2.5):
        self.b = b
        self.m = m
        self.g = g
        self.L = L
        self.c_omega = -b / m
        self.c_sin_theta = -g / L

class SimConfig:
    """Simulation and sampling configuration"""
    def __init__(self,n_trajectories=100,samples_per_traj=10,t_span=(0.0, 10.0),dt=0.02,theta0_range=(-0.1, 0.1),omega0_range=(0.0, 0.0),seed=42):
        self.n_trajectories = n_trajectories
        self.samples_per_traj = samples_per_traj
        self.t_span = t_span
        self.dt = dt
        self.theta0_range = theta0_range
        self.omega0_range = omega0_range
        self.seed = seed

def pendulum_ode(t, state, params):
    """First-order state-space ODE"""
    theta, omega = state
    dtheta_dt = omega
    domega_dt = params.c_omega * omega + params.c_sin_theta * np.sin(theta)
    return [dtheta_dt, domega_dt]

def simulate_trajectories(params, config):
    """Integrates the pendulum ODE and extracts sampled regression snapshots"""
    np.random.seed(config.seed)
    t_eval = np.arange(config.t_span[0], config.t_span[1], config.dt)
    n_steps = len(t_eval)
    theta = np.zeros((config.n_trajectories, n_steps))
    omega = np.zeros((config.n_trajectories, n_steps))
    alpha_true = np.zeros((config.n_trajectories, n_steps))

    for i in range(config.n_trajectories):
        theta0 = np.random.uniform(config.theta0_range[0], config.theta0_range[1])
        omega0 = np.random.uniform(config.omega0_range[0], config.omega0_range[1])
        sol = solve_ivp(fun=lambda t, y: pendulum_ode(t, y, params),t_span=config.t_span,y0=[theta0, omega0],t_eval=t_eval,method="RK45",rtol=1e-10,atol=1e-12)
        th, om = sol.y[0], sol.y[1]
        theta[i] = th
        omega[i] = om
        alpha_true[i] = params.c_omega * om + params.c_sin_theta * np.sin(th)

    sample_theta, sample_omega = [], []
    sample_alpha_true, sample_alpha_bwd, sample_alpha_ctr = [], [], []
    interior_indices = np.arange(1, n_steps - 1)

    for i in range(config.n_trajectories):
        idx = np.random.choice(interior_indices, size=config.samples_per_traj, replace=False)
        sample_theta.append(theta[i, idx])
        sample_omega.append(omega[i, idx])
        sample_alpha_true.append(alpha_true[i, idx])
        bwd = (omega[i, idx] - omega[i, idx - 1]) / config.dt
        ctr = (omega[i, idx + 1] - omega[i, idx - 1]) / (2.0 * config.dt)
        sample_alpha_bwd.append(bwd)
        sample_alpha_ctr.append(ctr)

    return {"t": t_eval,"dt": np.array(config.dt),"true_coeffs": np.array([params.c_sin_theta, params.c_omega]),"theta": theta,"omega": omega,"alpha_true": alpha_true,"sample_theta": np.concatenate(sample_theta),"sample_omega": np.concatenate(sample_omega),"sample_alpha_true": np.concatenate(sample_alpha_true),"sample_alpha_bwd": np.concatenate(sample_alpha_bwd),"sample_alpha_ctr": np.concatenate(sample_alpha_ctr)}

def save_dataset(dataset, filepath):
    """Saves the dataset dictionary as a compressed .npz archive."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.savez_compressed(filepath, **dataset)