# Governing Equation Discovery: Small-Angle Damped Pendulum

A Python pipeline for discovering the governing differential equation of a damped pendulum via sparse regression, adapted from **McClarren's *Machine Learning for Engineers* (Chapter 2, Problem 2.4)**.

This study restricts initial angles to the small-angle regime ($\vert{}\theta_0\vert{} \le 0.1\text{ rad}$), exposing severe feature collinearity ($\theta \approx \sin\theta$), and extends the textbook benchmark by comparing **Backward** vs. **Central** finite-difference derivatives on both **clean** and **noisy** ($\sigma = 10^{-3}$) trajectory data.

---

## Physical System & Methodology

The true governing ODE for the damped pendulum is:

$$\ddot{\theta} = -\frac{g}{L}\sin\theta - \frac{b}{m}\dot{\theta}$$

With $g = 9.81$, $L = 2.5$, $b = 0.1$, and $m = 0.25$, the exact coefficients are **$-g/L = -3.9240$** and **$-b/m = -0.4000$**.

* **Simulation:** 100 trajectories integrated over $t \in [0, 10]\text{ s}$ ($\Delta t = 0.02\text{ s}$) with $\theta_0 \sim \mathcal{U}(-0.1, 0.1)$ and $\omega_0 = 0$; 10 interior points sampled per trajectory ($N = 1000$).
* **Feature Library ($\Theta$):** 28 candidate nonlinear terms (polynomials up to 5th order, trigonometric functions, and cross-terms of $\theta$ and $\dot{\theta}$), mean-centered and $L_2$-normalized before fitting.
* **Derivative Estimation:**
  * **Backward Difference:** $\ddot{\theta}_i \approx \frac{\dot{\theta}_i - \dot{\theta}_{i-1}}{\Delta t}$ which results in $O(\Delta t)$ accuracy.
  * **Central Difference:** $\ddot{\theta}_i \approx \frac{\dot{\theta}_{i+1} - \dot{\theta}_{i-1}}{2\Delta t}$ which results in $O(\Delta t^2)$ accuracy.
* **Regularization Solvers:** Ordinary Least Squares (OLS), Ridge ($L_2$), Elastic Net ($\alpha = 0.5$ and $\alpha = 0.9$), and Lasso ($L_1$).
* **Evaluation:** Active term count ($\vert{}w_j\vert{} > 10^{-2}$) and centered acceleration RMSE against the exact analytical $\ddot{\theta}_{\text{true}}$.

---

## Repository Structure

```text
governing-equation-discovery/
├── data/
│   ├── raw/                     # Clean dataset (generated locally)
│   └── noisy/                   # Noisy dataset (sigma=1e-3, generated locally)
├── results/
│   ├── clean/plots/             # Plots for clean data
│   └── noisy/plots/             # Plots for noisy data
├── scripts/
│   ├── generate_data.py         # Simulates clean trajectories
│   ├── run_clean.py             # Runs all 5 solvers + plots on clean data
│   ├── generate_noisy_data.py   # Injects zero-mean Gaussian noise (sigma=1e-3)
│   └── run_noisy.py             # Runs all 5 solvers + plots on noisy data
├── src/
│   ├── simulator.py             # Pendulum ODE solver & finite differences
│   ├── library.py               # 28-term feature dictionary & normalization
│   ├── solvers.py               # OLS, Ridge, Elastic Net, and Lasso wrappers
│   └── evaluator.py             # Metrics, ODE formatting, and plotting
├── README.md
└── requirements.txt
```

---

## Results and Discussion

### 1. Clean Data Benchmark
*Finite-difference RMSE: Backward = `1.717e-3`, Central = `2.099e-5`*

| Solver | Backward Diff: Active Terms | Backward Diff: Accel RMSE | Central Diff: Active Terms | Central Diff: Accel RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **OLS** | 8 | 0.001716 | 7 | 0.000021 |
| **Ridge** | 8 | 0.001716 | 6 | 0.000021 |
| **Elastic Net ($\alpha = 0.5$)** | 5 | 0.001794 | 6 | 0.000293 |
| **Elastic Net ($\alpha = 0.9$)** | 4 | 0.001963 | 4 | 0.000303 |
| **Lasso** | **2** | 0.001975 | **2** | 0.000446 |


| Backward Difference | Central Difference |
| :---: | :---: |
| ![Clean Scatter Bwd](results/clean/plots/fig2_11_scatter_backward_diff.png) | ![Clean Scatter Ctr](results/clean/plots/fig2_11_scatter_central_diff.png) |
| ![Clean Coeffs Bwd](results/clean/plots/fig2_12_coeffs_backward_diff.png) | ![Clean Coeffs Ctr](results/clean/plots/fig2_12_coeffs_central_diff.png) |

---

### 2. Noisy Data Benchmark ($\sigma = 10^{-3}$ Zero-Mean Gaussian)
*Finite-difference RMSE: Backward = `0.07017` (theory: `0.07071`), Central = `0.03511` (theory: `0.03536`)*

| Solver | Backward Diff: Active Terms | Backward Diff: Accel RMSE | Central Diff: Active Terms | Central Diff: Accel RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **OLS** | 28 | 0.012234 | 28 | 0.005908 |
| **Ridge** | 25 | 0.012499 | 28 | 0.005958 |
| **Elastic Net ($\alpha = 0.5$)** | 11 | 0.011831 | 9 | 0.005136 |
| **Elastic Net ($\alpha = 0.9$)** | 10 | 0.011494 | 8 | 0.004704 |
| **Lasso** | **9** | **0.011113** | **7** | **0.004663** |

| Backward Difference | Central Difference |
| :---: | :---: |
| ![Noisy Scatter Bwd](results/noisy/plots/fig2_11_scatter_backward_diff.png) | ![Noisy Scatter Ctr](results/noisy/plots/fig2_11_scatter_central_diff.png) |
| ![Noisy Coeffs Bwd](results/noisy/plots/fig2_12_coeffs_backward_diff.png) | ![Noisy Coeffs Ctr](results/noisy/plots/fig2_12_coeffs_central_diff.png) |

---

## Key Takeaways

1. **Small-Angle Collinearity ($\theta \approx \sin\theta$):** At $|\theta| \le 0.1$, $\theta$ and $\sin\theta$ are nearly identical. **Lasso** enforces strict sparsity and collapses the entire restoring force onto $\theta$, recovering the linearized harmonic oscillator rather than $\sin\theta$. **OLS, Ridge, and Elastic Net** split the weight roughly 50/50 between $\theta$ and $\sin\theta$ due to $L_2$ grouping.
2. **Central vs. Backward Finite Differences:** On clean data, central differencing cuts truncation error by ~82×, eliminating the $O(\Delta t)$ phase-lag bias that skewed backward-difference damping. Under noise, central differencing halves the derivative noise floor ($\frac{\sqrt{2}\sigma}{2\Delta t}$ vs. $\frac{\sqrt{2}\sigma}{\Delta t}$), cutting every solver's `Accel RMSE` by ~2×.
3. **Bias–Variance Tradeoff Under Noise:** On clean data, OLS/Ridge hit the exact finite-difference error floor. Under $\sigma = 10^{-3}$ noise, OLS and Ridge overfit all 28 library terms, while **Lasso** achieves both the sparsest model (7 terms) and the lowest `Accel RMSE`.

---

## How to Run This Project

### 1. Clone the Repository
```bash
git clone [https://github.com/Omniman2024/governing-equation-discovery.git](https://github.com/Omniman2024/governing-equation-discovery.git)
cd governing-equation-discovery
```

---

### 2. Install Dependencies
Install all required packages (`numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`) from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### 4. Run the Pipeline

Run the scripts in order from the **project root directory**:

#### Step 1: Generate Clean Trajectory Data
Simulates 100 damped pendulum trajectories ($\vert{}\theta_0\vert{} \le 0.1\text{ rad}$), samples 1,000 interior points, and computes both backward and central finite-difference accelerations.
```bash
python scripts/generate_data.py
```

#### Step 2: Run the Clean Benchmark
Fits all 5 solvers (OLS, Ridge, Elastic Net $\alpha=0.5$, Elastic Net $\alpha=0.9$, Lasso) on both derivative methods, prints evaluation metrics, and saves CSVs and plots.
```bash
python scripts/run_clean.py
```

#### Step 3: Generate Noisy Trajectory Data
Loads the clean trajectories, injects zero-mean Gaussian noise ($\sigma = 10^{-3}$), and recomputes noisy backward and central finite-difference accelerations.
```bash
python scripts/generate_noisy_data.py
```

#### Step 4: Run the Noisy Benchmark
Fits all 5 solvers on the noisy dataset, prints metrics and discovered equations, and saves CSVs and zoomed coefficient plots.
```bash
python scripts/run_noisy.py
```

#### Run Everything at Once
```bash
python scripts/generate_data.py && python scripts/run_clean.py && python scripts/generate_noisy_data.py && python scripts/run_noisy.py
```

---

### 5. Generated Outputs

After running the full pipeline, the following files are created locally:

* **Datasets (`.npz`):**
  * `data/raw/small_angle_clean.npz`
  * `data/noisy/small_angle_noisy.npz`
* **Metrics & Coefficients (`.csv`):**
  * `results/clean/coefficients_{backward_diff,central_diff}.csv`
  * `results/clean/metrics_{backward_diff,central_diff}.csv`
  * `results/noisy/coefficients_{backward_diff,central_diff}.csv`
  * `results/noisy/metrics_{backward_diff,central_diff}.csv`
* **Plots (`.png`):**
  * `results/clean/plots/fig2_11_scatter_{backward_diff,central_diff}.png`
  * `results/clean/plots/fig2_12_coeffs_{backward_diff,central_diff}.png`
  * `results/noisy/plots/fig2_11_scatter_{backward_diff,central_diff}.png`
  * `results/noisy/plots/fig2_12_coeffs_{backward_diff,central_diff}.png`