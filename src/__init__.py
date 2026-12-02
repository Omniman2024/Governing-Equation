"""Governing equation discovery via sparse regression"""

from src.simulator import PendulumParams, SimConfig, simulate_trajectories, save_dataset
from src.library import FEATURE_NAMES, build_dictionary, normalize_system
from src.solvers import fit_all_solvers, summarize_active_terms
from src.evaluator import (evaluate_solvers,format_equation,plot_feature_scatter,plot_coefficient_magnitudes)

__all__ = ["PendulumParams","SimConfig","simulate_trajectories","save_dataset","FEATURE_NAMES","build_dictionary","normalize_system","fit_all_solvers","summarize_active_terms","evaluate_solvers","format_equation","plot_feature_scatter","plot_coefficient_magnitudes"]