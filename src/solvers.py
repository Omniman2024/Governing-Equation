import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV, ElasticNetCV, LassoCV
from src.library import FEATURE_NAMES


def fit_all_solvers(system, seed=42):
    """Fits OLS, Ridge, Elastic Net (a=0.5, 0.9), and Lasso on the normalized system."""
    X = system.X_norm
    y = system.y_centered
    alphas = np.logspace(-8, 1, 60)

    ols = LinearRegression(fit_intercept=False).fit(X, y)
    ridge = RidgeCV(alphas=alphas, fit_intercept=False).fit(X, y)
    elnet_05 = ElasticNetCV(l1_ratio=0.5, cv=5, fit_intercept=False, max_iter=20000, random_state=seed).fit(X, y)
    elnet_09 = ElasticNetCV(l1_ratio=0.9, cv=5, fit_intercept=False, max_iter=20000, random_state=seed).fit(X, y)
    lasso = LassoCV(cv=5, fit_intercept=False, max_iter=20000, random_state=seed).fit(X, y)

    results = {"OLS": system.rescale_coefficients(ols.coef_),"Ridge": system.rescale_coefficients(ridge.coef_),"ElNet (a=0.5)": system.rescale_coefficients(elnet_05.coef_),"ElNet (a=0.9)": system.rescale_coefficients(elnet_09.coef_),"Lasso": system.rescale_coefficients(lasso.coef_)}
    return pd.DataFrame(results, index=FEATURE_NAMES)


def summarize_active_terms(coef_df, tol=0.05):
    """Filters the coefficient DataFrame to rows where at least one solver has |w| > tol."""
    mask = (coef_df.abs() > tol).any(axis=1)
    return coef_df.loc[mask]