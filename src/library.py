import numpy as np


FEATURE_NAMES = ["theta", "theta^2", "theta^3", "theta^4", "theta^5","cos(theta)", "sin(theta)", "cos^2(theta)", "sin^2(theta)","omega", "omega^2", "omega^3", "omega^4", "omega^5","cos(omega)", "sin(omega)", "cos^2(omega)", "sin^2(omega)","theta*omega", "theta^2*omega", "theta*omega^2","theta^3*omega", "theta^2*omega^2", "theta*omega^3","theta^3*omega^2", "theta^2*omega^3","sin(theta*omega)", "cos(theta*omega)"]

def build_dictionary(theta, omega):
    """Builds the (N, 28) candidate feature matrix"""
    th = np.asarray(theta, dtype=float)
    om = np.asarray(omega, dtype=float)
    columns = [th, th**2, th**3, th**4, th**5,np.cos(th), np.sin(th), np.cos(th)**2, np.sin(th)**2,om, om**2, om**3, om**4, om**5,np.cos(om), np.sin(om), np.cos(om)**2, np.sin(om)**2,th * om, (th**2) * om, th * (om**2),(th**3) * om, (th**2) * (om**2), th * (om**3),(th**3) * (om**2), (th**2) * (om**3),np.sin(th * om), np.cos(th * om)]
    return np.column_stack(columns)

class NormalizedSystem:
    """Stores the centered, L2-normalized regression system and scaling norms"""
    def __init__(self, X_norm, y_centered, col_norms, X_mean, y_mean):
        self.X_norm = X_norm
        self.y_centered = y_centered
        self.col_norms = col_norms
        self.X_mean = X_mean
        self.y_mean = y_mean

    def rescale_coefficients(self, coefs_norm):
        """Converts normalized weights back into physical units"""
        return coefs_norm / self.col_norms

    def condition_number(self):
        """Computes the L2 condition number of the normalized design matrix"""
        return float(np.linalg.cond(self.X_norm))

def normalize_system(X_raw, y_raw):
    """Centers X and y, then divides each column of X by its L2 norm"""
    X_mean = X_raw.mean(axis=0)
    y_mean = float(y_raw.mean())
    X_centered = X_raw - X_mean
    y_centered = y_raw - y_mean
    col_norms = np.linalg.norm(X_centered, axis=0)
    col_norms = np.where(col_norms == 0.0, 1.0, col_norms)
    X_norm = X_centered / col_norms
    return NormalizedSystem(X_norm, y_centered, col_norms, X_mean, y_mean)