import numpy as np

def get_cbs_eod(s: np.ndarray, curvature: np.ndarray) -> float:
    return np.trapezoid(curvature ** 2, s)

def get_cbs_cvi(s: np.ndarray, curvature: np.ndarray, torsion: np.ndarray) -> float:
    return np.trapezoid(np.gradient(curvature, s) ** 2 + (curvature * torsion) ** 2, s)

def get_cbs_di(s: np.ndarray, curvature: np.ndarray, torsion: np.ndarray) -> float:
    return np.trapezoid(curvature ** 2 + torsion ** 2, s)