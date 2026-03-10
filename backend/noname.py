import numpy as np

from backend.length import get_cbs_s_at_point
from backend.curvature import get_cbs_curvature_and_torsion_at_point
from backend.position import get_cbs_point_at

def get_draw_curvature_data(
    nodes: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    ss: np.ndarray,
    draw_curvature_n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    l = np.linspace(0, sum(ls), draw_curvature_n)
    s = np.array([
        get_cbs_s_at_point(cbs_variables, ls, subsegments_n, ss, l_) for l_ in l
    ])
    points = np.array([
        get_cbs_point_at(nodes, cbs_variables, axis, ls, subsegments_n, l=l_) for l_ in l
    ])
    curvature_and_torsion = np.array([
        get_cbs_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, l=l_) for l_ in l
    ])
    return (
        s, points,
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )
