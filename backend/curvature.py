import numpy as np

from backend.core import get_cbs_segments_n, get_cbs_variables_at_point, get_cbs_velocity_at_point, \
    get_cbs_acceleration_at_point, get_cbs_acceleration_deriv_at_point

def get_cbs_curvature_and_torsion_at_point(
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    segment_i: int | None = None,
    subsegment_i: int | None = None,
    l: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    vel = get_cbs_velocity_at_point(variables)
    acc = get_cbs_acceleration_at_point(variables)
    acc_deriv = get_cbs_acceleration_deriv_at_point(variables)

    vel_x_acc = np.cross(vel, acc)
    torsion = np.dot(vel_x_acc, acc_deriv) / np.dot(vel_x_acc, vel_x_acc)

    v = np.linalg.norm(vel)

    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4
    curvature = np.linalg.norm(k)

    tangent_vec = vel / v
    normal_vec = k / curvature
    binormal_vec = np.cross(tangent_vec, normal_vec)


    basis = axis[segment_i]

    return (
        np.dot(curvature * normal_vec, basis), # I swaped normal and binormal for now
        np.dot(torsion * binormal_vec, basis), # In theory K is along b and T is along n
    )


def get_cbs_curvature_and_torsion(
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    curvature_and_torsion = [get_cbs_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_torsion.append(get_cbs_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, i, j))
    return (
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )