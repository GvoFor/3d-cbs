import numpy as np

from backend.length import get_cbs_l
from backend.core import get_cbs_segments_n, get_cbs_variables_at_point, get_cbs_velocity_at_point, \
    get_cbs_acceleration_at_point, get_cbs_acceleration_deriv_at_point
from backend.utils import vec_normalized_sum


def get_cbs_vectorial_curvature_and_torsion_at_point(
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


def get_cbs_vectorial_curvature_and_torsion(
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    curvature_and_torsion = [get_cbs_vectorial_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_torsion.append(get_cbs_vectorial_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, i, j))
    return (
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )

def get_cbs_curvature_and_torsion_at_point(
    cbs_variables: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    segment_i: int | None = None,
    subsegment_i: int | None = None,
    l: float | None = None
) -> tuple[np.float16, np.float16]:
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    vel = get_cbs_velocity_at_point(variables)
    acc = get_cbs_acceleration_at_point(variables)
    acc_deriv = get_cbs_acceleration_deriv_at_point(variables)

    vel_x_acc = np.cross(vel, acc)
    torsion = np.abs(np.dot(vel_x_acc, acc_deriv) / np.dot(vel_x_acc, vel_x_acc))

    v = np.linalg.norm(vel)

    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4
    curvature = np.linalg.norm(k)

    return curvature, torsion


def get_cbs_curvature_and_torsion(
    cbs_variables: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    curvature_and_torsion = [get_cbs_curvature_and_torsion_at_point(cbs_variables, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_torsion.append(get_cbs_curvature_and_torsion_at_point(cbs_variables, ls, subsegments_n, i, j))
    return (
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )


def get_cbs_curvature_and_velocity_at_point(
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

    v = np.linalg.norm(vel)

    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4

    basis = axis[segment_i]

    return np.dot(k, basis), np.dot(vel, basis)


def get_cbs_curvature_and_numeric_torsion(
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    curvature_and_velocity = [get_cbs_curvature_and_velocity_at_point(cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_velocity.append(get_cbs_curvature_and_velocity_at_point(cbs_variables, axis, ls, subsegments_n, i, j))

    curvature = np.array([k for (k, _) in curvature_and_velocity])
    vel = np.array([vel for (_, vel) in curvature_and_velocity])


    k = np.array([np.linalg.norm(k) for k in curvature])
    v = np.array([np.linalg.norm(v) for v in vel])
    n = curvature / k.reshape(-1, 1)
    tau = vel / v.reshape(-1, 1)

    l = get_cbs_l(cbs_variables, ls, subsegments_n)
    ds = (np.diff(l) * (np.lib.stride_tricks.sliding_window_view(v, 2).mean(axis=-1)))

    dn = np.diff(n, axis=0) / ds.reshape(-1,1)
    n = np.array([vec_normalized_sum(n[i], n[i+1]) for i in range(len(n) - 1)])
    tau = np.array([vec_normalized_sum(tau[i], tau[i + 1]) for i in range(len(tau) - 1)])

    # t = |-np.cross(tau, dn).dot(n)|
    t = np.einsum('ij,ij->i', -np.cross(tau, dn), n)
    t = np.append(t, t[-1])
    t = np.abs(t)

    return k, t

def get_cbs_momentum_and_force_at_point(
    cbs_variables: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    segment_i: int | None = None,
    subsegment_i: int | None = None,
    l: float | None = None
) -> tuple[np.float16, np.float16]:
    _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    _, _, _, _, mn, mb, qn, qb = variables
    momentum = (mn ** 2 + mb ** 2) ** 0.5
    force = (qn ** 2 + qb ** 2) ** 0.5

    return momentum, force

def get_cbs_momentum_and_force(
    cbs_variables: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    momentum_and_force = [get_cbs_momentum_and_force_at_point(cbs_variables, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            momentum_and_force.append(get_cbs_momentum_and_force_at_point(cbs_variables, ls, subsegments_n, i, j))
    return (
        np.array([m for (m, _) in momentum_and_force]),
        np.array([q for (_, q) in momentum_and_force]),
    )