import numpy as np
from threading import Event

from backend.core import construct_cbs, get_cbs_variables_at_point, get_cbs_segments_n

def get_cbs_point_at(
    nodes: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    segment_i: int | None = None,
    subsegment_i: int | None = None,
    l: float | None = None,
):
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)
    wn, wb, an, ab, _, _, _, _ = variables
    corrected_n = np.cos(ab) * axis[segment_i][1] - np.sin(ab) * axis[segment_i][0]
    corrected_b = np.cos(an) * axis[segment_i][2] - np.sin(an) * axis[segment_i][0]
    return nodes[segment_i] + l * axis[segment_i][0] + wn * corrected_n + wb * corrected_b

def get_cbs_points(
    nodes: np.ndarray,
    dummies: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    loop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    points = [get_cbs_point_at(nodes, cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            points.append(get_cbs_point_at(nodes, cbs_variables, axis, ls, subsegments_n, i, j))
    if loop:
        points.pop()
    new_dummies = np.ones(len(points))
    for i in range(len(dummies)):
        new_dummies[i*subsegments_n] = dummies[i]
    return np.array(points), new_dummies

def _construct_cbs_with_refinement(
    nodes: np.ndarray,
    dummies: np.ndarray,
    start_tangent: np.ndarray,
    finish_tangent: np.ndarray,
    refinement_iterations_n: int,
    loop: bool,
    debug: bool,
    cancel_flag: Event = None,
    iteration_callback=None,
    stage: str = 'initial',
    insertion_stage: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)
    if iteration_callback is not None:
        iteration_callback(stage, insertion_stage, 0, nodes, dummies, w, axis, ls, None)
    if not np.any(dummies):
        return w, axis, ls, nodes, dummies
    for i in range(refinement_iterations_n):
        if cancel_flag is not None and cancel_flag.is_set(): raise Exception(f"Скасовано на {i+1}-ій ітерації")

        previous_nodes = nodes
        nodes, dummies = get_cbs_points(nodes, dummies, w, axis, ls, 1, loop)
        w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)
        if iteration_callback is not None:
            iteration_callback('refinement', insertion_stage, i + 1, nodes, dummies, w, axis, ls, previous_nodes)

    return w, axis, ls, nodes, dummies

def construct_smart_cbs(
    nodes: np.ndarray,
    dummies: np.ndarray = None,
    start_tangent: np.ndarray = None,
    finish_tangent: np.ndarray = None,
    additional_dummies_per_segment: list[int] = None,
    refinement_iterations_n: int = 0,
    debug: bool = False,
    cancel_flag: Event = None,
    iteration_callback=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loop = any(x is None for x in (start_tangent, finish_tangent))
    if additional_dummies_per_segment is None:
        additional_dummies_per_segment = []
    if dummies is None:
        dummies = np.zeros(len(nodes))

    w, axis, ls, nodes, dummies = _construct_cbs_with_refinement(
        nodes, dummies, start_tangent, finish_tangent, refinement_iterations_n, loop, debug, cancel_flag,
        iteration_callback, 'initial', 0,
    )

    for insertion_stage, dummies_per_segment in enumerate(additional_dummies_per_segment, 1):
        nodes, dummies = get_cbs_points(nodes, dummies, w, axis, ls, dummies_per_segment + 1, loop)

        w, axis, ls, nodes, dummies = _construct_cbs_with_refinement(
            nodes, dummies, start_tangent, finish_tangent, refinement_iterations_n, loop, debug, cancel_flag,
            iteration_callback, 'insertion', insertion_stage,
        )

    return w, axis, ls, nodes, dummies
