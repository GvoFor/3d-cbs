import numpy as np
from threading import Event
import warnings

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


def _adaptive_angles(nodes, start_tangent, finish_tangent, loop):
    chords = np.roll(nodes, -1, axis=0) - nodes if loop else np.diff(nodes, axis=0)
    lengths = np.linalg.norm(chords, axis=1)
    if np.any(~np.isfinite(lengths)) or np.any(lengths == 0):
        raise ValueError('Adjacent points must be distinct and finite.')
    directions = chords / lengths[:, None]
    angles = np.zeros(len(nodes))

    def angle(a, b):
        return np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))

    if loop:
        for i in range(len(nodes)):
            angles[i] = angle(directions[i - 1], directions[i])
    else:
        for i in range(1, len(nodes) - 1):
            angles[i] = angle(directions[i - 1], directions[i])
        for tangent in (start_tangent, finish_tangent):
            if not np.all(np.isfinite(tangent)) or np.linalg.norm(tangent) == 0:
                raise ValueError('Endpoint tangents must be nonzero and finite.')
        angles[0] = angle(start_tangent, directions[0])
        angles[-1] = angle(directions[-1], finish_tangent)
    return angles, lengths


def construct_adaptive_cbs(
    nodes: np.ndarray,
    dummies: np.ndarray = None,
    start_tangent: np.ndarray = None,
    finish_tangent: np.ndarray = None,
    angle_threshold_degrees: float = 8.0,
    refinement_tolerance: float = 0.001,
    max_refinement_iterations: int = 3,
    max_rounds: int = 12,
    max_nodes: int = 256,
    debug: bool = False,
    cancel_flag: Event = None,
    iteration_callback=None,
):
    """Insert marked segment midpoints on the spline and refine until angles are small.

    Refinement tolerance is maximum dummy displacement divided by the mean length
    of its two adjacent chords before the refinement.
    """
    nodes = np.asarray(nodes, dtype=float)
    if (start_tangent is None) != (finish_tangent is None):
        raise ValueError('Specify both endpoint tangents, or neither for a closed curve.')
    loop = start_tangent is None
    if not np.isfinite(angle_threshold_degrees) or not 0 < angle_threshold_degrees < 180:
        raise ValueError('The angle threshold must be between 0 and 180 degrees.')
    if not np.isfinite(refinement_tolerance) or refinement_tolerance < 0:
        raise ValueError('The refinement tolerance must be finite and nonnegative.')
    if max_refinement_iterations < 0 or max_rounds < 0 or max_nodes < 1:
        raise ValueError('Invalid adaptive iteration or node limits.')
    dummies = np.zeros(len(nodes)) if dummies is None else np.asarray(dummies).copy()
    if len(dummies) != len(nodes):
        raise ValueError('The number of dummy flags must match the number of nodes.')
    if not loop and (dummies[0] or dummies[-1]):
        raise ValueError('Open-curve endpoints must be real points.')
    w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)
    if iteration_callback is not None:
        iteration_callback('initial', 0, 0, nodes, dummies, w, axis, ls, None)

    for round_index in range(max_rounds + 1):
        if cancel_flag is not None and cancel_flag.is_set():
            raise Exception('Скасовано')
        angles, _ = _adaptive_angles(nodes, start_tangent, finish_tangent, loop)
        if not np.all(np.isfinite(angles)):
            raise ValueError('Adaptive angles are not finite.')
        max_angle = np.degrees(np.max(angles))
        marked_nodes = np.flatnonzero(angles > np.deg2rad(angle_threshold_degrees))
        if not len(marked_nodes):
            return w, axis, ls, nodes, dummies
        marked_segments = set()
        for i in marked_nodes:
            if loop or i > 0:
                marked_segments.add((i - 1) % len(ls))
            if loop or i < len(nodes) - 1:
                marked_segments.add(i % len(ls))
        if round_index == max_rounds or len(nodes) + len(marked_segments) > max_nodes:
            warnings.warn(f'Adaptive insertion stopped at {len(nodes)} nodes; '
                          f'maximum angle is {max_angle:.6g} degrees '
                          f'(target {angle_threshold_degrees:.6g}).', RuntimeWarning)
            return w, axis, ls, nodes, dummies
        new_nodes, new_dummies = [], []
        for i in range(len(ls)):
            new_nodes.append(nodes[i])
            new_dummies.append(dummies[i])
            if i in marked_segments:
                new_nodes.append(get_cbs_point_at(nodes, w, axis, ls, 2, i, 1))
                new_dummies.append(1)
        if not loop:
            new_nodes.append(nodes[-1])
            new_dummies.append(dummies[-1])
        nodes, dummies = np.asarray(new_nodes), np.asarray(new_dummies)
        w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)
        if iteration_callback is not None:
            iteration_callback('insertion', round_index + 1, 0, nodes, dummies, w, axis, ls, None)
        for iteration in range(max_refinement_iterations):
            if cancel_flag is not None and cancel_flag.is_set():
                raise Exception('Скасовано')
            previous = nodes
            _, chord_lengths = _adaptive_angles(previous, start_tangent, finish_tangent, loop)
            nodes, dummies = get_cbs_points(previous, dummies, w, axis, ls, 1, loop)
            mask = np.asarray(dummies, dtype=bool)
            indices = np.flatnonzero(mask)
            local_lengths = (chord_lengths[(indices - 1) % len(chord_lengths)] +
                             chord_lengths[indices % len(chord_lengths)]) / 2
            shift = np.max(np.linalg.norm(nodes[indices] - previous[indices], axis=1) / local_lengths) if len(indices) else 0
            w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)
            if iteration_callback is not None:
                iteration_callback('refinement', round_index + 1, iteration + 1, nodes, dummies, w, axis, ls, previous)
            if shift <= refinement_tolerance:
                break
