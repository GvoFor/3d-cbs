import numpy as np
import csv
import warnings

from backend import construct_smart_cbs, construct_adaptive_cbs, get_cbs_curvature_and_torsion, get_cbs_s, get_cbs_di, \
    get_cbs_curvature_and_numeric_torsion, get_cbs_eod, get_cbs_cvi, get_cbs_cvi_by_force, get_cbs_momentum_and_force, \
    get_cbs_eod_by_momentum
from frontend import plot_3d_cbs, plot_cbs_metrics, plot_yz_plane
from backend.utils import format_csv_value
from backend.curvature import get_cbs_momentum_and_force_at_point

import matplotlib
matplotlib.use('tkagg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from dotenv import load_dotenv
from os import getenv
from pathlib import Path

load_dotenv()

example_save_folder = Path(getenv('EXAMPLE_SAVE_FOLDER', './examples'))
example_save_folder.mkdir(parents=True, exist_ok=True)

# ↓ Input ↓
ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
REFINEMENT_ITERATIONS_N = 6
SUBSEGMENTS_N = 25
IMAGE_FORMAT = 'png'
SAVE_CONVERGENCE = True
USE_ADAPTIVE_DUMMIES = False
ADAPTIVE_ANGLE_DEGREES = 8.0
ADAPTIVE_REFINEMENT_TOLERANCE = 0.001
ADAPTIVE_MAX_REFINEMENTS = 3
ADAPTIVE_MAX_ROUNDS = 12
ADAPTIVE_MAX_NODES = 256

DUMMY_POINTS_N_TO_USE_MOMENTUM_AND_FORCE = 100
CBS_METRICS_COLOR = '#ff7f50cc'
CBS_MOMENTUM_AND_FORCE_COLOR = '#550055aa'
COMPARE_APPROX_AND_VARS = False
SHOW_METRIC_LEGEND = True
K_FORMULA_NUMBER = '?'
M_FORMULA_NUMBER = '?'
V_FORMULA_NUMBER = '?'
Q_FORMULA_NUMBER = '?'
# ↑ Input ↑


def save_figure(fig, file_path):
    if IMAGE_FORMAT not in ('png', 'svg'):
        raise ValueError("IMAGE_FORMAT must be 'png' or 'svg'.")
    fig.savefig(f'{file_path}.{IMAGE_FORMAT}')


def metric_formula_labels():
    return {'K': f'K by ({K_FORMULA_NUMBER})', 'M': r'$|\mathbf{M}|$',
            'V': f'V by ({V_FORMULA_NUMBER})', 'Q': r'$|\mathbf{Q}|$'}


def set_metric_labels(ax_curvature, ax_force, compare, use_momentum_and_force):
    if compare:
        ax_curvature.set_ylabel(r'$K,\ |\mathbf{M}|$')
        ax_force.set_ylabel(r'$V,\ |\mathbf{Q}|$')
    elif use_momentum_and_force:
        ax_curvature.set_ylabel(r'$|\mathbf{M}|$')
        ax_force.set_ylabel(r'$|\mathbf{Q}|$')
    else:
        ax_curvature.set_ylabel(r'$K$')
        ax_force.set_ylabel(r'$V$')


def show_metric_legend(*axes):
    if SHOW_METRIC_LEGEND:
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            ordered = sorted(zip(handles, labels), key=lambda pair: not pair[1].startswith('reference '))
            if ordered:
                ax.legend(*zip(*ordered))


def convergence_recorder(numeric, loop, reference_curvature=None):
    rows = []
    chord_scales = None
    previous_moments = None
    initial_dummy_mask = None
    previous_snapshot = None

    def record(stage, insertion_stage, refinement, nodes, dummies, variables, axis, ls, previous_nodes):
        nonlocal chord_scales, previous_moments, initial_dummy_mask, previous_snapshot
        ss = get_cbs_s(variables, ls, SUBSEGMENTS_N)
        with np.errstate(divide='ignore', invalid='ignore'):
            curvature, torsion = get_cbs_curvature_and_numeric_torsion(variables, axis, ls, SUBSEGMENTS_N) \
                if numeric else get_cbs_curvature_and_torsion(variables, ls, SUBSEGMENTS_N)
            momentum, force = get_cbs_momentum_and_force(variables, ls, SUBSEGMENTS_N)
            eod = get_cbs_eod(ss, curvature)
            cvi = get_cbs_cvi(ss, curvature, torsion)
        dummy_mask = np.asarray(dummies, dtype=bool)
        indices = np.flatnonzero(dummy_mask)
        dummy_moments = momentum[indices * SUBSEGMENTS_N]
        delta_w, delta_m = '', ''
        if not rows or stage == 'insertion':
            initial_dummy_mask = dummy_mask.copy()
            chord_scales = np.zeros(len(nodes))
            real = np.flatnonzero(~dummy_mask)
            if len(indices) and (len(real) < 2 or (not loop and (dummy_mask[0] or dummy_mask[-1]))):
                raise ValueError('Dummy points must lie between two real points.')
            for i in indices:
                left = real[real < i]
                right = real[real > i]
                left_i = left[-1] if len(left) else real[-1]
                right_i = right[0] if len(right) else real[0]
                chord_scales[i] = np.linalg.norm(nodes[right_i] - nodes[left_i])
            if len(indices) and np.any(chord_scales[indices] == 0):
                raise ValueError('A reference chord between real points has zero length.')
            if stage == 'insertion' and len(indices):
                old_nodes, old_variables, old_lengths, old_moments = previous_snapshot
                segment_count = len(old_lengths)
                new_segment_count = len(ls)
                if new_segment_count % segment_count:
                    raise ValueError('The inserted points must subdivide every segment uniformly.')
                subdivisions = new_segment_count // segment_count
                expected_nodes = segment_count * subdivisions + (0 if loop else 1)
                if len(nodes) != expected_nodes:
                    raise ValueError('The inserted points do not match the original segments.')
                reference_nodes = np.empty_like(nodes)
                reference_moments = np.empty(len(nodes))
                for i in range(segment_count):
                    start_index = i * subdivisions
                    reference_nodes[start_index] = old_nodes[i]
                    reference_moments[start_index] = old_moments[i]
                    for j in range(1, subdivisions):
                        fraction = j / subdivisions
                        index = start_index + j
                        reference_nodes[index] = (old_nodes[i] + fraction *
                                                  (old_nodes[(i + 1) % len(old_nodes)] - old_nodes[i]))
                        reference_moments[index] = get_cbs_momentum_and_force_at_point(
                            old_variables, old_lengths, subdivisions, i, j)[0]
                if not loop:
                    reference_nodes[-1] = old_nodes[-1]
                    reference_moments[-1] = old_moments[-1]
                delta_w = np.max(np.linalg.norm(nodes[indices] - reference_nodes[indices], axis=1)
                                 / chord_scales[indices])
                if reference_curvature is not None and np.isfinite(reference_curvature) and reference_curvature > 0:
                    delta_m = np.max(np.abs(dummy_moments - reference_moments[indices])) / reference_curvature
        elif previous_nodes is not None:
            if len(nodes) != len(initial_dummy_mask) or not np.array_equal(dummy_mask, initial_dummy_mask):
                raise ValueError('Convergence table requires a fixed set of dummy points.')
            if len(indices):
                delta_w = np.max(np.linalg.norm(nodes[indices] - previous_nodes[indices], axis=1) / chord_scales[indices])
                if reference_curvature is not None and np.isfinite(reference_curvature) and reference_curvature > 0:
                    delta_m = np.max(np.abs(dummy_moments - previous_moments)) / reference_curvature
        rows.append({
            'j': len(rows), 'L': ss[-1], 'EoD': eod,
            'EoD_M': get_cbs_eod_by_momentum(ss, momentum),
            'CVI': cvi, 'CVI_Q': get_cbs_cvi_by_force(ss, force),
            'delta_W_max': delta_w, 'delta_M_max': delta_m,
        })
        previous_moments = dummy_moments.copy()
        previous_snapshot = (nodes.copy(), variables.copy(), ls.copy(), momentum[::SUBSEGMENTS_N].copy())

    return rows, record


def save_convergence(file_path, rows):
    with open(f'{file_path}_convergence.csv', 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({key: format_csv_value(value) for key, value in row.items()} for row in rows)


def convergence_metadata(initial_nodes, initial_dummies, final_dummies, loop, reference_curvature):
    real_nodes = np.asarray(initial_nodes)[~np.asarray(initial_dummies, dtype=bool)]
    chords = np.roll(real_nodes, -1, axis=0) - real_nodes if loop else np.diff(real_nodes, axis=0)
    chord_lengths = np.linalg.norm(chords, axis=1)
    reference = (f'{reference_curvature:.9g}' if reference_curvature is not None
                 and np.isfinite(reference_curvature) and reference_curvature > 0 else 'unavailable')
    return (f'Convergence: real points={len(real_nodes)}; dummy points={np.count_nonzero(final_dummies)}; '
            f'initial dummy points={np.count_nonzero(initial_dummies)}\n'
            'Rows start with the original spline; added dummy points are inserted on that spline.\n'
            'Insertion: dummy displacement is measured from its corresponding point on the previous chord;\n'
            'moment change compares the new spline with the previous spline at that chord parameter.\n'
            f'Reference chord lengths: {", ".join(f"{length:.9g}" for length in chord_lengths)}\n'
            f'Reference mean curvature: {reference}\n'
            'delta_W_max: max dummy displacement / original real-point chord length\n'
            'delta_M_max: max change in dummy moment magnitude / reference mean curvature')


def convergence_enabled(save_file_name):
    if save_file_name and SAVE_CONVERGENCE and USE_ADAPTIVE_DUMMIES:
        warnings.warn('Convergence table is only available for uniform insertion.', RuntimeWarning)
        return False
    return bool(save_file_name and SAVE_CONVERGENCE)


def construct_example_cbs(nodes, dummies, start, finish, callback):
    if USE_ADAPTIVE_DUMMIES:
        return construct_adaptive_cbs(
            nodes, dummies, start, finish, angle_threshold_degrees=ADAPTIVE_ANGLE_DEGREES,
            refinement_tolerance=ADAPTIVE_REFINEMENT_TOLERANCE,
            max_refinement_iterations=ADAPTIVE_MAX_REFINEMENTS,
            max_rounds=ADAPTIVE_MAX_ROUNDS, max_nodes=ADAPTIVE_MAX_NODES,
            iteration_callback=callback,
        )
    additions = ADDITIONAL_DUMMIES_PER_SEGMENT
    if callback is not None:
        if len(additions) > 1:
            raise ValueError('The convergence table supports one uniform dummy insertion stage.')
        count = additions[0] if additions else 0
        if not isinstance(count, (int, np.integer)) or count < 0:
            raise ValueError('The number of dummy points must be a nonnegative integer.')
    return construct_smart_cbs(
        nodes, dummies, start, finish, additional_dummies_per_segment=additions,
        refinement_iterations_n=REFINEMENT_ITERATIONS_N, iteration_callback=callback,
    )


def example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi,
    curve_r, curve_k_and_t, curve_s,
    eod, cvi, di,
    is_loop=False, tangent_start=None, tangent_end=None,
):
    phis = np.arange(phi0, phi1 + curve_d_phi / 2, curve_d_phi)
    sign = -1 if is_loop else 1
    input_nodes_phis = np.arange(phi0, phi1 + sign * input_nodes_d_phi / 2, input_nodes_d_phi)

    points = np.array([
        curve_r(phi) for phi in phis
    ])
    s = np.array([
        curve_s(phi) for phi in phis
    ])
    curvature_and_torsion = np.array([
        curve_k_and_t(phi) for phi in phis
    ])

    nodes = np.array([
        curve_r(phi) for phi in input_nodes_phis
    ])
    dummies = np.zeros(len(nodes))

    return points, s, curvature_and_torsion, \
        nodes, dummies, tangent_start, tangent_end, \
        eod, cvi, di,

def analytical_example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi,
    curve_r, curve_v, curve_k_and_t, curve_s,
    eod, cvi, di,
    is_loop=False, tangent_start=None, tangent_end=None,
):
    if not is_loop:
        tangent_start = np.array(curve_v(phi0)) if tangent_start is None else tangent_start
        tangent_end = np.array(curve_v(phi1)) if tangent_end is None else tangent_end

    return example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_k_and_t, curve_s,
        eod, cvi, di,
        is_loop=False, tangent_start=tangent_start, tangent_end=tangent_end,
    )

def nonanalytical_example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
    curve_r, curve_v, curve_a, curve_a_deriv,
    is_loop=False, tangent_start=None, tangent_end=None,
):
    def curve_k_and_t(phi):
        V = np.array(curve_v(phi))
        A = np.array(curve_a(phi))
        A_deriv = np.array(curve_a_deriv(phi))
        v = np.linalg.norm(V)
        V_cross_A = np.cross(V, A)
        v_cross_a = np.linalg.norm(V_cross_A)

        k = v_cross_a / v**3
        t = np.abs(np.dot(V_cross_A, A_deriv) / v_cross_a ** 2)

        return k, t

    def curve_s(phi):
        phis_ = np.arange(phi0, phi + integration_d_phi/2, integration_d_phi)
        vs_ = np.array([np.linalg.norm(v) for v in [curve_v(phi) for phi in phis_]])
        return np.trapezoid(vs_, dx=integration_d_phi)

    phis = np.arange(phi0, phi1 + integration_d_phi / 2, integration_d_phi)
    vs = np.array([np.linalg.norm(v) for v in [curve_v(phi) for phi in phis]])
    ks_and_ts = [curve_k_and_t(phi) for phi in phis]
    ks = np.array([k for (k,_) in ks_and_ts])
    ts = np.array([t for (_,t) in ks_and_ts])

    eod = np.trapezoid(ks**2 * vs, dx=integration_d_phi)
    cvi = np.trapezoid((ks * ts) ** 2 * vs + np.gradient(ks, phis) ** 2 / vs, dx=integration_d_phi)
    di = np.trapezoid((ks**2 + ts**2) * vs, dx=integration_d_phi)

    return example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_k_and_t, curve_s,
        eod, cvi, di,
        is_loop=is_loop, tangent_start=tangent_start, tangent_end=tangent_end,
    )

# Examples to compare cbs with real curves
def example_helix(r: float, h: float, segments_n: int):
    phi0 = 0.0
    phi1 = 2 * np.pi
    curve_d_phi = (phi1 - phi0) / 180
    input_nodes_d_phi = (phi1 - phi0) / segments_n

    rh2 = (r**2 + h**2)
    rh = rh2 ** 0.5

    def curve_r(phi):
        return [r * np.cos(phi), r * np.sin(phi), h * phi]

    def curve_v(phi):
        return [-r * np.sin(phi), r * np.cos(phi), h]

    def curve_k_and_t(phi):
        k = r / rh2
        t = h / rh2
        return k, t

    def curve_s(phi):
        return (phi - phi0) * rh

    l = phi1 - phi0
    eod = l * r ** 2 / rh ** 3
    cvi = l * r ** 2 * h ** 2 / rh ** 7
    di = l / rh

    return analytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_v, curve_k_and_t, curve_s,
        eod, cvi, di,
    )

def example_logarithmic(segments_n: int):
    phi0 = -0.5
    phi1 = 1.0
    curve_d_phi = (phi1 - phi0) / 100
    input_nodes_d_phi = (phi1 - phi0) / segments_n

    def curve_r(phi):
        e = np.exp(phi)
        return [e * np.cos(phi), e * np.sin(phi), e]

    def curve_v(phi):
        e, c, s = np.exp(phi), np.cos(phi), np.sin(phi)
        return [e * (c - s), e * (s + c), e]

    def curve_k_and_t(phi):
        denominator = 3 * np.exp(phi)
        k = 2**0.5 / denominator
        t = 1 / denominator
        return k, t

    def curve_s(phi):
        return (3**0.5) * (np.exp(phi) - np.exp(phi0))

    eod = 2 / 3**0.5 / 3 * (np.exp(-phi0) - np.exp(-phi1))
    cvi = 8 / 3**0.5 / 81 * (np.exp(-3*phi0) - np.exp(-3*phi1))
    di = (np.exp(-phi0) - np.exp(-phi1)) / 3**0.5

    return analytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_v, curve_k_and_t, curve_s,
        eod, cvi, di,
    )

def example_pancake(a: float, b: float, segments_n: int):
    phi0 = 0
    phi1 = np.pi * 2
    curve_d_phi = (phi1 - phi0) / 360
    input_nodes_d_phi = (phi1 - phi0) / segments_n
    integration_d_phi = 0.001

    def curve_r(phi):
        return [a * np.cos(phi), a * np.sin(phi), b * np.sin(2*phi)]

    def curve_v(phi):
        return [-a * np.sin(phi), a * np.cos(phi), 2*b * np.cos(2*phi)]

    def curve_a(phi):
        return [-a * np.cos(phi), -a * np.sin(phi), -4*b * np.sin(2*phi)]

    def curve_a_deriv(phi):
        return [a * np.sin(phi), -a * np.cos(phi), -8*b * np.cos(2*phi)]

    return nonanalytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
        curve_r, curve_v, curve_a, curve_a_deriv,
        is_loop=True,
    )

def example_knot(segments_n: int):
    phi0 = 0
    phi1 = np.pi * 2
    curve_d_phi = 0.01
    input_nodes_d_phi = (phi1 - phi0) / segments_n
    integration_d_phi = 0.01

    def curve_r(phi):
        return [np.cos(phi) + 2*np.cos(2*phi), np.sin(phi) - 2*np.sin(2*phi), 2*np.sin(3*phi)]

    def curve_v(phi):
        return [-np.sin(phi) - 4*np.sin(2*phi), np.cos(phi) - 4*np.cos(2*phi), 6*np.cos(3*phi)]

    def curve_a(phi):
        return [-np.cos(phi) - 8*np.cos(2*phi), -np.sin(phi) + 8*np.sin(2*phi), -18*np.sin(3*phi)]

    def curve_a_deriv(phi):
        return [np.sin(phi) + 16*np.sin(2*phi), -np.cos(phi) + 16*np.cos(2*phi), -54*np.cos(3*phi)]

    return nonanalytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
        curve_r, curve_v, curve_a, curve_a_deriv,
        is_loop=True,
    )

# Examples to compare cbs with library
def example_curve_between_walls(
    finish_point: list[float], start_dir: list[float], finish_dir: list[float],
    dummy_points: list[list[float]] | None = None,
):
    # There are two walls parallel to plane YZ. The goal is to connect two points on them
    dummy_points = [] if dummy_points is None else dummy_points
    points = np.array([[0, 0, 0], *dummy_points, finish_point])
    dummies = np.array([0, *np.ones(len(dummy_points), dtype=int), 0])
    tangent_start = np.array(start_dir) / np.linalg.norm(start_dir)
    tangent_finish = np.array(finish_dir) / np.linalg.norm(finish_dir)
    return finish_point[0], points, dummies, tangent_start, tangent_finish

def plot_force_convergence_grid(
        example_func,
        dummy_counts,
        columns: int = 2,
        save_file_name: str = None,
        numeric: bool = False,
        show_plot: bool = False,
        prepared_cases: dict = None,
):
    """Plot V and |Q| for independent uniform subdivisions of the same example."""
    dummy_counts = list(dummy_counts)
    if not dummy_counts or any(not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 0 for n in dummy_counts):
        raise ValueError('dummy_counts must contain nonnegative integer counts.')
    if not isinstance(columns, (int, np.integer)) or isinstance(columns, bool) or columns < 1:
        raise ValueError('columns must be a positive integer.')

    _, real_s, real_kt, nodes, dummies, start, finish, _, _, _ = example_func()
    real_curvature, real_torsion = real_kt[:, 0], real_kt[:, 1]
    real_n = np.sqrt(np.gradient(real_curvature, real_s) ** 2 + (real_curvature * real_torsion) ** 2)
    normalized_real_s = real_s / real_s[-1]
    rows = (len(dummy_counts) + columns - 1) // columns
    fig = plt.figure(figsize=(7 * columns, 3.8 * rows), constrained_layout=True)
    grid = fig.add_gridspec(rows, 2 * columns)
    for index, count in enumerate(dummy_counts):
        row, column = divmod(index, columns)
        in_row = min(columns, len(dummy_counts) - row * columns)
        grid_column = columns - in_row + 2 * column
        ax = fig.add_subplot(grid[row, grid_column:grid_column + 2])
        if prepared_cases is None:
            variables, axis, ls, _, final_dummies = construct_smart_cbs(
                nodes, dummies, start, finish, additional_dummies_per_segment=[count] if count else [],
                refinement_iterations_n=REFINEMENT_ITERATIONS_N,
            )
        else:
            variables, axis, ls, _, final_dummies = prepared_cases[count]
        ax.set_xlabel(r'$s\quad/\quad L$')
        ax.set_ylabel(r'$V,\ |\mathbf{Q}|$')
        ax.set_title(f'd = {count} ({np.count_nonzero(final_dummies)} in total)')
        plot_cbs_metrics(
            variables, axis, ls, [count], dummies, SUBSEGMENTS_N,
            CBS_METRICS_COLOR, CBS_MOMENTUM_AND_FORCE_COLOR, numeric,
            compare_approx_and_vars=True, ax_force=ax, formula_labels=metric_formula_labels(),
        )
        ax.plot(normalized_real_s, real_n, color='#008080aa', label='reference V')
        show_metric_legend(ax)
    if save_file_name:
        file_path = example_save_folder / save_file_name
        save_figure(fig, f'{file_path}_force_grid')
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return fig


def run_example_to_compare_cbs_with_real_curve(
        example_func,
        save_file_name: str = None,
        numeric: bool = False,
        plot_points: bool = False,
        plot_metrics: bool = False,
        plot_both: bool = False,
        show_plot: bool = False,
):
    real_points, real_s, real_curvature_and_torsion, nodes, dummies, tangent_start, tangent_end, \
        real_eod, real_cvi, real_di = example_func()

    record_convergence = convergence_enabled(save_file_name)
    reference_curvature = (np.trapezoid(real_curvature_and_torsion[:, 0], real_s) / real_s[-1]
                           if record_convergence and real_s[-1] > 0 else None)
    convergence_rows, record_iteration = convergence_recorder(numeric, tangent_start is None and tangent_end is None, reference_curvature)
    initial_nodes = nodes.copy()
    cbs_variables, axis, ls, nodes, dummy_indices = construct_example_cbs(
        nodes, dummies, tangent_start, tangent_end,
        record_iteration if record_convergence else None,
    )

    curvature, torsion = get_cbs_curvature_and_numeric_torsion(cbs_variables, axis, ls, SUBSEGMENTS_N) \
        if numeric else get_cbs_curvature_and_torsion(cbs_variables, ls, SUBSEGMENTS_N)

    ss = get_cbs_s(cbs_variables, ls, SUBSEGMENTS_N)

    total_dummy_points_n = len(nodes) - len(dummies)
    use_momentum_and_force = total_dummy_points_n >= DUMMY_POINTS_N_TO_USE_MOMENTUM_AND_FORCE
    momentum, force = get_cbs_momentum_and_force(cbs_variables, ls, SUBSEGMENTS_N) if use_momentum_and_force else (None, None)

    eod = get_cbs_eod_by_momentum(ss, momentum) if use_momentum_and_force else get_cbs_eod(ss, curvature)
    cvi = get_cbs_cvi_by_force(ss, force) if use_momentum_and_force else get_cbs_cvi(ss, curvature, torsion)
    di = get_cbs_di(ss, curvature, torsion)

    real_length = real_s[-1]
    cbs_length = ss[-1]

    example_info = f"\
Real L: {real_length:.6f}; EoD: {real_eod:.6f}; CVI: {real_cvi:.6f}; DI: {real_di:.6f}\n\
N: {len(dummies)}+{total_dummy_points_n}{f' (using M and Q)' if use_momentum_and_force else ''}; \
L: {cbs_length:.6f}; EoD: {eod:.6f}; CVI: {cvi:.6f}; DI: {di:.6f}"
    print(example_info)

    file_path = (example_save_folder / save_file_name) if save_file_name else None
    if file_path:
        if record_convergence:
            save_convergence(file_path, convergence_rows)
            example_info += '\n' + convergence_metadata(initial_nodes, dummies, dummy_indices,
                                                        tangent_start is None and tangent_end is None, reference_curvature)
        with open(f"{file_path}.txt", "w") as file:
            file.write(example_info)

    if plot_points:
        fig_points = plt.figure(figsize=(8, 8))
        ax_points = fig_points.add_subplot(projection="3d")
        ax_points.set_xlabel("X")
        ax_points.set_ylabel("Y")
        ax_points.set_zlabel("Z")

        plot_3d_cbs(
            ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
        )

        ax_points.plot3D(real_points[:, 0], real_points[:, 1], real_points[:, 2], color='#008080aa')

        if file_path:
            save_figure(fig_points, f"{file_path}_points")

    if plot_metrics:
        fig_metrics = plt.figure(figsize=(16, 5))
        gs = GridSpec(1, 2, figure=fig_metrics, right=0.99, left=0.075, top=0.975, bottom=0.12, wspace=0.15)

        ax_curvature = fig_metrics.add_subplot(gs[0, 0])
        ax_curvature.set_xlabel("$s\\quad/\\quadL$")

        ax_force = fig_metrics.add_subplot(gs[0, 1])
        ax_force.set_xlabel("$s\\quad/\\quadL$")
        set_metric_labels(ax_curvature, ax_force, COMPARE_APPROX_AND_VARS, use_momentum_and_force)

        plot_cbs_metrics(
            cbs_variables, axis, ls, ADDITIONAL_DUMMIES_PER_SEGMENT, dummy_indices if USE_ADAPTIVE_DUMMIES else dummies,
            SUBSEGMENTS_N, CBS_METRICS_COLOR, CBS_MOMENTUM_AND_FORCE_COLOR, numeric,
            use_momentum_and_force, COMPARE_APPROX_AND_VARS,
            ax_curvature, ax_force,
            node_indices=np.arange(len(nodes)) if USE_ADAPTIVE_DUMMIES else None,
            formula_labels=metric_formula_labels(),
        )

        real_curvature = np.array([k for (k, _) in real_curvature_and_torsion])
        real_torsion = np.array([t for (_, t) in real_curvature_and_torsion])
        real_curvature_torsion = real_curvature * real_torsion
        real_curvature_grad = np.gradient(real_curvature, real_s)
        real_force = np.sqrt(real_curvature_torsion**2 + real_curvature_grad ** 2)
        real_normalized_s = real_s / real_s[-1]

        ax_curvature.plot(real_normalized_s, real_curvature, color='#008080aa', label='reference K')
        ax_force.plot(real_normalized_s, real_force, color='#008080aa', label='reference V')
        show_metric_legend(ax_curvature, ax_force)

        if file_path:
            save_figure(fig_metrics, f"{file_path}_metrics")

    if plot_both:
        fig_both = plt.figure(figsize=(16, 8))
        gs = GridSpec(2, 2, figure=fig_both, right=0.99, left=0.05, top=0.99, bottom=0.075, hspace=0.15, wspace=0.25)
        ax_points = fig_both.add_subplot(gs[:, 0], projection="3d")
        ax_points.set_xlabel("X")
        ax_points.set_ylabel("Y")
        ax_points.set_zlabel("Z")

        ax_curvature = fig_both.add_subplot(gs[0, 1])
        ax_curvature.set_xlabel("$s\\quad/\\quadL$")

        ax_force = fig_both.add_subplot(gs[1, 1])
        ax_force.set_xlabel("$s\\quad/\\quadL$")
        set_metric_labels(ax_curvature, ax_force, COMPARE_APPROX_AND_VARS, use_momentum_and_force)

        plot_3d_cbs(
            ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
        )
        ax_points.plot3D(real_points[:, 0], real_points[:, 1], real_points[:, 2], color='#008080aa')

        plot_cbs_metrics(
            cbs_variables, axis, ls, ADDITIONAL_DUMMIES_PER_SEGMENT, dummy_indices if USE_ADAPTIVE_DUMMIES else dummies,
            SUBSEGMENTS_N, CBS_METRICS_COLOR, CBS_MOMENTUM_AND_FORCE_COLOR, numeric,
            use_momentum_and_force, COMPARE_APPROX_AND_VARS,
            ax_curvature, ax_force,
            node_indices=np.arange(len(nodes)) if USE_ADAPTIVE_DUMMIES else None,
            formula_labels=metric_formula_labels(),
        )

        real_curvature = np.array([k for (k, _) in real_curvature_and_torsion])
        real_torsion = np.array([t for (_, t) in real_curvature_and_torsion])
        real_curvature_torsion = real_curvature * real_torsion
        real_curvature_grad = np.gradient(real_curvature, real_s)
        real_force = np.sqrt(real_curvature_torsion**2 + real_curvature_grad ** 2)
        real_normalized_s = real_s / real_s[-1]

        ax_curvature.plot(real_normalized_s, real_curvature, color='#008080aa', label='reference K')
        ax_force.plot(real_normalized_s, real_force, color='#008080aa', label='reference V')
        show_metric_legend(ax_curvature, ax_force)

        if file_path:
            save_figure(fig_both, f"{file_path}_both")

    if show_plot:
        plt.show()

def run_example(
        example_func,
        save_file_name: str = None,
        numeric: bool = False,
        plot_points: bool = False,
        plot_metrics: bool = False,
        plot_both: bool = False,
        show_plot: bool = False,
):
    wall_distance, points, dummies, tangent_start, tangent_finish = example_func()

    record_convergence = convergence_enabled(save_file_name)
    convergence_rows, record_iteration = convergence_recorder(numeric, tangent_start is None and tangent_finish is None)
    cbs_variables, axis, ls, nodes, dummy_indices = construct_example_cbs(
        points, dummies, tangent_start, tangent_finish,
        record_iteration if record_convergence else None,
    )

    curvature, torsion = get_cbs_curvature_and_numeric_torsion(cbs_variables, axis, ls, SUBSEGMENTS_N) \
        if numeric else get_cbs_curvature_and_torsion(cbs_variables, ls, SUBSEGMENTS_N)

    ss = get_cbs_s(cbs_variables, ls, SUBSEGMENTS_N)

    total_dummy_points_n = len(nodes) - len(dummies)
    use_momentum_and_force = total_dummy_points_n >= DUMMY_POINTS_N_TO_USE_MOMENTUM_AND_FORCE
    momentum, force = get_cbs_momentum_and_force(cbs_variables, ls, SUBSEGMENTS_N) if use_momentum_and_force else (None, None)

    eod = get_cbs_eod_by_momentum(ss, momentum) if use_momentum_and_force else get_cbs_eod(ss, curvature)
    cvi = get_cbs_cvi_by_force(ss, force) if use_momentum_and_force else get_cbs_cvi(ss, curvature, torsion)
    di = get_cbs_di(ss, curvature, torsion)

    cbs_length = ss[-1]

    example_info = f"N: {len(dummies)}+{total_dummy_points_n}{f' (using M and Q)' if use_momentum_and_force else ''}; \
L: {cbs_length:.6f}; EoD: {eod:.6f}; CVI: {cvi:.6f}; DI: {di:.6f}"
    print(example_info)

    file_path = (example_save_folder / save_file_name) if save_file_name else None
    if file_path:
        import os
        os.makedirs(file_path, exist_ok=True)
        if record_convergence:
            save_convergence(file_path, convergence_rows)
            example_info += '\n' + convergence_metadata(points, dummies, dummy_indices,
                                                        tangent_start is None and tangent_finish is None, None)
        with open(f"{file_path}.txt", "w") as file:
            file.write(example_info)

    if plot_points:
        fig_points = plt.figure(figsize=(8, 8))
        ax_points = fig_points.add_subplot(projection="3d")
        ax_points.set_xlabel("X")
        ax_points.set_ylabel("Y")
        ax_points.set_zlabel("Z")

        plot_3d_cbs(
            ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
        )

        # Plot guiding walls
        y_range = (min(nodes[:, 1]), max(nodes[:, 1]))
        z_range = (min(nodes[:, 2]), max(nodes[:, 2]))
        padding = 0.1 * max(y_range[1] - y_range[0], z_range[1] - z_range[0])
        y_range = (y_range[0] - padding, y_range[1] + padding)
        z_range = (z_range[0] - padding, z_range[1] + padding)
        plot_yz_plane(ax_points, 0, y_range, z_range)
        plot_yz_plane(ax_points, wall_distance, y_range, z_range)

        # Plot start/finish directions
        start_dir = 3 * padding * tangent_start
        ax_points.quiver(
            nodes[0, 0], nodes[0, 1], nodes[0, 2],
            start_dir[0], start_dir[1], start_dir[2],
            color='#5faa70aa', arrow_length_ratio=0.1,
        )

        finish_dir = 3 * padding * tangent_finish
        ax_points.quiver(
            nodes[-1, 0], nodes[-1, 1], nodes[-1, 2],
            finish_dir[0], finish_dir[1], finish_dir[2],
            color='#5faa70aa', arrow_length_ratio=0.1,
        )

        if file_path:
            save_figure(fig_points, f"{file_path}_points")

    if plot_metrics:
        fig_metrics = plt.figure(figsize=(16, 5))
        gs = GridSpec(1, 2, figure=fig_metrics, right=0.99, left=0.075, top=0.975, bottom=0.12, wspace=0.15)

        ax_curvature = fig_metrics.add_subplot(gs[0, 0])
        ax_curvature.set_xlabel("$s\\quad/\\quadL$")

        ax_force = fig_metrics.add_subplot(gs[0, 1])
        ax_force.set_xlabel("$s\\quad/\\quadL$")
        set_metric_labels(ax_curvature, ax_force, COMPARE_APPROX_AND_VARS, use_momentum_and_force)

        plot_cbs_metrics(
            cbs_variables, axis, ls, ADDITIONAL_DUMMIES_PER_SEGMENT, dummy_indices if USE_ADAPTIVE_DUMMIES else dummies,
            SUBSEGMENTS_N, CBS_METRICS_COLOR, CBS_MOMENTUM_AND_FORCE_COLOR, numeric,
            use_momentum_and_force, COMPARE_APPROX_AND_VARS,
            ax_curvature, ax_force,
            node_indices=np.arange(len(nodes)) if USE_ADAPTIVE_DUMMIES else None,
            formula_labels=metric_formula_labels(),
        )

        show_metric_legend(ax_curvature, ax_force)

        if file_path:
            save_figure(fig_metrics, f"{file_path}_metrics")

    if plot_both:
        fig_both = plt.figure(figsize=(16, 8))
        gs = GridSpec(2, 2, figure=fig_both, right=0.99, left=0.05, top=0.975, bottom=0.075, hspace=0.15, wspace=0.25)
        ax_points = fig_both.add_subplot(gs[:, 0], projection="3d")
        ax_points.set_xlabel("X")
        ax_points.set_ylabel("Y")
        ax_points.set_zlabel("Z")

        ax_curvature = fig_both.add_subplot(gs[0, 1])
        ax_curvature.set_xlabel("$s\\quad/\\quadL$")

        ax_force = fig_both.add_subplot(gs[1, 1])
        ax_force.set_xlabel("$s\\quad/\\quadL$")
        set_metric_labels(ax_curvature, ax_force, COMPARE_APPROX_AND_VARS, use_momentum_and_force)

        plot_3d_cbs(
            ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
        )

        plot_cbs_metrics(
            cbs_variables, axis, ls, ADDITIONAL_DUMMIES_PER_SEGMENT, dummy_indices if USE_ADAPTIVE_DUMMIES else dummies,
            SUBSEGMENTS_N, CBS_METRICS_COLOR, CBS_MOMENTUM_AND_FORCE_COLOR, numeric,
            use_momentum_and_force, COMPARE_APPROX_AND_VARS,
            ax_curvature, ax_force,
            node_indices=np.arange(len(nodes)) if USE_ADAPTIVE_DUMMIES else None,
            formula_labels=metric_formula_labels(),
        )

        show_metric_legend(ax_curvature, ax_force)

        # Plot guiding walls
        y_range = (min(nodes[:, 1]), max(nodes[:, 1]))
        z_range = (min(nodes[:, 2]), max(nodes[:, 2]))
        padding = 0.1 * max(y_range[1] - y_range[0], z_range[1] - z_range[0])
        y_range = (y_range[0] - padding, y_range[1] + padding)
        z_range = (z_range[0] - padding, z_range[1] + padding)
        plot_yz_plane(ax_points, 0, y_range, z_range)
        plot_yz_plane(ax_points, wall_distance, y_range, z_range)

        # Plot start/finish directions
        start_dir = 3 * padding * tangent_start
        ax_points.quiver(
            nodes[0, 0], nodes[0, 1], nodes[0, 2],
            start_dir[0], start_dir[1], start_dir[2],
            color='#5faa70aa', arrow_length_ratio=0.1,
        )

        finish_dir = 3 * padding * tangent_finish
        ax_points.quiver(
            nodes[-1, 0], nodes[-1, 1], nodes[-1, 2],
            finish_dir[0], finish_dir[1], finish_dir[2],
            color='#5faa70aa', arrow_length_ratio=0.1,
        )

        if file_path:
            save_figure(fig_both, f"{file_path}_both")

    if show_plot:
        plt.show()


if __name__ == '__main__':
    # === Helix curve ===
    # COMPARE_APPROX_AND_VARS = True
    # ADDITIONAL_DUMMIES_PER_SEGMENT = []
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_0",
    # )
    #
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [5]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_5",
    # )
    #
    ADDITIONAL_DUMMIES_PER_SEGMENT = [8]
    run_example_to_compare_cbs_with_real_curve(
        lambda: example_helix(r=1, h=1, segments_n=4),
        plot_both=True, show_plot=False, save_file_name="helix_1_8",
    )
    plot_force_convergence_grid(
        lambda: example_helix(r=1, h=1, segments_n=4),
        dummy_counts=[44, 89, 179],
        columns=2,
        save_file_name="helix",
    )
    #
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [14]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_14",
    # )
    #
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [44]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_44",
    # )
    #
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [89]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_89",
    # )
    #
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [179]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_179",
    # )
    # COMPARE_APPROX_AND_VARS = False
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [80]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=5),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_6real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [70]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=6),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_7real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [45]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=1, segments_n=9),
    #     plot_both=True, show_plot=False, save_file_name="helix_1_10real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=5, h=1, segments_n=4),
    #     plot_both=True, show_plot=True, save_file_name="helix_2",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=5, segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="helix_3_5real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [70]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_helix(r=1, h=5, segments_n=6),
    #     plot_both=True, show_plot=False, save_file_name="helix_3_7real",
    # )
    # # === Logarithmic curve ===
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_logarithmic(segments_n=2),
    #     plot_both=True, show_plot=False, save_file_name="logarithmic_3real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_logarithmic(segments_n=4),
    #     plot_both=True, show_plot=False, save_file_name="logarithmic_5real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [30]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_logarithmic(segments_n=6),
    #     plot_both=True, show_plot=False, save_file_name="logarithmic_7real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [25]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_logarithmic(segments_n=8),
    #     plot_both=True, show_plot=False, save_file_name="logarithmic_9real",
    # )
    # # === Pancake curve ===
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=8),
    #     plot_both=True, show_plot=False, save_file_name="pancake_8real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [40]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=12),
    #     plot_both=True, show_plot=False, save_file_name="pancake_12real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [25]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=16),
    #     plot_both=True, show_plot=False, save_file_name="pancake_16real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [20]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=20),
    #     plot_both=True, show_plot=False, save_file_name="pancake_20real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [15]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=24),
    #     plot_both=True, show_plot=False, save_file_name="pancake_24real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [15]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=25),
    #     plot_both=True, show_plot=False, save_file_name="pancake_25real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [12]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=32),
    #     plot_both=True, show_plot=False, save_file_name="pancake_32real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [6]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_pancake(a=1.0, b=1.0, segments_n=64),
    #     plot_both=True, show_plot=False, save_file_name="pancake_64real",
    # )
    # # === Trefoil knot curve ===
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_knot(segments_n=8),
    #     plot_both=True, show_plot=False, save_file_name="trefoil_8real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [40]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_knot(segments_n=12),
    #     plot_both=True, show_plot=False, save_file_name="trefoil_12real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [25]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_knot(segments_n=16),
    #     plot_both=True, show_plot=False, save_file_name="trefoil_16real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [20]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_knot(segments_n=20),
    #     plot_both=True, show_plot=False, save_file_name="trefoil_20real",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [15]
    # run_example_to_compare_cbs_with_real_curve(
    #     lambda: example_knot(segments_n=24),
    #     plot_both=True, show_plot=False, save_file_name="trefoil_24real",
    # )
    # === Walls example ===
    # Example 1
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[0, 1, 2], start_dir=[1, 0, 0], finish_dir=[-1, 0, 0],
    #         dummy_points=[[1, 0.5, 1]]
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_1_part_1_1",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[0, 1, 2], start_dir=[1, 0, 0], finish_dir=[-1, 0, 0],
    #         dummy_points=[[1, 0, 0]]
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_1_part_1_2",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [50]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[1, 1, 2], start_dir=[1, 0, 0], finish_dir=[-1, 0, 0],
    #         dummy_points=[[2, 0.5, 1]]
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_1_part_2",
    # )
    # # Example 2
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[3,1,1], start_dir=[1,0,2], finish_dir=[1,2,0],
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_2_part_1",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[1,1,1], start_dir=[1,0,0], finish_dir=[1,0,0],
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_2_part_2",
    # )
    # ADDITIONAL_DUMMIES_PER_SEGMENT = [100]
    # run_example(
    #     lambda: example_curve_between_walls(
    #         finish_point=[1,-1,2], start_dir=[1,0,1], finish_dir=[0,-1,0],
    #     ),
    #     plot_both=True, show_plot=False, save_file_name="wall_2_part_3",
    # )
    pass
