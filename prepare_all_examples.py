"""Prepare selected tables and figures for the article.

Edit the configuration below, then run `python prepare_all_examples.py --list`
or `python prepare_all_examples.py --only normal_dummies normal_convergence`.
"""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import example as ex
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from backend import (construct_smart_cbs, get_cbs_s, get_cbs_curvature_and_torsion,
                     get_cbs_momentum_and_force, get_cbs_eod, get_cbs_eod_by_momentum,
                     get_cbs_cvi, get_cbs_cvi_by_force)
from backend.position import _adaptive_angles
from backend.utils import format_csv_value


# ---- Article settings: edit section names, table/figure numbers and cases here. ----
OUTPUT_DIR = Path('examples/article')
IMAGE_FORMAT = 'png'  # 'png' or 'svg'
SHOW_PLOT = False
SHOW_LEGEND = True
K_FORMULA_NUMBER = '?'
M_FORMULA_NUMBER = '?'
V_FORMULA_NUMBER = '?'
Q_FORMULA_NUMBER = '?'
REFINEMENT_ITERATIONS = 6
SUBSEGMENTS = 25

# `both` = 3D curve and K/V plots; `metrics` = K/V plots only.
# Use None to omit a figure while keeping the case in the table.
NORMAL_DUMMIES = {
    'table': '1', 'points': 5,
    'cases': [
        {'d': 0, 'figure': '7a', 'kind': 'both'},
        {'d': 5, 'figure': None},
        {'d': 8, 'figure': '7b', 'kind': 'both'},
        {'d': 14, 'figure': None},
        {'d': 44, 'figure': None},
        {'d': 89, 'figure': None},
        {'d': 179, 'figure': None},
    ],
    'metrics_grid': {'dummies': [14, 44], 'columns': 2, 'figure': '7c'},
    'grid': {'dummies': [89, 179], 'columns': 2, 'figure': '7d'},
}
NORMAL_CONVERGENCE = [
    {'d': 8, 'table': '2a'},
    {'d': 179, 'table': '2b'},
]
NORMAL_POINTS = {
    'table': '3',
    'cases': [
        {'points': 5, 'd': 89, 'figure': None},
        {'points': 6, 'd': 80, 'figure': '7e'},
        {'points': 7, 'd': 70, 'figure': '7f'},
        {'points': 10, 'd': 45, 'figure': '7g'},
    ],
}

# For these examples `figures` is the list of real-point counts to draw.
# Figure suffixes a, b, c... follow the order in this list.
OTHER_EXAMPLES = {
    'flattened': {'table': '4', 'figure': '8', 'cases': {5: 100}, 'figures': [5]},
    'elongated': {'table': '5', 'figure': '9', 'cases': {5: 100, 7: 70}, 'figures': [7]},
    'logarithmic': {'table': '6', 'figure': '10', 'cases': {3: 100, 5: 50, 7: 30, 9: 25}, 'figures': [3, 9]},
    'pancake': {'table': '7', 'figure': '11',
                'cases': {8: 50, 12: 40, 16: 25, 20: 20, 24: 15, 25: 15, 32: 12, 64: 6},
                'figures': [8, 20, 64]},
    'knot': {'table': '8', 'figure': '12',
             'cases': {8: 50, 12: 40, 16: 25, 20: 20, 24: 15}, 'figures': [8, 16, 24]},
}
HERMITE = [
    {'figure': '18', 'finish': [0, 1, 2], 'start_dir': [1, 0, 0], 'finish_dir': [-1, 0, 0],
     'initial_dummies': [[1, .5, 1]], 'd': 50},
    {'figure': '19', 'finish': [1, 1, 2], 'start_dir': [1, 0, 0], 'finish_dir': [-1, 0, 0],
     'initial_dummies': [[2, .5, 1]], 'd': 50},
    {'figure': '20', 'finish': [3, 1, 1], 'start_dir': [1, 0, 2], 'finish_dir': [1, 2, 0],
     'initial_dummies': [], 'd': 100},
    {'figure': '21', 'finish': [1, -1, 2], 'start_dir': [1, 0, 1], 'finish_dir': [0, -1, 0],
     'initial_dummies': [], 'd': 100},
]
# ---- End of article settings. ----


@lru_cache(maxsize=None)
def source_curve(family, points):
    """Use the existing examples; `points` means real points, not segments."""
    if family == 'normal':
        return ex.example_helix(1, 1, points - 1)
    if family == 'flattened':
        return ex.example_helix(5, 1, points - 1)
    if family == 'elongated':
        return ex.example_helix(1, 5, points - 1)
    if family == 'logarithmic':
        return ex.example_logarithmic(points - 1)
    if family == 'pancake':
        return ex.example_pancake(1, 1, points)
    if family == 'knot':
        return ex.example_knot(points)
    raise ValueError(f'Unknown curve: {family}')


def calculate(source, dummies_per_segment):
    real_points, real_s, real_kt, points, dummies, start, finish, eod, cvi, di = source
    solution = construct_smart_cbs(
        points, dummies, start, finish,
        additional_dummies_per_segment=[dummies_per_segment] if dummies_per_segment else [],
        refinement_iterations_n=REFINEMENT_ITERATIONS,
    )
    variables, axis, lengths, nodes, final_dummies = solution
    loop = start is None and finish is None
    psi, _ = _adaptive_angles(nodes, start, finish, loop)
    s = get_cbs_s(variables, lengths, SUBSEGMENTS)
    with np.errstate(divide='ignore', invalid='ignore'):
        curvature, torsion = get_cbs_curvature_and_torsion(variables, lengths, SUBSEGMENTS)
        moment, force = get_cbs_momentum_and_force(variables, lengths, SUBSEGMENTS)
        metrics = {'psi_max_deg': np.degrees(np.max(psi)), 'L': s[-1],
                   'EoD': get_cbs_eod(s, curvature), 'EoD_M': get_cbs_eod_by_momentum(s, moment),
                   'CVI': get_cbs_cvi(s, curvature, torsion), 'CVI_Q': get_cbs_cvi_by_force(s, force)}
    return {'source': source, 'd': dummies_per_segment, 'solution': solution,
            'dummy_total': int(np.count_nonzero(final_dummies)), **metrics}


def reference_row(source, label, paired):
    _, s, _, _, _, _, _, eod, cvi, _ = source
    if paired:
        return {label: 'Reference', 'psi_max_deg': '', 'L': s[-1], 'EoD': eod,
                'EoD_M': '', 'CVI': cvi, 'CVI_Q': ''}
    return {label: 'Reference', 'psi_max_deg': '', 'L': s[-1], 'EoD_M': eod, 'CVI_Q': cvi}


def write_table(number, columns, rows):
    path = OUTPUT_DIR / f'table_{number}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: format_csv_value(row.get(key, '')) for key in columns} for row in rows)
    print(f'Saved {path}', flush=True)


def draw_metrics_grid(results, config):
    counts, columns = config['dummies'], config['columns']
    if not counts or not isinstance(columns, int) or isinstance(columns, bool) or columns < 1:
        raise ValueError('The metrics grid needs dummy counts and a positive column count.')
    rows = (len(counts) + columns - 1) // columns
    fig = plt.figure(figsize=(7 * columns, 7 * rows), constrained_layout=True)
    grid = fig.add_gridspec(2 * rows, 2 * columns)
    for index, count in enumerate(counts):
        row, column = divmod(index, columns)
        in_row = min(columns, len(counts) - row * columns)
        col = columns - in_row + 2 * column
        curvature_ax = fig.add_subplot(grid[2 * row, col:col + 2])
        force_ax = fig.add_subplot(grid[2 * row + 1, col:col + 2])
        result = results[count]
        curvature_ax.set_title(f"d = {count} ({result['dummy_total']} in total)")
        variables, axis, lengths, _, _ = result['solution']
        source = result['source']
        for ax in (curvature_ax, force_ax):
            ax.set_xlabel(r'$s\quad/\quad L$')
        ex.set_metric_labels(curvature_ax, force_ax, True, False)
        ex.plot_cbs_metrics(
            variables, axis, lengths, [count], source[4], SUBSEGMENTS,
            ex.CBS_METRICS_COLOR, ex.CBS_MOMENTUM_AND_FORCE_COLOR,
            compare_approx_and_vars=True, ax_curvature=curvature_ax, ax_force=force_ax,
            formula_labels=ex.metric_formula_labels(),
        )
        real_s, real_kt = source[1:3]
        k, t = real_kt[:, 0], real_kt[:, 1]
        v = np.sqrt(np.gradient(k, real_s) ** 2 + (k * t) ** 2)
        curvature_ax.plot(real_s / real_s[-1], k, color='#008080aa', label='reference K')
        force_ax.plot(real_s / real_s[-1], v, color='#008080aa', label='reference V')
        ex.show_metric_legend(curvature_ax, force_ax)
    path = OUTPUT_DIR / f"figure_{config['figure']}_metrics_grid"
    path.parent.mkdir(parents=True, exist_ok=True)
    ex.save_figure(fig, path)
    print(f'Saved {path}.{IMAGE_FORMAT}', flush=True)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def draw_case(result, figure_number, kind='both', compare=False, walls=None):
    if kind not in ('both', 'metrics'):
        raise ValueError(f'Unknown figure kind: {kind}')
    variables, axis, lengths, nodes, final_dummies = result['solution']
    source = result['source']
    if kind == 'both':
        fig = plt.figure(figsize=(16, 8))
        grid = GridSpec(2, 2, figure=fig, right=.99, left=.05, top=.99, bottom=.075, hspace=.15, wspace=.25)
        points_ax = fig.add_subplot(grid[:, 0], projection='3d')
        points_ax.set_xlabel('X'); points_ax.set_ylabel('Y'); points_ax.set_zlabel('Z')
        ex.plot_3d_cbs(points_ax, nodes, final_dummies, variables, axis, lengths, SUBSEGMENTS, color='coral')
        if source is not None:
            real_points = source[0]
            points_ax.plot3D(real_points[:, 0], real_points[:, 1], real_points[:, 2], color='#008080aa')
        if walls is not None:
            wall_distance, start, finish, _ = walls
            y_range = (np.min(nodes[:, 1]), np.max(nodes[:, 1]))
            z_range = (np.min(nodes[:, 2]), np.max(nodes[:, 2]))
            padding = .1 * max(np.ptp(nodes[:, 1]), np.ptp(nodes[:, 2]))
            y_range = (y_range[0] - padding, y_range[1] + padding)
            z_range = (z_range[0] - padding, z_range[1] + padding)
            ex.plot_yz_plane(points_ax, 0, y_range, z_range)
            ex.plot_yz_plane(points_ax, wall_distance, y_range, z_range)
            for point, direction in ((nodes[0], start), (nodes[-1], finish)):
                vec = 3 * padding * direction
                points_ax.quiver(*point, *vec, color='#5faa70aa', arrow_length_ratio=.1)
        curvature_ax, force_ax = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
        torsion_ax = darbu_ax = None
    else:
        fig = plt.figure(figsize=(16, 5))
        grid = GridSpec(1, 2, figure=fig, right=.99, left=.075, top=.975, bottom=.12, wspace=.15)
        curvature_ax, force_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
        torsion_ax = darbu_ax = None
    curvature_ax.set_xlabel(r'$s\quad/\quad L$'); force_ax.set_xlabel(r'$s\quad/\quad L$')
    ex.set_metric_labels(curvature_ax, force_ax, compare, not compare)
    initial_dummies = source[4] if source is not None else walls[3]
    ex.plot_cbs_metrics(
        variables, axis, lengths, [result['d']], initial_dummies, SUBSEGMENTS,
        ex.CBS_METRICS_COLOR, ex.CBS_MOMENTUM_AND_FORCE_COLOR,
        use_momentum_and_force=not compare, compare_approx_and_vars=compare,
        ax_curvature=curvature_ax, ax_force=force_ax, ax_torsion=torsion_ax, ax_darbu=darbu_ax,
        formula_labels=ex.metric_formula_labels(),
    )
    if source is not None:
        _, real_s, real_kt, *_ = source
        k, t = real_kt[:, 0], real_kt[:, 1]
        s = real_s / real_s[-1]
        n = np.sqrt(np.gradient(k, real_s) ** 2 + (k * t) ** 2)
        curvature_ax.plot(s, k, color='#008080aa', label='reference K')
        force_ax.plot(s, n, color='#008080aa', label='reference V')
    ex.show_metric_legend(*[ax for ax in (curvature_ax, force_ax, torsion_ax, darbu_ax) if ax is not None])
    path = OUTPUT_DIR / f'figure_{figure_number}'
    path.parent.mkdir(parents=True, exist_ok=True)
    ex.save_figure(fig, path)
    print(f'Saved {path}.{IMAGE_FORMAT}', flush=True)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def prepare_normal_dummies(tables, figures):
    cfg = NORMAL_DUMMIES
    source = source_curve('normal', cfg['points'])
    needed = {c['d'] for c in cfg['cases'] if tables or (figures and c.get('figure'))}
    grid = cfg.get('grid')
    metrics_grid = cfg.get('metrics_grid')
    for selected_grid in (grid, metrics_grid):
        if figures and selected_grid and selected_grid.get('figure'):
            needed.update(selected_grid['dummies'])
    results = {}
    for d in sorted(needed):
        print(f'normal: {d} dummies per segment', flush=True)
        results[d] = calculate(source, d)
    if tables:
        rows = [{'Dummies': results[c['d']]['dummy_total'], **{k: results[c['d']][k] for k in ('psi_max_deg', 'L', 'EoD', 'EoD_M', 'CVI', 'CVI_Q')}} for c in cfg['cases']]
        rows.append(reference_row(source, 'Dummies', True))
        write_table(cfg['table'], ['Dummies', 'psi_max_deg', 'L', 'EoD', 'EoD_M', 'CVI', 'CVI_Q'], rows)
    if figures:
        for case in cfg['cases']:
            if case.get('figure'):
                draw_case(results[case['d']], case['figure'], case.get('kind', 'both'), compare=True)
        if metrics_grid and metrics_grid.get('figure'):
            draw_metrics_grid(results, metrics_grid)
        if grid and grid.get('figure'):
            ex.plot_force_convergence_grid(
                lambda: source, grid['dummies'], columns=grid['columns'],
                save_file_name=f"figure_{grid['figure']}", show_plot=SHOW_PLOT,
                prepared_cases={d: results[d]['solution'] for d in grid['dummies']},
            )
            print(f"Saved figure_{grid['figure']}_force_grid.{IMAGE_FORMAT}", flush=True)


def prepare_point_table(family, cfg, tables, figures):
    source_reference = None
    if figures and 'cases' in cfg and isinstance(cfg['cases'], dict):
        missing = set(cfg['figures']) - set(cfg['cases'])
        if missing:
            raise ValueError(f'{family}: figure points missing from cases: {sorted(missing)}')
    if isinstance(cfg['cases'], dict):
        cases = [{'points': points, 'd': d, 'figure':
                  f"{cfg['figure']}{chr(ord('a') + cfg['figures'].index(points))}" if points in cfg['figures'] else None}
                 for points, d in cfg['cases'].items()]
    else:
        cases = cfg['cases']
    rows = []
    for case in cases:
        if not tables and not (figures and case.get('figure')):
            continue
        points, d = case['points'], case['d']
        print(f'{family}: {points} real points, {d} dummies per segment', flush=True)
        source = source_curve(family, points)
        source_reference = source
        result = calculate(source, d)
        rows.append({'Points': f"{points} (+{result['dummy_total']} dummies)",
                     **{k: result[k] for k in ('psi_max_deg', 'L', 'EoD_M', 'CVI_Q')}})
        if figures and case.get('figure'):
            draw_case(result, case['figure'], compare=False)
    if tables and source_reference is not None:
        rows.append(reference_row(source_reference, 'Points', False))
        write_table(cfg['table'], ['Points', 'psi_max_deg', 'L', 'EoD_M', 'CVI_Q'], rows)


def prepare_convergence():
    source = source_curve('normal', NORMAL_DUMMIES['points'])
    _, s, kt, points, dummies, start, finish, *_ = source
    reference_curvature = np.trapezoid(kt[:, 0], s) / s[-1]
    for case in NORMAL_CONVERGENCE:
        d = case['d']
        print(f'normal convergence: {d} dummies per segment', flush=True)
        ex.ADDITIONAL_DUMMIES_PER_SEGMENT = [d]
        rows, callback = ex.convergence_recorder(False, start is None and finish is None, reference_curvature)
        _, _, _, _, final_dummies = ex.construct_example_cbs(points, dummies, start, finish, callback)
        write_table(case['table'], ['j', 'L', 'EoD', 'EoD_M', 'CVI', 'CVI_Q', 'delta_W_max', 'delta_M_max'], rows)
        metadata = ex.convergence_metadata(points, dummies, final_dummies, start is None and finish is None, reference_curvature)
        (OUTPUT_DIR / f"table_{case['table']}_info.txt").write_text(metadata + '\n', encoding='utf-8')


def prepare_hermite():
    for case in HERMITE:
        print(f"Hermite figure {case['figure']}", flush=True)
        wall, points, dummies, start, finish = ex.example_curve_between_walls(
            case['finish'], case['start_dir'], case['finish_dir'], case['initial_dummies'])
        solution = construct_smart_cbs(points, dummies, start, finish,
                                       additional_dummies_per_segment=[case['d']] if case['d'] else [],
                                       refinement_iterations_n=REFINEMENT_ITERATIONS)
        result = {'source': None, 'd': case['d'], 'solution': solution}
        draw_case(result, case['figure'], compare=False, walls=(wall, start, finish, dummies))


def main():
    sections = ['normal_dummies', 'normal_convergence', 'normal_points', *OTHER_EXAMPLES, 'hermite']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', choices=sections, help='Prepare only these sections')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--tables-only', action='store_true')
    modes.add_argument('--figures-only', action='store_true')
    parser.add_argument('--list', action='store_true', help='List available sections and exit')
    args = parser.parse_args()
    if args.list:
        print('\n'.join(sections))
        return
    if IMAGE_FORMAT not in ('png', 'svg'):
        raise ValueError("IMAGE_FORMAT must be 'png' or 'svg'.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ex.example_save_folder = OUTPUT_DIR
    ex.IMAGE_FORMAT = IMAGE_FORMAT
    ex.SHOW_METRIC_LEGEND = SHOW_LEGEND
    ex.K_FORMULA_NUMBER, ex.M_FORMULA_NUMBER = K_FORMULA_NUMBER, M_FORMULA_NUMBER
    ex.V_FORMULA_NUMBER, ex.Q_FORMULA_NUMBER = V_FORMULA_NUMBER, Q_FORMULA_NUMBER
    ex.REFINEMENT_ITERATIONS_N, ex.SUBSEGMENTS_N = REFINEMENT_ITERATIONS, SUBSEGMENTS
    ex.USE_ADAPTIVE_DUMMIES = False
    selected = args.only or sections
    tables, figures = not args.figures_only, not args.tables_only
    if 'normal_dummies' in selected:
        prepare_normal_dummies(tables, figures)
    if 'normal_convergence' in selected and tables:
        prepare_convergence()
    if 'normal_points' in selected:
        prepare_point_table('normal', NORMAL_POINTS, tables, figures)
    for family, config in OTHER_EXAMPLES.items():
        if family in selected:
            prepare_point_table(family, config, tables, figures)
    if 'hermite' in selected and figures:
        prepare_hermite()


if __name__ == '__main__':
    main()
