from mpl_toolkits.axisartist import Axes
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from backend import get_cbs_points, get_cbs_curvature_and_torsion, get_cbs_s, get_cbs_curvature_and_numeric_torsion, \
    get_cbs_momentum_and_force


def plot_3d_cbs(
    ax_points: Axes3D,
    nodes: np.ndarray,
    dummy_indices: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    color: str,
    show_nodes: bool = True,
):
    points, new_dummy_indices = get_cbs_points(nodes, dummy_indices, cbs_variables, axis, ls, subsegments_n)

    node_colors = ['#cc000000' if di else '#223322aa' for di in dummy_indices]

    ax_points.plot3D(points[:, 0], points[:, 1], points[:, 2], color=color)
    # ax_points.scatter3D(points[:, 0], points[:, 1], points[:, 2], color='#ff5f7088')
    if show_nodes:
        ax_points.scatter3D(nodes[:, 0], nodes[:, 1], nodes[:, 2], color=node_colors)

def plot_cbs_metrics(
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    dummies_per_segment: list[int],
    initial_dummy_indices: np.ndarray,
    subsegments_n: int,
    color: str,
    momentum_and_force_color: str,
    numeric = False,
    use_momentum_and_force = False,
    compare_approx_and_vars = False,
    ax_curvature: Axes = None,
    ax_force: Axes = None,
    ax_torsion: Axes = None,
    ax_darbu: Axes = None,
    node_indices: np.ndarray = None,
    formula_labels: dict = None,
):
    labels = formula_labels or {}
    ss = get_cbs_s(cbs_variables, ls, subsegments_n)

    curvature, torsion = get_cbs_curvature_and_numeric_torsion(cbs_variables, axis, ls, subsegments_n) \
        if numeric else get_cbs_curvature_and_torsion(cbs_variables, ls, subsegments_n)

    momentum, force = get_cbs_momentum_and_force(cbs_variables, ls, subsegments_n)
    force_approx = None
    if compare_approx_and_vars or not use_momentum_and_force:
        curvature_torsion = curvature * torsion
        curvature_grad = np.gradient(curvature, ss)
        force_approx = (curvature_torsion ** 2 + curvature_grad ** 2) ** 0.5

    node_ss_colors = ['#cc0000aa' if di else '#223322aa' for di in initial_dummy_indices]
    skip_n = int(np.prod([d + 1 for d in dummies_per_segment])) * subsegments_n

    cbs_length = ss[-1]
    ss_normalized = ss / cbs_length
    node_ss_normalized = ss_normalized[::skip_n] if node_indices is None else ss_normalized[node_indices * subsegments_n]

    if ax_curvature:
        if compare_approx_and_vars:
            ax_curvature.plot(ss_normalized, curvature, color=color, label=labels.get('K', 'K'))
            ax_curvature.plot(ss_normalized, momentum, color=momentum_and_force_color, linestyle='dashed', label=labels.get('M', '|M|'))
            ymin = min(np.min(momentum), np.min(curvature))
            ymax = max(np.max(momentum), np.max(curvature))
            ax_curvature.vlines(node_ss_normalized, ymin=ymin, ymax=ymax, colors=node_ss_colors,
                            linestyles='dashed')
        elif use_momentum_and_force:
            ax_curvature.plot(ss_normalized, momentum, color=momentum_and_force_color, linestyle='dashed', label=labels.get('M', '|M|'))
            ax_curvature.vlines(node_ss_normalized, ymin=np.min(momentum), ymax=np.max(momentum), colors=node_ss_colors,
                            linestyles='dashed')
        else:
            ax_curvature.plot(ss_normalized, curvature, color=color, label=labels.get('K', 'K'))
            ax_curvature.vlines(node_ss_normalized, ymin=np.min(curvature), ymax=np.max(curvature), colors=node_ss_colors,
                            linestyles='dashed')

    if ax_torsion:
        ax_torsion.plot(ss_normalized, torsion, color=color, label='T')
        ax_torsion.vlines(node_ss_normalized, ymin=np.min(torsion), ymax=np.max(torsion), colors=node_ss_colors, linestyles='dashed')

    if ax_darbu:
        darbu = (curvature ** 2 + torsion ** 2) ** 0.5
        ax_darbu.plot(ss_normalized, darbu, color=color, label=r'$\Omega$')
        ax_darbu.vlines(node_ss_normalized, ymin=np.min(darbu), ymax=np.max(darbu), colors=node_ss_colors, linestyles='dashed')

    if ax_force:
        if compare_approx_and_vars:
            ax_force.plot(ss_normalized, force_approx, color=color, label=labels.get('N', 'N'))
            ax_force.plot(ss_normalized, force, color=momentum_and_force_color, linestyle='dashed', label=labels.get('Q', '|Q|'))
            ymin = min(np.min(force), np.min(force_approx))
            ymax = max(np.max(force), np.max(force_approx))
            ax_force.vlines(node_ss_normalized, ymin=ymin, ymax=ymax, colors=node_ss_colors,
                            linestyles='dashed')
        elif use_momentum_and_force:
            ax_force.plot(ss_normalized, force, color=momentum_and_force_color, linestyle='dashed', label=labels.get('Q', '|Q|'))
            ax_force.vlines(node_ss_normalized, ymin=np.min(force), ymax=np.max(force), colors=node_ss_colors,
                            linestyles='dashed')
        else:
            ax_force.plot(ss_normalized, force_approx, color=color, label=labels.get('N', 'N'))
            ax_force.vlines(node_ss_normalized, ymin=np.min(force_approx), ymax=np.max(force_approx), colors=node_ss_colors,
                            linestyles='dashed')


def plot_yz_plane(
    ax: Axes3D,
    x: float,
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    color: str = '#cccccc',
    alpha: float = 0.25,
    resolution: int = 10,
):
    y = np.linspace(y_range[0], y_range[1], resolution)
    z = np.linspace(z_range[0], z_range[1], resolution)

    y, z = np.meshgrid(y, z)
    x = x * np.ones(y.shape)

    ax.plot_surface(x, y, z, color=color, alpha=alpha, edgecolor='none')
