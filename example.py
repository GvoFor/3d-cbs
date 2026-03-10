import numpy as np
from scipy.optimize import brentq

from backend import construct_smart_cbs, get_cbs_curvature_and_torsion, get_cbs_s, get_cbs_cvi, get_cbs_eod, \
    get_draw_curvature_data, get_cbs_darbu_integral
from frontend import plot_3d_cbs, plot_curvature_and_torsion, plot_yz_plane

import matplotlib
matplotlib.use('tkagg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ↓ Input ↓
ADDITIONAL_DUMMIES_PER_SEGMENT = [3,4,]
SUBSEGMENTS_N = 25

DRAW_CURVATURE = False
DRAW_CURVATURE_N = 21
DRAW_CURVATURE_SCALAR = 0.4
SAVE_SIMILARITY_TABLE = False
# ↑ Input ↑


def example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi,
    curve_r, curve_k, curve_s, curve_phi,
    quality, is_loop=False, tangent_start=None, tangent_end=None,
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
    curvature = np.array([
        curve_k(phi) for phi in phis
    ])

    nodes = np.array([
        curve_r(phi) for phi in input_nodes_phis
    ])
    dummies = np.zeros(len(nodes))

    return points, s, curvature, \
        nodes, dummies, tangent_start, tangent_end, \
        curve_r, curve_k, curve_phi, quality

def analytical_example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi,
    curve_r, curve_v, curve_k, curve_s, curve_phi,
    quality, is_loop=False, tangent_start=None, tangent_end=None,
):
    if not is_loop:
        tangent_start = np.array(curve_v(phi0)) if tangent_start is None else tangent_start
        tangent_end = np.array(curve_v(phi1)) if tangent_end is None else tangent_end

    return example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_k, curve_s, curve_phi,
        quality, is_loop=False, tangent_start=tangent_start, tangent_end=tangent_end,
    )

def nonanalytical_example(
    phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
    curve_r, curve_v, curve_a,
    is_loop=False, tangent_start=None, tangent_end=None,
):
    def curve_k(phi):
        A = np.array(curve_a(phi))
        V = np.array(curve_v(phi))
        v = np.linalg.norm(V)
        return (v**2 * A - np.dot(A, V) * V) / v**4

    def curve_s(phi):
        phis_ = np.arange(phi0, phi + integration_d_phi/2, integration_d_phi)
        vs_ = np.array([np.linalg.norm(v) for v in [curve_v(phi) for phi in phis_]])
        return np.trapezoid(vs_, dx=integration_d_phi)

    def curve_phi(s):
        def error_func(phi_guess):
            return curve_s(phi_guess) - s
        upper_bound = phi0 + s * 10.0

        phi_solution = brentq(error_func, phi0, upper_bound)
        return phi_solution

    phis = np.arange(phi0, phi1 + integration_d_phi / 2, integration_d_phi)
    ks = np.array([np.linalg.norm(k) for k in [curve_k(phi) for phi in phis]])
    vs = np.array([np.linalg.norm(v) for v in [curve_v(phi) for phi in phis]])

    quality = -1
    assert quality != -1

    # eod = np.trapezoid(ks**2 * vs, dx=integration_d_phi)
    # cvi = np.trapezoid(np.gradient(ks, phis) ** 2 / vs, dx=integration_d_phi)

    return example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_k, curve_s, curve_phi,
        quality, is_loop=is_loop, tangent_start=tangent_start, tangent_end=tangent_end,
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

    def curve_k(phi):
        k = r / rh2
        return [-k * np.cos(phi), -k * np.sin(phi), 0]

    def curve_s(phi):
        return (phi - phi0) * rh

    def curve_phi(s):
        return phi0 + s / rh

    # eod = 2 * np.pi * r ** 2 / rh ** 3
    # cvi = 0

    quality = phi1 - phi0

    return analytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_v, curve_k, curve_s, curve_phi,
        quality,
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

    def curve_k(phi):
        e, c, s = np.exp(phi), np.cos(phi), np.sin(phi)
        denominator = 3 * e
        return  [-(c + s) / denominator, (c - s) / denominator, 0]

    def curve_s(phi):
        return (3**0.5) * (np.exp(phi) - np.exp(phi0))

    def curve_phi(s):
        return np.log(np.exp(phi0) + s / (3**0.5))

    # eod = 2 * 3**0.5 / 9 * (np.exp(-phi0) - np.exp(-phi1))
    # cvi = 2 * 3**0.5 / 81 * (np.exp(-3*phi0) - np.exp(-3*phi1))

    quality = -1
    assert quality != -1

    return analytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi,
        curve_r, curve_v, curve_k, curve_s, curve_phi,
        quality,
    )

def example_pancake(a: float, b: float, segments_n: int):
    phi0 = 0
    phi1 = np.pi * 2
    curve_d_phi = (phi1 - phi0) / 360
    input_nodes_d_phi = (phi1 - phi0) / segments_n
    integration_d_phi = 0.01

    def curve_r(phi):
        return [a * np.cos(phi), a * np.sin(phi), b * np.sin(2*phi)]

    def curve_v(phi):
        return [-a * np.sin(phi), a * np.cos(phi), 2*b * np.cos(2*phi)]

    def curve_a(phi):
        return [-a * np.cos(phi), -a * np.sin(phi), -4*b * np.sin(2*phi)]

    return nonanalytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
        curve_r, curve_v, curve_a,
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

    return nonanalytical_example(
        phi0, phi1, curve_d_phi, input_nodes_d_phi, integration_d_phi,
        curve_r, curve_v, curve_a,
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

def run_example_to_compare_cbs_with_real_curve(example_func):
    real_points, real_s, real_curvature, nodes, dummies, tangent_start, tangent_end, \
        curve_r, curve_k, curve_phi, real_quality = example_func()

    cbs_variables, axis, ls, nodes, dummy_indices = construct_smart_cbs(
        nodes, dummies, tangent_start, tangent_end,
        additional_dummies_per_segment=ADDITIONAL_DUMMIES_PER_SEGMENT,
    )

    curvature, torsion = get_cbs_curvature_and_torsion(cbs_variables, axis, ls, SUBSEGMENTS_N)
    curvature_mag = np.array([np.linalg.norm(k) for k in curvature])
    torsion_mag = np.array([np.linalg.norm(k) for k in torsion])

    ss = get_cbs_s(cbs_variables, ls, SUBSEGMENTS_N)

    # eod = get_cbs_eod(ss, curvature_mag)
    # cvi = get_cbs_cvi(ss, curvature_mag)
    quality = get_cbs_darbu_integral(ss, curvature_mag, torsion_mag)

    real_length = real_s[-1]
    cbs_length = ss[-1]

    # print(f"Real curve L: {real_length}; EoD: {real_eod:.6f}; CVI: {real_cvi:.6f}")
    # print(f"Our curve L: {cbs_length}; EoD: {eod:.6f}; CVI: {cvi:.6f}")

    print(f"Real curve L: {real_length}; quality: {real_quality:.6f}")
    print(f"Our curve L: {cbs_length}; quality: {quality:.6f}")

    fig = plt.figure(figsize=(12, 6))

    gs = GridSpec(3, 2, figure=fig, right=0.99, left=0.01, top=0.95, bottom=0.1, hspace=0.2)

    ax_points = fig.add_subplot(gs[:, 0], projection="3d")
    ax_points.set_xlabel("X")
    ax_points.set_ylabel("Y")
    ax_points.set_zlabel("Z")
    ax_curvature_normalized_s = fig.add_subplot(gs[0, 1])
    ax_curvature_normalized_s.set_xlabel("s / L")
    ax_curvature_normalized_s.set_ylabel("K")
    ax_torsion_normalized_s = fig.add_subplot(gs[1, 1])
    ax_torsion_normalized_s.set_xlabel("s / L")
    ax_torsion_normalized_s.set_ylabel("T")
    ax_darbu_normalized_s = fig.add_subplot(gs[2, 1])
    ax_darbu_normalized_s.set_xlabel("s / L")
    ax_darbu_normalized_s.set_ylabel("Omega")

    plot_3d_cbs(
        ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
    )
    plot_curvature_and_torsion(
        ax_curvature_normalized_s, ax_torsion_normalized_s, ax_darbu_normalized_s, cbs_variables, axis, ls,
        ADDITIONAL_DUMMIES_PER_SEGMENT, dummies, color='#ff5f70aa', subsegments_n=SUBSEGMENTS_N,
    )

    ax_points.plot3D(real_points[:, 0], real_points[:, 1], real_points[:, 2], color='#008080aa')

    real_curvature_mag = [np.linalg.norm(k) for k in real_curvature]
    real_normalized_s = real_s / real_s[-1]

    # ax_curvature1.plot(real_s, real_curvature_mag, color='#008080aa')
    ax_curvature_normalized_s.plot(real_normalized_s, real_curvature_mag, color='#008080aa')

    if DRAW_CURVATURE:
        s, points, curvature, _ = get_draw_curvature_data(nodes, cbs_variables, axis, ls, SUBSEGMENTS_N, ss, DRAW_CURVATURE_N)
        # curvature_to_draw = (curvature + torsion) * DRAW_CURVATURE_SCALAR
        curvature_to_draw = curvature * DRAW_CURVATURE_SCALAR
        ax_points.quiver(
            points[:, 0], points[:, 1], points[:, 2],
            curvature_to_draw[:, 0], curvature_to_draw[:, 1], curvature_to_draw[:, 2],
            color='#ff5f70aa', arrow_length_ratio=0.1
        )

        s_normalized = s / cbs_length
        real_s = s_normalized * real_length
        phis = np.array([curve_phi(s) for s in real_s])
        real_points = np.array([curve_r(phi) for phi in phis])
        real_curvature = np.array([curve_k(phi) for phi in phis])
        real_curvature_to_draw = real_curvature * DRAW_CURVATURE_SCALAR

        ax_points.quiver(
            real_points[:, 0], real_points[:, 1], real_points[:, 2],
            real_curvature_to_draw[:, 0], real_curvature_to_draw[:, 1], real_curvature_to_draw[:, 2],
            color='#008080aa', arrow_length_ratio=0.1
        )

        if SAVE_SIMILARITY_TABLE:
            similarity = np.array([np.linalg.norm(np.cross(v1, v2)) for (v1, v2) in zip(curvature, real_curvature)])
            similarity_table = np.stack([s_normalized, similarity], axis=0)
            np.savetxt("similarity_table.csv", similarity_table, fmt='%.5f', delimiter=',')

    plt.show()

# def run_example_to_compare_cbs_with_library_curve(example_func):
#     wall_distance, points, dummies, tangent_start, tangent_finish = example_func()
#
#     cbs_variables, axis, ls, nodes, dummy_indices = construct_smart_cbs(
#         points, dummies, tangent_start, tangent_finish,
#         additional_dummies_per_segment=ADDITIONAL_DUMMIES_PER_SEGMENT,
#     )
#
#     curvature, torsion = get_cbs_curvature_and_torsion(cbs_variables, axis, ls, SUBSEGMENTS_N)
#     curvature_mag = np.array([np.linalg.norm(k) for k in curvature])
#
#     ss = get_cbs_s(cbs_variables, ls, SUBSEGMENTS_N)
#
#     eod = get_cbs_eod(ss, curvature_mag)
#     cvi = get_cbs_cvi(ss, curvature_mag)
#
#     # real_length = real_s[-1]
#     cbs_length = ss[-1]
#
#     # print(f"Real curve L: {real_length}; EoD: {real_eod:.6f}; CVI: {real_cvi:.6f}")
#     print(f"Our curve L: {cbs_length}; EoD: {eod:.6f}; CVI: {cvi:.6f}")
#
#     fig = plt.figure(figsize=(12, 6))
#
#     gs = GridSpec(3, 2, figure=fig, right=0.99, left=0.01, top=0.95, bottom=0.1, hspace=0.2)
#
#     ax_points = fig.add_subplot(gs[:, 0], projection="3d")
#     ax_points.set_xlabel("X")
#     ax_points.set_ylabel("Y")
#     ax_points.set_zlabel("Z")
#     ax_curvature_normalized_s = fig.add_subplot(gs[0, 1])
#     ax_curvature_normalized_s.set_xlabel("s / L")
#     ax_curvature_normalized_s.set_ylabel("K")
#     ax_torsion_normalized_s = fig.add_subplot(gs[1, 1])
#     ax_torsion_normalized_s.set_xlabel("s / L")
#     ax_torsion_normalized_s.set_ylabel("T")
#     ax_darbu_normalized_s = fig.add_subplot(gs[2, 1])
#     ax_darbu_normalized_s.set_xlabel("s / L")
#     ax_darbu_normalized_s.set_ylabel("Omega")
#
#     # Plot guiding walls
#     y_range = (min(nodes[:, 1]), max(nodes[:, 1]))
#     z_range = (min(nodes[:, 2]), max(nodes[:, 2]))
#     padding = 0.1 * max(y_range[1] - y_range[0], z_range[1] - z_range[0])
#     y_range = (y_range[0] - padding, y_range[1] + padding)
#     z_range = (z_range[0] - padding, z_range[1] + padding)
#     plot_yz_plane(ax_points, 0, y_range, z_range)
#     plot_yz_plane(ax_points, wall_distance, y_range, z_range)
#
#     # Plot start/finish directions
#     start_dir = 5 * padding * tangent_start
#     ax_points.quiver(
#         nodes[0,0], nodes[0,1], nodes[0,2],
#         start_dir[0], start_dir[1], start_dir[2],
#         color='#5faa70aa', arrow_length_ratio=0.1,
#     )
#
#     finish_dir = 5 * padding * tangent_finish
#     ax_points.quiver(
#         nodes[-1, 0], nodes[-1, 1], nodes[-1, 2],
#         finish_dir[0], finish_dir[1], finish_dir[2],
#         color='#5faa70aa', arrow_length_ratio=0.1,
#     )
#
#     # Plot CBS
#
#     plot_3d_cbs(
#         ax_points, nodes, dummy_indices, cbs_variables, axis, ls, color='coral', subsegments_n=SUBSEGMENTS_N,
#     )
#     plot_curvature_and_torsion(
#         ax_curvature_normalized_s, ax_torsion_normalized_s, ax_darbu_normalized_s, cbs_variables, axis, ls,
#         ADDITIONAL_DUMMIES_PER_SEGMENT, dummies, color='#ff5f70aa', subsegments_n=SUBSEGMENTS_N,
#     )
#
#     # ax_points.plot3D(real_points[:, 0], real_points[:, 1], real_points[:, 2], color='#008080aa')
#
#     # real_curvature_mag = [np.linalg.norm(k) for k in real_curvature]
#     # real_normalized_s = real_s / real_s[-1]
#
#     # ax_curvature1.plot(real_s, real_curvature_mag, color='#008080aa')
#     # ax_curvature2.plot(real_normalized_s, real_curvature_mag, color='#008080aa')
#
#     if DRAW_CURVATURE:
#         s, points, curvature, _ = get_draw_curvature_data(nodes, cbs_variables, axis, ls, SUBSEGMENTS_N, ss, DRAW_CURVATURE_N)
#         curvature_to_draw = curvature * DRAW_CURVATURE_SCALAR
#         ax_points.quiver(
#             points[:, 0], points[:, 1], points[:, 2],
#             curvature_to_draw[:, 0], curvature_to_draw[:, 1], curvature_to_draw[:, 2],
#             color='#ff5f70aa', arrow_length_ratio=0.1
#         )
#
#         # s *= real_length / cbs_length
#         # phis = np.array([curve_phi(s_) for s_ in s])
#         # real_points = np.array([curve_r(phi) for phi in phis])
#         # real_curvature = np.array([curve_k(phi) for phi in phis])
#         # real_curvature_to_draw = real_curvature * DRAW_CURVATURE_SCALAR
#         #
#         # ax_points.quiver(
#         #     real_points[:, 0], real_points[:, 1], real_points[:, 2],
#         #     real_curvature_to_draw[:, 0], real_curvature_to_draw[:, 1], real_curvature_to_draw[:, 2],
#         #     color='#008080aa', arrow_length_ratio=0.1
#         # )
#         #
#         # if SAVE_SIMILARITY_TABLE:
#         #     similarity = np.array([np.linalg.norm(np.cross(v1, v2)) for (v1, v2) in zip(curvature, real_curvature)])
#         #     similarity_table = np.stack([phis, similarity], axis=0)
#         #     np.savetxt("similarity_table.csv", similarity_table, fmt='%.5f', delimiter=',')
#
#     plt.show()


if __name__ == '__main__':
    # === Helix curve ===
    run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=1, segments_n=4))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=0.2, segments_n=6))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=1, segments_n=4))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=1, segments_n=6))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=5, segments_n=4))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=1, h=5, segments_n=6))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=0.2, h=1, segments_n=4))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_helix(r=0.2, h=1, segments_n=6))

    ## === Logarithmic curve ===
    # run_example_to_compare_cbs_with_real_curve(lambda: example_logarithmic(segments_n=4))

    ## === Pancake curve ===
    # run_example_to_compare_cbs_with_real_curve(lambda: example_pancake(a=1.0, b=1.0, segments_n=8))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_pancake(a=1.0, b=1.0, segments_n=12))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_pancake(a=1.0, b=1.0, segments_n=16))

    ## === Trefoil knot curve ===
    # run_example_to_compare_cbs_with_real_curve(lambda: example_knot(segments_n=8))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_knot(segments_n=12))
    # run_example_to_compare_cbs_with_real_curve(lambda: example_knot(segments_n=24))

    # === Walls example ===
    # # Example 1
    # run_example_to_compare_cbs_with_library_curve(lambda: example_curve_between_walls(
    #     finish_point=[0, 1, 2], start_dir=[1, 0, 0], finish_dir=[-1, 0, 0],
    #     dummy_points=[[1, 0.5, 1]]
    # ))

    # run_example_to_compare_cbs_with_library_curve(lambda: example_curve_between_walls(
    #     finish_point=[1, 1, 2], start_dir=[1, 0, 0], finish_dir=[-1, 0, 0],
    #     dummy_points=[[2, 0.5, 1]]
    # ))

    # # Example 2
    # run_example_to_compare_cbs_with_library_curve(lambda: example_curve_between_walls(
    #     finish_point=[3,1,1], start_dir=[1,0,2], finish_dir=[1,2,0],
    # ))

    # run_example_to_compare_cbs_with_library_curve(lambda: example_curve_between_walls(
    #     finish_point=[1,1,1], start_dir=[1,0,0], finish_dir=[1,0,0],
    # ))

    # run_example_to_compare_cbs_with_library_curve(lambda: example_curve_between_walls(
    #     finish_point=[1,-1,2], start_dir=[1,0,1], finish_dir=[0,-1,0],
    # ))


# Our curve L: 3.895384355949815; EoD: 2.893264; CVI: 0.333231
# Our curve L: 2.776377896062402; EoD: 1.555620; CVI: 0.554437

# Our curve L: 3.8755277263089845; EoD: 2.917757; CVI: 0.321359
# Our curve L: 2.7767757749404525; EoD: 1.562753; CVI: 0.573843