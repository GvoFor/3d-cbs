import numpy as np
import numpy.linalg as la
from numpy import sin, cos
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from backend.utils import rotate, get_signed_angle, normalize, project_and_normalize, \
    construct_block_diagonal_matrix, find_segment_i_and_local_l

UNKNOWNS_N_PER_EDGE = 8

# Linkage equations
LE = lambda s: np.array([
    [1, 0,  0, s,        0, -s**2 / 2, s**3 / 6,         0],
    [0, 1, -s, 0, s**2 / 2,         0,        0,  s**3 / 6],
    [0, 0,  1, 0,       -s,         0,        0, -s**2 / 2],
    [0, 0,  0, 1,        0,        -s, s**2 / 2,         0],
    [0, 0,  0, 0,        1,         0,        0,         s],
    [0, 0,  0, 0,        0,         1,       -s,         0],
    [0, 0,  0, 0,        0,         0,        1,         0],
    [0, 0,  0, 0,        0,         0,        0,         1],
])

# Conjugation equations for interpolation points
# pitch -- angle of rotation respect to b_i,
# roll  -- angle of rotation respect to t_i,
CE_I = lambda roll: np.array([
    [cos(roll), -sin(roll), 0, 0, 0, 0, 0, 0],
    [sin(roll),  cos(roll), 0, 0, 0, 0, 0, 0],

    [0, 0, cos(roll), -sin(roll), 0, 0, 0, 0],
    [0, 0, sin(roll),  cos(roll), 0, 0, 0, 0],

    [0, 0, 0, 0, cos(roll), -sin(roll), 0, 0],
    [0, 0, 0, 0, sin(roll),  cos(roll), 0, 0],

    [1, 0, 0, 0, 0, 0,            0,             0],
    [0, 1, 0, 0, 0, 0,            0,             0],
])

# Conjugation equations for dummy points
CE_D = lambda roll: np.array([
    [cos(roll), -sin(roll), 0, 0, 0, 0, 0, 0],
    [sin(roll),  cos(roll), 0, 0, 0, 0, 0, 0],

    [0, 0, cos(roll), -sin(roll), 0, 0, 0, 0],
    [0, 0, sin(roll),  cos(roll), 0, 0, 0, 0],

    [0, 0, 0, 0, cos(roll), -sin(roll), 0, 0],
    [0, 0, 0, 0, sin(roll),  cos(roll), 0, 0],

    [0, 0, 0, 0, 0, 0, cos(roll), -sin(roll)],
    [0, 0, 0, 0, 0, 0, sin(roll),  cos(roll)],
])

ZERO_BLOCK = np.zeros((UNKNOWNS_N_PER_EDGE, UNKNOWNS_N_PER_EDGE))
I_I = -np.eye(UNKNOWNS_N_PER_EDGE)
I_D = -np.eye(UNKNOWNS_N_PER_EDGE)
I_D[-2] = np.zeros((1, UNKNOWNS_N_PER_EDGE))
I_D[-1] = np.zeros((1, UNKNOWNS_N_PER_EDGE))

def _construct_local_axis(
        points: np.ndarray,
        finish_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    loop = finish_dir is None
    points_n = len(points)
    ts = [points[(i + 1) % points_n] - points[i] for i in range(points_n)]
    if not loop: ts[-1] = finish_dir
    ls = [la.norm(t) for t in ts]
    ts = [t / l for (t, l) in zip(ts, ls)]
    if not loop: ls.pop()
    bs = [la.cross(ts[i], ts[(i + 1) % points_n]) for i in range(points_n)]
    bs = [bs[i] / la.norm(bs[i]) if la.norm(bs[i]) > 0 else bs[i - 1] for i in range(len(bs))]
    for i in range(1, len(bs)):
        if bs[i].dot(bs[i - 1]) < 0:
            bs[i] = -bs[i]
    ns = [la.cross(bs[i], ts[i]) for i in range(points_n)]
    return np.array(list(zip(ts, ns, bs))), np.array(ls)

def _get_rolls_and_pitches(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    segments_n = len(axis)

    # these angles are always positive according to axis construction
    # pitches = np.array([
    #     _angle(axis[i][0], axis[(i+1)%segments_n][0])
    #     for i in range(segments_n)
    # ])
    pitches = np.array([
        get_signed_angle(axis[i][0], axis[(i + 1) % segments_n][0], axis[i][2])
        for i in range(segments_n)
    ])

    rolls = np.array([
        get_signed_angle(
            axis[i][1],
            rotate(axis[(i+1)%segments_n][1], axis[i][2], -pitches[i]),
            axis[i][0]
        ) for i in range(segments_n)
    ])

    return rolls, pitches

def _construct_lse(
    axis: np.ndarray,
    ls: np.ndarray,
    rolls: np.ndarray,
    pitches: np.ndarray,
    dummies: np.ndarray,
    start_tangent: np.ndarray = None,       # [x,y,z]
    finish_tangent: np.ndarray = None,      # [x,y,z]
    start_normal: np.ndarray = None,        # [x,y,z]
    start_momentum: np.ndarray = None,      # [  y,z]
    finish_normal: np.ndarray = None,       # [x,y,z]
    finish_momentum: np.ndarray = None,     # [  y,z]
    forced_dummies: tuple[int, int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    loop = any(x is None for x in (start_tangent, finish_tangent))

    segments_n = len(axis) if loop else len(axis) - 1

    main_diagonal = [
        LE(ls[i // 2]) if (i%2==0)
        else (I_I if dummies[i // 2 + 1] else I_D)
        for i in range(segments_n * 2 - 1)
    ]
    main_diagonal += [ZERO_BLOCK] # reserve space for edge conditions
    upper_diagonal = [
        (CE_D(rolls[i // 2]) if dummies[i // 2 + 1] else CE_I(rolls[i // 2]))
        if (i%2==1) else I_I
        for i in range(segments_n * 2 - 1)
    ]

    a = construct_block_diagonal_matrix(main_diagonal) + \
        construct_block_diagonal_matrix(upper_diagonal, [UNKNOWNS_N_PER_EDGE])
    b = np.zeros(a.shape[0])
    for i in range(segments_n - 1):
        b[UNKNOWNS_N_PER_EDGE*(2*i+1) + 3] = -pitches[i]

    if loop:
        a[-8:,-8:] = I_I if dummies[0] else I_D                          # TODO: dummies[0]  0 or -1 ?
        a[-8:, :8] = CE_D(rolls[-1]) if dummies[0] else CE_I(rolls[-1])
        b[-5] = -pitches[-1]
    else:
        start_tangent, finish_tangent = normalize(start_tangent), normalize(finish_tangent)

        a[-8,0], a[-7,1], a[-6,-8], a[-5,-7] = 1, 1, 1, 1 # Zero displacement equations

        a[-4, 2], b[-4] = 1, get_signed_angle(axis[0][0], project_and_normalize(start_tangent, axis[0][1]), axis[0][1])
        a[-3, 3], b[-3] = 1, get_signed_angle(axis[0][0], project_and_normalize(start_tangent, axis[0][2]), axis[0][2])
        a[-2,-6], b[-2] = 1, get_signed_angle(axis[-2][0], project_and_normalize(finish_tangent, axis[-2][1]), axis[-2][1])
        a[-1,-5], b[-1] = 1, get_signed_angle(axis[-2][0], project_and_normalize(finish_tangent, axis[-2][2]), axis[-2][2])

        is_hermit_2 = not any(x is None for x in (start_normal, start_momentum, finish_normal, finish_momentum, forced_dummies))
        if is_hermit_2:
            fd1, fd2 = forced_dummies
            if not dummies[fd1] or not dummies[fd2]:
                print("WARNING: forced dummies not available! Momentum constrains are not applied.")
            else:
                start_normal, finish_normal = normalize(start_normal), normalize(finish_normal)

                start_binormal = start_tangent.dot(start_normal)
                start_momentum = start_momentum[0] * start_normal + start_momentum[1] * start_binormal
                i = fd1 // 2 * UNKNOWNS_N_PER_EDGE * 2 + (UNKNOWNS_N_PER_EDGE - 2)
                a[i,  4], b[i  ] = 1, start_momentum.dot(axis[0][1])
                a[i+1,5], b[i+1] = 1, start_momentum.dot(axis[0][2])

                finish_binormal = finish_tangent.dot(finish_normal)
                finish_momentum = finish_momentum[0] * finish_normal + finish_momentum[1] * finish_binormal
                i = fd2 // 2 * UNKNOWNS_N_PER_EDGE * 2 + (UNKNOWNS_N_PER_EDGE - 2)
                a[i,  -4], b[i  ] = 1, finish_momentum.dot(axis[0][1])
                a[i+1,-3], b[i+1] = 1, finish_momentum.dot(axis[0][2])

    return a, b

def _solve_lse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return spsolve(csr_matrix(a), b)

def _save_lse(a: np.ndarray, b: np.ndarray, filename: str = 'lse.csv'):
    np.savetxt(filename, np.column_stack([a, b]), fmt='%.3f', delimiter=',')

def _save_cbs_variables(cbs_variables: np.ndarray, filename: str = 'cbs.csv'):
    np.savetxt(filename, cbs_variables.reshape((-1, UNKNOWNS_N_PER_EDGE)), fmt='%.3f', delimiter=',')

def construct_cbs(
    points: np.ndarray,
    dummies: np.ndarray = None,
    start_tangent: np.ndarray = None,
    finish_tangent: np.ndarray = None,
    start_normal: np.ndarray = None,
    start_momentum: np.ndarray = None,
    finish_normal: np.ndarray = None,
    finish_momentum: np.ndarray = None,
    forced_dummies: tuple[int, int] = None,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dummies is None:
        dummies = np.zeros(len(points))
    axis, ls = _construct_local_axis(points, finish_tangent)
    rolls, pitches = _get_rolls_and_pitches(axis)
    a, b = _construct_lse(axis, ls, rolls, pitches, dummies, start_tangent, finish_tangent, start_normal, start_momentum, finish_normal, finish_momentum, forced_dummies)
    if debug: _save_lse(a, b)
    cbs_variables = _solve_lse(a, b)
    if debug: _save_cbs_variables(cbs_variables)
    return cbs_variables, axis, ls

def get_cbs_variables_at_point(
        cbs_variables: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
        segment_i: int | None = None,
        subsegment_i: int | None = None,
        l: float | None = None,
) -> tuple[int, float, np.ndarray]:
    # relationships between (segment_i,subsegment_i,l): either (_,_,None), or (_,None,_), or (None,None,_) !

    if segment_i is None:
        segment_i, l = find_segment_i_and_local_l(ls, l)

    if l is None:
        if subsegment_i == 0:
            return segment_i, 0, cbs_variables[16 * segment_i: 16 * segment_i + 8]

        if subsegment_i == subsegments_n:
            return segment_i, ls[segment_i], cbs_variables[16 * segment_i + 8: 16 * segment_i + 16]

        l = subsegment_i * ls[segment_i] / subsegments_n

    return segment_i, l, np.array(LE(l) @ cbs_variables[16 * segment_i: 16 * segment_i + 8]).ravel()

def get_cbs_velocity_at_point(variables: np.ndarray) -> np.ndarray:
    wn, wb, an, ab, mn, mb, _, _ = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        1 - ab * sab + wn * cab * mb + an * san + wb * can * mn,
        ab * cab + wn * sab * mb,
        -an * can + wb * san * mn,
    ])

    # an, ab = variables[2], variables[3]
    # return np.array([1, ab, -an])

def get_cbs_acceleration_at_point(variables: np.ndarray) -> np.ndarray:
    wn, wb, an, ab, mn, mb, qn, qb = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        mb * sab + 2 * ab * cab * mb + wn * sab * mb * mb - wn * cab * qn \
        - mn * san - 2 * an * can * mn + wb * san * mn * mn + wb * can * qb,

        -mb * cab + 2 * ab * sab * mb - wn * cab * mb * mb - wn * sab * qn,

        mn * can - 2 * an * san * mn - wb * can * mn * mn + wb * san * qb,
    ])

    # mn, mb = variables[4], variables[5]
    # return np.array([0, -mb, mn])

def get_cbs_acceleration_deriv_at_point(variables: np.ndarray) -> np.ndarray:
    wn, wb, an, ab, mn, mb, qn, qb = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        -qn*sab - 3*cab*mb**2 + 3*ab*sab*mb**2 - 3*ab*cab*qn - wn*cab*mb**3 - 3*wn*sab*mb*qn \
        -qb*san + 3*can*mn**2 - 3*an*san*mn**2 - 3*an*can*qb - wb*can*mn**3 + 3*wb*san*mn*qb,

        qn*cab - 3*sab*mb**2 - 3*ab*cab*mb**2 - 3*ab*sab*qn + 3*wn*cab*mb*qn - wn*sab*mb**3,

        qb*can + 3*san*mn**2 + 3*an*can*mn**2 - 3*an*san*qb - 3*wb*can*mn*qb - wb*san*mn**3,
    ])

    # qn, qb = variables[6], variables[7]
    # return np.array([0, qn, qb])

def get_cbs_segments_n(cbs_variables: np.ndarray) -> int:
    return len(cbs_variables) // 16