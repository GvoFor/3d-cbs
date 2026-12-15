import numpy as np


def format_csv_value(value):
    if not isinstance(value, (float, np.floating)):
        return value
    formatted = f'{value:.6f}'
    if np.isfinite(value) and 0 < abs(value) < 0.0001:
        return f'{value:.6e}'
    return formatted

# Rotates point p by angle phi around unit vector v
def rotate(p: np.ndarray, v: np.ndarray, phi: float) -> np.ndarray:
    c, s, x, y, z = np.cos(phi), np.sin(phi), v[0], v[1], v[2]
    xy, xz, yz = x*y, x*z, y*z
    x2, y2, z2 = x*x, y*y, z*z

    m = np.array([
        [c + (1-c) * x2, (1-c) * xy - s * z, (1-c) * xz + s * y],
        [(1-c) * xy + s * z, c + (1-c) * y2, (1-c) * yz - s * x],
        [(1-c) * xz - s * y, (1-c) * yz + s * x, c + (1-c) * z2],
    ])

    return np.array(m @ p).ravel()

def get_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    return np.acos(np.clip(np.dot(v1, v2), -1.0, 1.0))

def get_signed_angle(v1: np.ndarray, v2: np.ndarray, normal: np.ndarray) -> float:
    sin_ = np.cross(v1, v2).dot(normal)
    angle = get_angle(v1, v2)
    return angle if sin_ >= 0 else -angle

def project(p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return p - p.dot(normal) * normal

def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)

def project_and_normalize(p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return normalize(project(p, normal))

def construct_block_diagonal_matrix(blocks: list[np.ndarray], additional_dims: list[int] = None) -> np.ndarray:
    blocks_n = len(blocks)
    dims = [b.shape[0] for b in blocks]
    cols_before = [sum(dims[:i]) for i in range(blocks_n)]
    cols_after = [sum(dims[i+1:]) for i in range(blocks_n)]

    first_row = [blocks[0], np.zeros((dims[0], cols_after[0]))]
    last_row = [np.zeros((dims[-1], cols_before[-1])), blocks[-1]]
    middle_rows = [[np.zeros((dims[i], cols_before[i])), blocks[i], np.zeros((dims[i], cols_after[i]))] for i in range(1, blocks_n - 1)]

    block = np.block([
        first_row,
        *middle_rows,
        last_row,
    ]) if blocks_n > 1 else blocks[0]

    if additional_dims is None:
        return block

    n = sum(dims)
    m = sum(additional_dims)

    return np.block([
        [np.zeros((n, m)), block           ],
        [np.zeros((m, m)), np.zeros((m, n))],
    ])

def find_segment_i_and_local_l(ls: np.ndarray, l: float) -> tuple[int, float]:
    segments_n = len(ls)
    segment_i = 0
    while segment_i + 1 < segments_n and ls[segment_i] < l:
        l -= ls[segment_i]
        segment_i += 1
    l = min(l, ls[segment_i]) # clamp
    return segment_i, l

def vec_normalized_sum(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    v = v1 + v2
    return v / np.linalg.norm(v)
