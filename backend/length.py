import numpy as np

from backend.core import get_cbs_variables_at_point, get_cbs_velocity_at_point, get_cbs_segments_n
from backend.utils import find_segment_i_and_local_l

# def get_cbs_l(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int) -> np.ndarray:
#     l = [0]
#     for i in range(get_cbs_segments_n(cbs_variables)):
#         ds = ls[i] / subsegments_n
#         for j in range(0, subsegments_n):
#             l.append(l[-1] + ds)
#     return np.array(l)

def get_cbs_s(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int) -> np.ndarray:
    ss = [0]
    for i in range(get_cbs_segments_n(cbs_variables)):
        dl = ls[i] / subsegments_n
        for j in range(subsegments_n):
            _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, i, l=(0.5 + j) * dl)
            velocity = get_cbs_velocity_at_point(variables)
            ss.append(ss[-1] + dl * np.linalg.norm(velocity))
    return np.array(ss)

def get_cbs_s_at_point(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int, ss: np.ndarray, l: float) -> float:
    segment_i, l = find_segment_i_and_local_l(ls, l)
    subsegments_ls = np.repeat(ls[segment_i] / subsegments_n, subsegments_n)
    subsegment_i, dl = find_segment_i_and_local_l(subsegments_ls, l)

    s_i = segment_i * subsegments_n + subsegment_i
    s = ss[s_i]
    if l > 0:
        _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, l=(l - dl/2))
        velocity = get_cbs_velocity_at_point(variables)
        s += dl * np.linalg.norm(velocity)
    return s