"""
Модуль допоміжних математичних та алгоритмічних функцій.

Містить інструменти для просторової векторної алгебри (повороти, проєкції,
обчислення кутів), а також специфічні функції для роботи з глобальними
координатами на сплайні та побудови блочно-діагональних матриць СЛАР.
"""

import numpy as np


def rotate(p: np.ndarray, v: np.ndarray, phi: float) -> np.ndarray:
    """
    Поворот вектора навколо довільної осі у тривимірному просторі.

    Функція реалізує поворот вектора `p` на кут `phi` відносно осі, що задана
    одиничним вектором `v`. Використовується матриця повороту, еквівалентна
    формулі Родрігеса.

    Args:
        p (np.ndarray): Вихідний вектор, який потрібно повернути.
        v (np.ndarray): Одиничний вектор осі обертання.
        phi (float): Кут повороту в радіанах (проти годинникової стрілки,
                     якщо дивитися з кінця вектора осі).

    Returns:
        np.ndarray: Новий вектор після повороту.
    """
    c, s, x, y, z = np.cos(phi), np.sin(phi), v[0], v[1], v[2]
    xy, xz, yz = x * y, x * z, y * z
    x2, y2, z2 = x * x, y * y, z * z

    # Формування матриці повороту навколо довільної осі
    m = np.array([
        [c + (1 - c) * x2, (1 - c) * xy - s * z, (1 - c) * xz + s * y],
        [(1 - c) * xy + s * z, c + (1 - c) * y2, (1 - c) * yz - s * x],
        [(1 - c) * xz - s * y, (1 - c) * yz + s * x, c + (1 - c) * z2],
    ])

    return np.array(m @ p).ravel()


def get_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Обчислення абсолютного кута між двома векторами.

    Використовує скалярний добуток. Значення обмежується діапазоном [-1, 1]
    (np.clip) для уникнення помилок ділення через похибки заокруглення (NaN).

    Args:
        v1, v2 (np.ndarray): Вхідні одиничні вектори.

    Returns:
        float: Кут між векторами у радіанах [0, pi].
    """
    return np.acos(np.clip(np.dot(v1, v2), -1.0, 1.0))


def get_signed_angle(v1: np.ndarray, v2: np.ndarray, normal: np.ndarray) -> float:
    """
    Обчислення орієнтованого (знакового) кута між двома векторами
    на площині, заданій вектором нормалі.

    Знак кута визначається за допомогою мішаного добутку (правило правої руки).
    Це критично важливо для визначення напрямку згину та скруту балки.

    Args:
        v1, v2 (np.ndarray): Вхідні одиничні вектори.
        normal (np.ndarray): Вектор нормалі, що задає орієнтацію площини.

    Returns:
        float: Кут у радіанах зі знаком [-pi, pi].
    """
    # Скалярний добуток нормалі та векторного добутку v1 x v2
    sin_ = np.cross(v1, v2).dot(normal)
    angle = get_angle(v1, v2)
    return angle if sin_ >= 0 else -angle


def project(p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """
    Ортогональна проєкція вектора на площину.

    Args:
        p (np.ndarray): Вектор, що проєктується.
        normal (np.ndarray): Одиничний вектор нормалі до площини.

    Returns:
        np.ndarray: Спроєктований вектор.
    """
    return p - p.dot(normal) * normal


def normalize(v: np.ndarray) -> np.ndarray:
    """ Нормалізація вектора (приведення до одиничної довжини). """
    return v / np.linalg.norm(v)


def project_and_normalize(p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """ Комбінована операція: проєкція вектора на площину з подальшою нормалізацією. """
    return normalize(project(p, normal))


def construct_block_diagonal_matrix(blocks: list[np.ndarray], additional_dims: list[int] = None) -> np.ndarray:
    """
    Побудова глобальної розрідженої (блочно-діагональної) матриці
    з набору локальних матричних блоків.

    Використовується для формування глобальної матриці СЛАР з локальних
    матриць зв'язку та спряження. Забезпечує правильне зміщення блоків
    для зв'язування суміжних сегментів сплайна.

    Args:
        blocks (list[np.ndarray]): Список локальних матриць (блоків).
        additional_dims (list[int]): Список розмірностей додаткових блоків
                                     (наприклад, для граничних умов).

    Returns:
        np.ndarray: Глобальна матриця коефіцієнтів системи.
    """
    blocks_n = len(blocks)
    dims = [b.shape[0] for b in blocks]

    # Розрахунок кількості нульових стовпців до і після кожного блоку
    cols_before = [sum(dims[:i]) for i in range(blocks_n)]
    cols_after = [sum(dims[i + 1:]) for i in range(blocks_n)]

    # Формування рядків матриці з урахуванням зміщень
    first_row = [blocks[0], np.zeros((dims[0], cols_after[0]))]
    last_row = [np.zeros((dims[-1], cols_before[-1])), blocks[-1]]
    middle_rows = [[np.zeros((dims[i], cols_before[i])), blocks[i], np.zeros((dims[i], cols_after[i]))] for i in
                   range(1, blocks_n - 1)]

    # Збірка основної блочної матриці
    block = np.block([
        first_row,
        *middle_rows,
        last_row,
    ]) if blocks_n > 1 else blocks[0]

    if additional_dims is None:
        return block

    # Додавання нульових підматриць для розширення системи (наприклад, для зсуву індексів)
    n = sum(dims)
    m = sum(additional_dims)

    return np.block([
        [np.zeros((n, m)), block],
        [np.zeros((m, m)), np.zeros((m, n))],
    ])


def find_segment_i_and_local_l(ls: np.ndarray, l: float) -> tuple[int, float]:
    """
    Перехід від глобальної координати вздовж усього полілайна до
    локальної координати всередині конкретного сегмента.

    Args:
        ls (np.ndarray): Масив довжин усіх сегментів (хорд).
        l (float): Глобальна координата (відстань від початку першого сегмента).

    Returns:
        tuple[int, float]:
            - segment_i: Індекс знайденого сегмента.
            - l: Залишок відстані (локальна координата) всередині цього сегмента.
    """
    segments_n = len(ls)
    segment_i = 0

    # Послідовне віднімання довжин сегментів, поки не знайдемо потрібний
    while segment_i + 1 < segments_n and ls[segment_i] < l:
        l -= ls[segment_i]
        segment_i += 1

    # Обмеження локальної координати довжиною поточного сегмента (захист від похибок)
    l = min(l, ls[segment_i])
    return segment_i, l


def vec_normalized_sum(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Обчислення нормалізованої суми двох векторів.
    Часто використовується для знаходження бісектриси кута між векторами
    або усереднення нормалей у суміжних вузлах.
    """
    v = v1 + v2
    return v / np.linalg.norm(v)