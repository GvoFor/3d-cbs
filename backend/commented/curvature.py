"""
Модуль для обчислення диференціально-геометричних та фізичних характеристик КБС.

Реалізує алгоритми знаходження кривизни, скруту (кручення), згинальних моментів
та перерізуючих сил у будь-якій точці просторового сплайна. В основі розрахунків
лежать класичні формули Френе-Серре для просторових кривих.
"""

import numpy as np

from backend.length import get_cbs_l
from backend.core import get_cbs_segments_n, get_cbs_variables_at_point, get_cbs_velocity_at_point, \
    get_cbs_acceleration_at_point, get_cbs_acceleration_deriv_at_point
from backend.utils import vec_normalized_sum


def get_cbs_vectorial_curvature_and_torsion_at_point(
        cbs_variables: np.ndarray,
        axis: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
        segment_i: int | None = None,
        subsegment_i: int | None = None,
        l: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Обчислення векторів кривизни та скруту в заданій точці КБС із
    їх подальшою проєкцією на осі локального базису сегмента.

    Args:
        cbs_variables (np.ndarray): Глобальний вектор змінних стану.
        axis (np.ndarray): Масив локальних базисів.
        ls (np.ndarray): Довжини сегментів.
        subsegments_n (int): Кількість підсегментів.
        segment_i (int | None): Індекс сегмента.
        subsegment_i (int | None): Індекс підсегмента.
        l (float | None): Локальна координата.

    Returns:
        tuple[np.ndarray, np.ndarray]: Вектори (кривизна, скрут) у проєкціях на локальні осі.
    """
    # Крок 1. Отримання параметрів стану в заданій точці
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    # Крок 2. Обчислення векторів 1-ї (швидкість), 2-ї (прискорення) та 3-ї похідних
    vel = get_cbs_velocity_at_point(variables)
    acc = get_cbs_acceleration_at_point(variables)
    acc_deriv = get_cbs_acceleration_deriv_at_point(variables)

    # Крок 3. Розрахунок скалярного скруту (кручення) просторової кривої.
    # Формула: Torsion = (vel x acc) * acc_deriv / |vel x acc|^2
    vel_x_acc = np.cross(vel, acc)
    torsion = np.dot(vel_x_acc, acc_deriv) / np.dot(vel_x_acc, vel_x_acc)

    # Модуль вектора швидкості (норма)
    v = np.linalg.norm(vel)

    # Крок 4. Розрахунок вектора кривизни (k).
    # Формула базується на виділенні нормальної складової прискорення.
    # k = (a * v^2 - v * (v dot a)) / v^4
    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4
    curvature = np.linalg.norm(k)

    # Крок 5. Побудова ортонормованого супровідного тригранника Френе
    tangent_vec = vel / v  # Дотичний вектор (t)
    normal_vec = k / curvature  # Вектор головної нормалі (n)
    binormal_vec = np.cross(tangent_vec, normal_vec)  # Вектор бінормалі (b)

    # Крок 6. Проєкція отриманих векторів на локальний базис балки
    basis = axis[segment_i]

    # Примітка до реалізації: тимчасово виконано перестановку нормалі та бінормалі
    # для узгодження з системою координат візуалізатора.
    # Теоретично: вектор кривизни (K) діє вздовж осі b, а скрут (T) - вздовж n.
    return (
        np.dot(curvature * normal_vec, basis),
        np.dot(torsion * binormal_vec, basis),
    )


def get_cbs_vectorial_curvature_and_torsion(
        cbs_variables: np.ndarray,
        axis: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Генерація масивів векторної кривизни та скруту для всього сплайна.
    Використовується для побудови просторових 3D-епюр.
    """
    curvature_and_torsion = [
        get_cbs_vectorial_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_torsion.append(
                get_cbs_vectorial_curvature_and_torsion_at_point(cbs_variables, axis, ls, subsegments_n, i, j))

    # Розпакування списку кортежів на два окремі масиви NumPy
    return (
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )


def get_cbs_curvature_and_torsion_at_point(
        cbs_variables: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
        segment_i: int | None = None,
        subsegment_i: int | None = None,
        l: float | None = None
) -> tuple[np.float16, np.float16]:
    """
    Обчислення абсолютних (скалярних) значень кривизни та скруту.
    Використовується для порівняльного аналізу з аналітичними еталонами.
    """
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    vel = get_cbs_velocity_at_point(variables)
    acc = get_cbs_acceleration_at_point(variables)
    acc_deriv = get_cbs_acceleration_deriv_at_point(variables)

    # Змішаний добуток для знаходження абсолютного скруту
    vel_x_acc = np.cross(vel, acc)
    torsion = np.abs(np.dot(vel_x_acc, acc_deriv) / np.dot(vel_x_acc, vel_x_acc))

    v = np.linalg.norm(vel)

    # Знаходження модуля вектора кривизни
    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4
    curvature = np.linalg.norm(k)

    return curvature, torsion


def get_cbs_curvature_and_torsion(
        cbs_variables: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ Генерація масивів скалярної кривизни та скруту вздовж осі сплайна. """
    curvature_and_torsion = [get_cbs_curvature_and_torsion_at_point(cbs_variables, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_torsion.append(get_cbs_curvature_and_torsion_at_point(cbs_variables, ls, subsegments_n, i, j))
    return (
        np.array([K for (K, _) in curvature_and_torsion]),
        np.array([T for (_, T) in curvature_and_torsion]),
    )


def get_cbs_curvature_and_velocity_at_point(
        cbs_variables: np.ndarray,
        axis: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
        segment_i: int | None = None,
        subsegment_i: int | None = None,
        l: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Допоміжна функція для отримання локальних векторів кривизни та швидкості.
    Використовується як проміжний етап у чисельному диференціюванні скруту.
    """
    segment_i, l, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    vel = get_cbs_velocity_at_point(variables)
    acc = get_cbs_acceleration_at_point(variables)

    v = np.linalg.norm(vel)
    k = (acc * v ** 2 - vel * vel.dot(acc)) / v ** 4
    basis = axis[segment_i]

    return np.dot(k, basis), np.dot(vel, basis)


def get_cbs_curvature_and_numeric_torsion(
        cbs_variables: np.ndarray,
        axis: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Чисельне обчислення скруту кривої на основі похідної нормалі по дузі.

    Альтернативний метод до аналітичного розрахунку через 3-тю похідну.
    Використовує апроксимацію кінцевими різницями для знаходження зміни
    вектора головної нормалі (dn) відносно диференціалу дуги (ds).

    Returns:
        tuple[np.ndarray, np.ndarray]: Скалярна кривизна та чисельно розрахований скрут.
    """
    # Крок 1. Отримання векторів по всіх точках
    curvature_and_velocity = [get_cbs_curvature_and_velocity_at_point(cbs_variables, axis, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            curvature_and_velocity.append(
                get_cbs_curvature_and_velocity_at_point(cbs_variables, axis, ls, subsegments_n, i, j))

    curvature = np.array([k for (k, _) in curvature_and_velocity])
    vel = np.array([vel for (_, vel) in curvature_and_velocity])

    # Крок 2. Нормалізація векторів
    k = np.array([np.linalg.norm(k) for k in curvature])
    v = np.array([np.linalg.norm(v) for v in vel])

    # n - одиничний вектор нормалі, tau - одиничний вектор дотичної
    n = curvature / k.reshape(-1, 1)
    tau = vel / v.reshape(-1, 1)

    # Крок 3. Розрахунок диференціала дуги ds (швидкість * зміна параметра)
    l = get_cbs_l(cbs_variables, ls, subsegments_n)
    ds = (np.diff(l) * (np.lib.stride_tricks.sliding_window_view(v, 2).mean(axis=-1)))

    # Крок 4. Чисельне диференціювання нормалі: dn/ds
    dn = np.diff(n, axis=0) / ds.reshape(-1, 1)

    # Інтерполяція ортів n та tau на середини інтервалів для узгодження розмірностей
    n = np.array([vec_normalized_sum(n[i], n[i + 1]) for i in range(len(n) - 1)])
    tau = np.array([vec_normalized_sum(tau[i], tau[i + 1]) for i in range(len(tau) - 1)])

    # Крок 5. Обчислення скруту за формулою: t = | -(tau x dn) dot n |
    # Використовується тензорна нотація Ейнштейна для масового векторного розрахунку
    t = np.einsum('ij,ij->i', -np.cross(tau, dn), n)
    t = np.append(t, t[-1])  # Дублювання останнього значення для збереження довжини масиву
    t = np.abs(t)

    return k, t


def get_cbs_momentum_and_force_at_point(
        cbs_variables: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
        segment_i: int | None = None,
        subsegment_i: int | None = None,
        l: float | None = None
) -> tuple[np.float16, np.float16]:
    """
    Обчислення внутрішніх силових факторів балки: згинального моменту та перерізуючої сили.

    Ці параметри є фізичними аналогами геометричної кривизни та CVI-сили (варіації кривизни).
    Саме їх збіг із геометричними характеристиками (розрахованими вище) підтверджує
    фізичну адекватність та точність математичної моделі КБС.

    Args:
        ... [стандартні аргументи позиціонування на сегменті]

    Returns:
        tuple[np.float16, np.float16]: Значення моменту (Momentum) та сили (Force).
    """
    _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l)

    # Вилучення силових компонент з вектора невідомих:
    # mn, mb - моменти відносно осей n та b
    # qn, qb - перерізуючі сили вздовж осей n та b
    _, _, _, _, mn, mb, qn, qb = variables

    # Повний згинальний момент (векторна сума ортогональних компонент)
    momentum = (mn ** 2 + mb ** 2) ** 0.5

    # Повна перерізуюча сила
    force = (qn ** 2 + qb ** 2) ** 0.5

    return momentum, force


def get_cbs_momentum_and_force(
        cbs_variables: np.ndarray,
        ls: np.ndarray,
        subsegments_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Генерація 1D масивів розподілу згинальних моментів та перерізуючих сил
    вздовж усієї довжини просторового сплайна.
    Використовується для побудови графіків 2D-епюр.
    """
    momentum_and_force = [get_cbs_momentum_and_force_at_point(cbs_variables, ls, subsegments_n, 0, 0)]
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            momentum_and_force.append(get_cbs_momentum_and_force_at_point(cbs_variables, ls, subsegments_n, i, j))

    return (
        np.array([m for (m, _) in momentum_and_force]),
        np.array([q for (_, q) in momentum_and_force]),
    )