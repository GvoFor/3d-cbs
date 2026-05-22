"""
Модуль математичного ядра для моделювання 3D Коротаційних Балкових Сплайнів (КБС).

Цей модуль містить функції для розрахунку локальних базисів, формування та розв'язання
глобальної системи лінійних алгебраїчних рівнянь (СЛАР), а також обчислення
кінематичних характеристик (швидкість, прискорення) у будь-якій точці сплайна.
"""

import numpy as np
import numpy.linalg as la
from numpy import sin, cos
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from backend.utils import rotate, get_signed_angle, normalize, project_and_normalize, \
    construct_block_diagonal_matrix, find_segment_i_and_local_l

# Кількість невідомих параметрів на один край сегмента балки:
# [w_n, w_b, alpha_n, alpha_b, M_n, M_b, Q_n, Q_b],
# де w - переміщення, alpha - кути повороту, M - згинальні моменти, Q - перерізуючі сили.
UNKNOWNS_N_PER_EDGE = 8

# Матриця рівнянь зв'язку (Linkage equations) для сегмента балки.
# Зв'язує параметри стану на початку сегмента з параметрами на його кінці
# залежно від довжини сегмента s.
LE = lambda s: np.array([
    [1, 0, 0, s, 0, -s ** 2 / 2, s ** 3 / 6, 0],
    [0, 1, -s, 0, s ** 2 / 2, 0, 0, s ** 3 / 6],
    [0, 0, 1, 0, -s, 0, 0, -s ** 2 / 2],
    [0, 0, 0, 1, 0, -s, s ** 2 / 2, 0],
    [0, 0, 0, 0, 1, 0, 0, s],
    [0, 0, 0, 0, 0, 1, -s, 0],
    [0, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 1],
])

# Матриці рівнянь спряження (Conjugation equations) для вузлів інтерполяції.
# Здійснюють перехід між локальними системами координат сусідніх сегментів
# через обертання навколо дотичної (t_i) на кут roll.
CE_I = lambda roll: np.array([
    [cos(roll), -sin(roll), 0, 0, 0, 0, 0, 0],
    [sin(roll), cos(roll), 0, 0, 0, 0, 0, 0],

    [0, 0, cos(roll), -sin(roll), 0, 0, 0, 0],
    [0, 0, sin(roll), cos(roll), 0, 0, 0, 0],

    [0, 0, 0, 0, cos(roll), -sin(roll), 0, 0],
    [0, 0, 0, 0, sin(roll), cos(roll), 0, 0],

    [1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
])

# Матриці рівнянь спряження для даммі-точок (додаткових точок розбиття).
# Відрізняються від CE_I тим, що забезпечують безперервність перерізуючих сил Q,
# оскільки в даммі-точках відсутні зосереджені сили від опор.
CE_D = lambda roll: np.array([
    [cos(roll), -sin(roll), 0, 0, 0, 0, 0, 0],
    [sin(roll), cos(roll), 0, 0, 0, 0, 0, 0],

    [0, 0, cos(roll), -sin(roll), 0, 0, 0, 0],
    [0, 0, sin(roll), cos(roll), 0, 0, 0, 0],

    [0, 0, 0, 0, cos(roll), -sin(roll), 0, 0],
    [0, 0, 0, 0, sin(roll), cos(roll), 0, 0],

    [0, 0, 0, 0, 0, 0, cos(roll), -sin(roll)],
    [0, 0, 0, 0, 0, 0, sin(roll), cos(roll)],
])

# Допоміжні блоки для побудови розрідженої глобальної матриці СЛАР
ZERO_BLOCK = np.zeros((UNKNOWNS_N_PER_EDGE, UNKNOWNS_N_PER_EDGE))
I_I = -np.eye(UNKNOWNS_N_PER_EDGE)
I_D = -np.eye(UNKNOWNS_N_PER_EDGE)

# Для даммі-точок обнуляємо останні два рядки (сили Q_n, Q_b),
# щоб вони розраховувалися з умов рівноваги, а не як зовнішні реакції
I_D[-2] = np.zeros((1, UNKNOWNS_N_PER_EDGE))
I_D[-1] = np.zeros((1, UNKNOWNS_N_PER_EDGE))


def _construct_local_axis(
        points: np.ndarray,
        finish_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Побудова локальних базисів (векторів t, n, b) для кожного сегмента полілайна.

    Args:
        points (np.ndarray): Масив координат точок заміру (вузлів).
        finish_dir (np.ndarray | None): Вектор напрямку в кінцевій точці для
            відкритої кривої. Якщо None, крива вважається замкненою.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - axis: Тривимірний масив локальних базисів [t_i, n_i, b_i] для кожного вузла.
            - ls: Масив довжин хорд (сегментів) між вузлами.
    """
    loop = finish_dir is None
    points_n = len(points)

    # Крок 1. Розрахунок векторів дотичних (t) та довжин хорд (l)
    ts = [points[(i + 1) % points_n] - points[i] for i in range(points_n)]
    if not loop: ts[-1] = finish_dir
    ls = [la.norm(t) for t in ts]
    ts = [t / l for (t, l) in zip(ts, ls)]
    if not loop: ls.pop()

    # Крок 2. Розрахунок векторів бінормалей (b) через векторний добуток сусідніх дотичних
    bs = [la.cross(ts[i], ts[(i + 1) % points_n]) for i in range(points_n)]
    bs = [bs[i] / la.norm(bs[i]) if la.norm(bs[i]) > 0 else bs[i - 1] for i in range(len(bs))]

    # Забезпечення співнаправленості бінормалей для уникнення різких перекручувань базису
    for i in range(1, len(bs)):
        if bs[i].dot(bs[i - 1]) < 0:
            bs[i] = -bs[i]

    # Крок 3. Розрахунок векторів головних нормалей (n)
    ns = [la.cross(bs[i], ts[i]) for i in range(points_n)]

    return np.array(list(zip(ts, ns, bs))), np.array(ls)


def _get_rolls_and_pitches(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Обчислення кутів неузгодженості між суміжними локальними базисами.

    Args:
        axis (np.ndarray): Масив локальних базисів.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - rolls: Масив кутів скручування (поворот навколо осі t).
            - pitches: Масив кутів згину (поворот навколо осі b).
    """
    segments_n = len(axis)

    # Розрахунок кутів pitch (кути згину).
    # Вектори завжди додатні завдяки способу побудови базису
    pitches = np.array([
        get_signed_angle(axis[i][0], axis[(i + 1) % segments_n][0], axis[i][2])
        for i in range(segments_n)
    ])

    # Розрахунок кутів roll (кути скручування) з урахуванням попереднього згину
    rolls = np.array([
        get_signed_angle(
            axis[i][1],
            rotate(axis[(i + 1) % segments_n][1], axis[i][2], -pitches[i]),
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
        start_tangent: np.ndarray = None,
        finish_tangent: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Формування глобальної системи лінійних алгебраїчних рівнянь (СЛАР) для КБС.

    Алгоритм будує блочно-діагональну матрицю жорсткості та вектор правих частин,
    використовуючи рівняння зв'язку (для сегментів) та рівняння спряження (для вузлів).

    Args:
        axis (np.ndarray): Локальні базиси.
        ls (np.ndarray): Довжини сегментів.
        rolls (np.ndarray): Кути скручування.
        pitches (np.ndarray): Кути згину.
        dummies (np.ndarray): Масив-маркер (1 - точка заміру, 0 - даммі-точка).
        start_tangent (np.ndarray): Початковий граничний вектор (для відкритої кривої).
        finish_tangent (np.ndarray): Кінцевий граничний вектор (для відкритої кривої).

    Returns:
        tuple[np.ndarray, np.ndarray]: Матриця системи A та вектор правих частин b.
    """
    loop = any(x is None for x in (start_tangent, finish_tangent))
    segments_n = len(axis) if loop else len(axis) - 1

    # Крок 1. Формування головної діагоналі блочної матриці (рівняння зв'язку)
    main_diagonal = [
        LE(ls[i // 2]) if (i % 2 == 0)
        else (I_I if dummies[i // 2 + 1] else I_D)
        for i in range(segments_n * 2 - 1)
    ]
    main_diagonal += [ZERO_BLOCK]  # Резервування місця для граничних умов

    # Крок 2. Формування верхньої наддіагоналі (рівняння спряження)
    upper_diagonal = [
        (CE_D(rolls[i // 2]) if dummies[i // 2 + 1] else CE_I(rolls[i // 2]))
        if (i % 2 == 1) else I_I
        for i in range(segments_n * 2 - 1)
    ]

    # Збірка розрідженої матриці зі зміщенням
    a = construct_block_diagonal_matrix(main_diagonal) + \
        construct_block_diagonal_matrix(upper_diagonal, [UNKNOWNS_N_PER_EDGE])

    # Крок 3. Формування вектора правих частин (збурення від кутів неузгодженості)
    b = np.zeros(a.shape[0])
    for i in range(segments_n - 1):
        b[UNKNOWNS_N_PER_EDGE * (2 * i + 1) + 3] = -pitches[i]

    # Крок 4. Накладання граничних умов
    if loop:
        # Умови замикання для періодичного сплайна
        a[-8:, -8:] = I_I if dummies[0] else I_D
        a[-8:, :8] = CE_D(rolls[-1]) if dummies[0] else CE_I(rolls[-1])
        b[-5] = -pitches[-1]
    else:
        # Умови задачі Ерміта (фіксовані вектори дотичних на кінцях)
        start_tangent, finish_tangent = normalize(start_tangent), normalize(finish_tangent)

        # Рівняння нульових переміщень на опорах
        a[-8, 0], a[-7, 1], a[-6, -8], a[-5, -7] = 1, 1, 1, 1

        # Накладання граничних кутів повороту відносно осей n та b
        a[-4, 2], b[-4] = 1, get_signed_angle(axis[0][0], project_and_normalize(start_tangent, axis[0][1]), axis[0][1])
        a[-3, 3], b[-3] = 1, get_signed_angle(axis[0][0], project_and_normalize(start_tangent, axis[0][2]), axis[0][2])
        a[-2, -6], b[-2] = 1, get_signed_angle(axis[-2][0], project_and_normalize(finish_tangent, axis[-2][1]),
                                               axis[-2][1])
        a[-1, -5], b[-1] = 1, get_signed_angle(axis[-2][0], project_and_normalize(finish_tangent, axis[-2][2]),
                                               axis[-2][2])

    return a, b


def _solve_lse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ Розв'язання розрідженої системи рівнянь оптимізованим методом SciPy. """
    return spsolve(csr_matrix(a), b)


def _save_lse(a: np.ndarray, b: np.ndarray, filename: str = 'lse.csv'):
    """ Збереження матриці СЛАР у CSV файл для потреб дебагінгу. """
    np.savetxt(filename, np.column_stack([a, b]), fmt='%.3f', delimiter=',')


def _save_cbs_variables(cbs_variables: np.ndarray, filename: str = 'cbs.csv'):
    """ Збереження розрахованих невідомих КБС у файл. """
    np.savetxt(filename, cbs_variables.reshape((-1, UNKNOWNS_N_PER_EDGE)), fmt='%.3f', delimiter=',')


def construct_cbs(
        points: np.ndarray,
        dummies: np.ndarray = None,
        start_tangent: np.ndarray = None,
        finish_tangent: np.ndarray = None,
        debug: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Головна функція-оркестратор для генерації просторового КБС.

    Args:
        points (np.ndarray): Точки полілайна.
        dummies (np.ndarray, optional): Масив маркеровки даммі-точок.
        start_tangent (np.ndarray, optional): Стартовий вектор (задача Ерміта).
        finish_tangent (np.ndarray, optional): Фінішний вектор (задача Ерміта).
        debug (bool): Прапорець для запису проміжних матриць у файл.

    Returns:
        tuple: Масив невідомих змінних стану (cbs_variables), локальні осі (axis)
               та довжини сегментів (ls).
    """
    if dummies is None:
        dummies = np.zeros(len(points))
    axis, ls = _construct_local_axis(points, finish_tangent)
    rolls, pitches = _get_rolls_and_pitches(axis)
    a, b = _construct_lse(axis, ls, rolls, pitches, dummies, start_tangent, finish_tangent)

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
    """
    Інтерполяція параметрів стану КБС у заданій внутрішній точці сегмента.

    Args:
        cbs_variables (np.ndarray): Вектор розв'язку СЛАР.
        ls (np.ndarray): Довжини сегментів.
        subsegments_n (int): Кількість підсегментів для дискретизації.
        segment_i (int | None): Індекс сегмента.
        subsegment_i (int | None): Індекс підсегмента.
        l (float | None): Локальна координата вздовж сегмента.

    Returns:
        tuple: Індекс сегмента, локальна координата, вектор стану з 8 параметрів.
    """
    # Визначення локальної координати, якщо її не передано явно
    if segment_i is None:
        segment_i, l = find_segment_i_and_local_l(ls, l)

    if l is None:
        if subsegment_i == 0:
            return segment_i, 0, cbs_variables[16 * segment_i: 16 * segment_i + 8]

        if subsegment_i == subsegments_n:
            return segment_i, ls[segment_i], cbs_variables[16 * segment_i + 8: 16 * segment_i + 16]

        l = subsegment_i * ls[segment_i] / subsegments_n

    # Розрахунок параметрів у внутрішній точці через матрицю рівнянь зв'язку LE(l)
    return segment_i, l, np.array(LE(l) @ cbs_variables[16 * segment_i: 16 * segment_i + 8]).ravel()


def get_cbs_velocity_at_point(variables: np.ndarray) -> np.ndarray:
    """
    Обчислення кінематичної швидкості (першої похідної радіус-вектора)
    в точці КБС за аналітичними залежностями.

    Args:
        variables (np.ndarray): Вектор стану [w_n, w_b, alpha_n, alpha_b, M_n, M_b, Q_n, Q_b].

    Returns:
        np.ndarray: Вектор першої похідної [x', y', z'] у локальній системі координат.
    """
    wn, wb, an, ab, mn, mb, _, _ = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        1 - ab * sab + wn * cab * mb + an * san + wb * can * mn,
        ab * cab + wn * sab * mb,
        -an * can + wb * san * mn,
    ])


def get_cbs_acceleration_at_point(variables: np.ndarray) -> np.ndarray:
    """
    Обчислення кінематичного прискорення (другої похідної радіус-вектора).
    Використовується для побудови диференціальних епюр кривизни.

    Args:
        variables (np.ndarray): Вектор стану в точці.

    Returns:
        np.ndarray: Вектор другої похідної [x'', y'', z''].
    """
    wn, wb, an, ab, mn, mb, qn, qb = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        mb * sab + 2 * ab * cab * mb + wn * sab * mb * mb - wn * cab * qn \
        - mn * san - 2 * an * can * mn + wb * san * mn * mn + wb * can * qb,

        -mb * cab + 2 * ab * sab * mb - wn * cab * mb * mb - wn * sab * qn,

        mn * can - 2 * an * san * mn - wb * can * mn * mn + wb * san * qb,
    ])


def get_cbs_acceleration_deriv_at_point(variables: np.ndarray) -> np.ndarray:
    """
    Обчислення третьої похідної радіус-вектора (похідної прискорення).
    Необхідна для визначення вектора CVI (варіації кривизни).

    Args:
        variables (np.ndarray): Вектор стану в точці.

    Returns:
        np.ndarray: Вектор третьої похідної [x''', y''', z'''].
    """
    wn, wb, an, ab, mn, mb, qn, qb = variables
    san, sab, can, cab = np.sin(an), np.sin(ab), np.cos(an), np.cos(ab)

    return np.array([
        -qn * sab - 3 * cab * mb ** 2 + 3 * ab * sab * mb ** 2 - 3 * ab * cab * qn - wn * cab * mb ** 3 - 3 * wn * sab * mb * qn \
        - qb * san + 3 * can * mn ** 2 - 3 * an * san * mn ** 2 - 3 * an * can * qb - wb * can * mn ** 3 + 3 * wb * san * mn * qb,

        qn * cab - 3 * sab * mb ** 2 - 3 * ab * cab * mb ** 2 - 3 * ab * sab * qn + 3 * wn * cab * mb * qn - wn * sab * mb ** 3,

        qb * can + 3 * san * mn ** 2 + 3 * an * can * mn ** 2 - 3 * an * san * qb - 3 * wb * can * mn * qb - wb * san * mn ** 3,
    ])


def get_cbs_segments_n(cbs_variables: np.ndarray) -> int:
    """ Допоміжна функція для визначення загальної кількості сегментів у сплайні. """
    return len(cbs_variables) // 16