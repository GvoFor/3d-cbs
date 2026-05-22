"""
Модуль для визначення просторових координат та ітераційного уточнення форми КБС.

Цей модуль відповідає за перехід від внутрішніх параметрів стану (отриманих з розв'язку СЛАР)
до реальних 3D-координат точок кривої. Також тут реалізовано алгоритм ітераційного
додавання даммі-точок (dummy points) для зменшення кутів неузгодженості початкового полілайна.
"""

import numpy as np
from threading import Event

from backend.core import construct_cbs, get_cbs_variables_at_point, get_cbs_segments_n

def get_cbs_point_at(
    nodes: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    segment_i: int | None = None,
    subsegment_i: int | None = None,
    l: float | None = None,
):
    """
    Обчислення 3D-координат (радіус-вектора) точки на сплайні.

    Алгоритм базується на рівнянні просторового КБС. Положення точки визначається як
    сума координат початку сегмента, зміщення вздовж дотичної та поперечних зміщень,
    спроєктованих на скориговані (повернуті) вектори нормалі та бінормалі.

    Args:
        nodes (np.ndarray): Масив координат вузлів інтерполяції.
        cbs_variables (np.ndarray): Вектор невідомих змінних стану з СЛАР.
        axis (np.ndarray): Масив локальних базисів.
        ls (np.ndarray): Масив довжин сегментів.
        subsegments_n (int): Кількість підсегментів.
        segment_i (int | None): Індекс поточного сегмента.
        subsegment_i (int | None): Індекс підсегмента.
        l (float | None): Локальна координата вздовж осі сегмента.

    Returns:
        np.ndarray: Вектор координат [x, y, z] точки на сплайні.
    """
    # Крок 1. Отримання вектора стану для заданої точки на сегменті
    segment_i, l, variables = get_cbs_variables_at_point(
        cbs_variables, ls, subsegments_n, segment_i, subsegment_i, l
    )

    # Розпакування параметрів: w_n, w_b - переміщення; a_n, a_b - кути повороту
    wn, wb, an, ab, _, _, _, _ = variables

    # Крок 2. Коригування векторів нормалі та бінормалі.
    # Оскільки балка згинається, її локальні осі повертаються на кути a_n та a_b.
    # Скоригований вектор нормалі:
    corrected_n = np.cos(ab) * axis[segment_i][1] - np.sin(ab) * axis[segment_i][0]

    # Скоригований вектор бінормалі:
    corrected_b = np.cos(an) * axis[segment_i][2] - np.sin(an) * axis[segment_i][0]

    # Крок 3. Розрахунок підсумкового радіус-вектора.
    # Формула: R = P_start + l * t + w_n * n' + w_b * b'
    return nodes[segment_i] + l * axis[segment_i][0] + wn * corrected_n + wb * corrected_b

def get_cbs_points(
    nodes: np.ndarray,
    dummies: np.ndarray,
    cbs_variables: np.ndarray,
    axis: np.ndarray,
    ls: np.ndarray,
    subsegments_n: int,
    loop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Генерація дискретного масиву просторових точок вздовж усього сплайна.

    Функція розбиває кожен сегмент сплайна на задану кількість підсегментів
    і обчислює координати для кожної точки розбиття. Також функція формує
    новий масив маркерів даммі-точок.

    Args:
        nodes (np.ndarray): Вузли інтерполяції.
        dummies (np.ndarray): Існуючий масив маркерів даммі-точок.
        ... [інші аргументи аналогічні до get_cbs_point_at]
        subsegments_n (int): Кількість підсегментів, на які розбивається кожен сегмент.
        loop (bool): Прапорець замкненого контуру.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Масив 3D-координат усіх точок сплайна.
            - Оновлений масив маркерів даммі-точок.
    """
    # Ініціалізація масиву точок: додавання початкової точки першого сегмента
    points = [get_cbs_point_at(nodes, cbs_variables, axis, ls, subsegments_n, 0, 0)]

    # Ітерація по всіх сегментах та їх підсегментах
    for i in range(get_cbs_segments_n(cbs_variables)):
        for j in range(1, subsegments_n + 1):
            points.append(get_cbs_point_at(nodes, cbs_variables, axis, ls, subsegments_n, i, j))

    # Для періодичного (замкненого) сплайна кінцева точка збігається з початковою,
    # тому ми її видаляємо, щоб уникнути дублювання вузла в системі.
    if loop:
        points.pop()

    # Формування нового масиву маркерів. За замовчуванням усі нові точки - це даммі (1).
    new_dummies = np.ones(len(points))

    # Відновлення маркерів оригінальних точок заміру (0) на їх відповідних позиціях
    for i in range(len(dummies)):
        new_dummies[i*subsegments_n] = dummies[i]

    return np.array(points), new_dummies

def _construct_cbs_with_refinement(
    nodes: np.ndarray,
    dummies: np.ndarray,
    start_tangent: np.ndarray,
    finish_tangent: np.ndarray,
    refinement_iterations_n: int,
    loop: bool,
    debug: bool,
    cancel_flag: Event = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Внутрішній алгоритм ітераційного уточнення конфігурації сплайна.

    Виконує побудову КБС та його подальше уточнення задану кількість разів
    без додавання нових точок (змінюються лише їх координати).

    Args:
        ... [аргументи геометрії]
        refinement_iterations_n (int): Кількість ітерацій уточнення.
        cancel_flag (Event): Об'єкт-подія для безпечного переривання потоку
            обчислень з графічного інтерфейсу користувача.

    Returns:
        tuple: (cbs_variables, axis, ls, nodes, dummies) - оновлені параметри сплайна.
    """
    # Первинна побудова сплайна за заданими вузлами
    w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)

    # Цикл ітераційного уточнення координат
    for i in range(refinement_iterations_n):
        # Механізм превентивного завершення важких обчислень для збереження відкличності ПЗ
        if cancel_flag is not None and cancel_flag.is_set():
            raise Exception(f"Скасовано на {i+1}-ій ітерації")

        # Перерахунок координат вузлів на основі попереднього розв'язку
        nodes, dummies = get_cbs_points(nodes, dummies, w, axis, ls, 1, loop)

        # Повторна побудова сплайна з уточненими координатами вузлів
        w, axis, ls = construct_cbs(nodes, dummies, start_tangent, finish_tangent, debug)

    return w, axis, ls, nodes, dummies

def construct_smart_cbs(
    nodes: np.ndarray,
    dummies: np.ndarray = None,
    start_tangent: np.ndarray = None,
    finish_tangent: np.ndarray = None,
    additional_dummies_per_segment: list[int] = None,
    refinement_iterations_n: int = 0,
    debug: bool = False,
    cancel_flag: Event = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Головний інтерфейс для побудови "розумного" КБС із динамічним додаванням даммі-точок.

    Ця функція інкапсулює повний алгоритм моделювання: вона керує вставкою необхідної
    кількості допоміжних точок (для зменшення кутів неузгодженості) та викликає
    ітераційне уточнення системи.

    Args:
        nodes (np.ndarray): Вхідні точки полілайна.
        dummies (np.ndarray, optional): Масив маркерів.
        start_tangent (np.ndarray, optional): Гранична умова (старт).
        finish_tangent (np.ndarray, optional): Гранична умова (фініш).
        additional_dummies_per_segment (list[int]): Список, що визначає стратегію
            вставки даммі-точок (наприклад, [1, 3] означає розбиття кожного
            поточного сегмента спочатку навпіл, а потім ще на 4 частини).
        refinement_iterations_n (int): Кількість проміжних ітерацій уточнення.
        debug (bool): Прапорець дебаг-режиму.
        cancel_flag (Event): Об'єкт для зупинки багатопотокових обчислень.

    Returns:
        tuple: Фінальні параметри КБС (w, axis, ls, nodes, dummies).
    """
    # Визначення типу кривої: якщо граничні вектори не задано - крива замкнена
    loop = any(x is None for x in (start_tangent, finish_tangent))

    if additional_dummies_per_segment is None:
        additional_dummies_per_segment = []
    if dummies is None:
        dummies = np.zeros(len(nodes))

    # Крок 1. Базове уточнення початкового полілайна (до додавання нових точок)
    w, axis, ls, nodes, dummies = _construct_cbs_with_refinement(
        nodes, dummies, start_tangent, finish_tangent, refinement_iterations_n, loop, debug, cancel_flag
    )

    # Крок 2. Поступове збільшення густоти розбиття (додавання даммі-точок)
    for dummies_per_segment in additional_dummies_per_segment:
        # Генерація нових точок розбиття вздовж поточних сегментів сплайна
        nodes, dummies = get_cbs_points(nodes, dummies, w, axis, ls, dummies_per_segment + 1, loop)

        # Перерахунок та уточнення СЛАР для збільшеної кількості вузлів
        w, axis, ls, nodes, dummies = _construct_cbs_with_refinement(
            nodes, dummies, start_tangent, finish_tangent, refinement_iterations_n, loop, debug, cancel_flag
        )

    return w, axis, ls, nodes, dummies