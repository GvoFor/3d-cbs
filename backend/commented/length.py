"""
Модуль для обчислення параметричних та натуральних характеристик довжини КБС.

Цей модуль містить функції для розрахунку локальної координати (l) вздовж хорди
та натурального параметра (s) — справжньої довжини дуги просторової кривої.
Справжня довжина дуги обчислюється шляхом чисельного інтегрування модуля
вектора швидкості (першої похідної) вздовж сплайна.
"""

import numpy as np

from backend.core import get_cbs_variables_at_point, get_cbs_velocity_at_point, get_cbs_segments_n
from backend.utils import find_segment_i_and_local_l


def get_cbs_l(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int) -> np.ndarray:
    """
    Генерація масиву параметричних координат (l) для всіх точок розбиття сплайна.

    Параметр 'l' є локальною координатою, що відкладається вздовж прямолінійної
    хорди (осі) кожного сегмента балки.

    Args:
        cbs_variables (np.ndarray): Глобальний вектор змінних стану СЛАР.
        ls (np.ndarray): Масив довжин сегментів (хорд).
        subsegments_n (int): Кількість підсегментів, на які розбивається кожен сегмент.

    Returns:
        np.ndarray: Масив кумулятивних значень параметра l від початку сплайна.
    """
    l = [0]
    # Прохід по всіх сегментах сплайна
    for i in range(get_cbs_segments_n(cbs_variables)):
        ds = ls[i] / subsegments_n  # Крок параметра l для поточного сегмента

        # Накопичення значень для кожного підсегмента
        for j in range(0, subsegments_n):
            l.append(l[-1] + ds)

    return np.array(l)


def get_cbs_s(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int) -> np.ndarray:
    """
    Обчислення масиву натуральних параметрів (s) — довжини дуги кривої.

    Довжина дуги розраховується чисельно як інтеграл від модуля вектора швидкості.
    Для підвищення точності інтегрування швидкість обчислюється в середині
    кожного підсегмента (застосовується метод середніх прямокутників).

    Args:
        cbs_variables (np.ndarray): Глобальний вектор змінних стану.
        ls (np.ndarray): Масив довжин сегментів.
        subsegments_n (int): Кількість підсегментів розбиття.

    Returns:
        np.ndarray: Масив кумулятивних довжин дуг (s) для кожної точки розбиття.
    """
    ss = [0]
    # Прохід по всіх сегментах сплайна
    for i in range(get_cbs_segments_n(cbs_variables)):
        dl = ls[i] / subsegments_n  # Крок інтегрування (диференціал параметричної координати)

        # Чисельне інтегрування довжини дуги по підсегментах
        for j in range(subsegments_n):
            # Отримання параметрів стану в середині підсегмента: l = (0.5 + j) * dl
            _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, i, l=(0.5 + j) * dl)

            # Обчислення вектора швидкості та його модуля (норми)
            velocity = get_cbs_velocity_at_point(variables)

            # Накопичення довжини дуги: s = s_prev + |v| * dl
            ss.append(ss[-1] + dl * np.linalg.norm(velocity))

    return np.array(ss)


def get_cbs_s_at_point(cbs_variables: np.ndarray, ls: np.ndarray, subsegments_n: int, ss: np.ndarray,
                       l: float) -> float:
    """
    Обчислення точної довжини дуги (s) для довільної заданої точки на сплайні,
    що задана глобальним параметром (l).

    Використовується для точного позиціонування об'єктів на кривій та коректного
    чисельного розрахунку похідних і диференціальних характеристик.

    Args:
        cbs_variables (np.ndarray): Глобальний вектор змінних стану.
        ls (np.ndarray): Масив довжин сегментів.
        subsegments_n (int): Кількість підсегментів базового розбиття.
        ss (np.ndarray): Попередньо розрахований масив довжин дуг у вузлах розбиття.
        l (float): Глобальна параметрична координата точки, для якої шукається s.

    Returns:
        float: Точне значення довжини дуги (натурального параметра s) від початку кривої.
    """
    # Крок 1. Визначення індексу базового сегмента та локальної координати всередині нього
    segment_i, l = find_segment_i_and_local_l(ls, l)

    # Крок 2. Визначення індексу підсегмента та залишку локальної координати (dl)
    subsegments_ls = np.repeat(ls[segment_i] / subsegments_n, subsegments_n)
    subsegment_i, dl = find_segment_i_and_local_l(subsegments_ls, l)

    # Глобальний індекс точки на початку знайденого підсегмента
    s_i = segment_i * subsegments_n + subsegment_i

    # Базове значення довжини дуги на початку підсегмента
    s = ss[s_i]

    # Крок 3. Уточнення довжини дуги всередині знайденого підсегмента
    # (якщо точка не збігається з точним вузлом розбиття)
    if l > 0:
        # Обчислення швидкості в середній точці залишку для точного чисельного інтегрування
        _, _, variables = get_cbs_variables_at_point(cbs_variables, ls, subsegments_n, segment_i, l=(l - dl / 2))
        velocity = get_cbs_velocity_at_point(variables)

        # Додавання уточненого приросту довжини дуги
        s += dl * np.linalg.norm(velocity)

    return s