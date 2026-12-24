"""Интерактивный запуск одного опыта. Команда: python -m streamlit run app.py"""

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from scipy import stats

from experiment import DISTRIBUTIONS, analyze, sample
from plots import draw_histogram


def show_results(result):
    st.write(f"Средняя длина: {result['mean']:.5f}. Дисперсия: {result['variance']:.5f}.")
    st.write("Проверяем гипотезу о стандартном распределении Максвелла при σ = 1.")

    tests = [
        ("Критерий Колмогорова – Смирнова", "D", result["D"], result["pKS"]),
        ("Критерий Пирсона", "χ²", result["chi"], result["pChi"]),
    ]
    for name, symbol, statistic, p_value in tests:
        st.subheader(name)
        p_text = "p < 0,00001" if p_value < 0.00001 else f"p = {p_value:.5f}"
        st.write(f"{symbol} = {statistic:.5f}, {p_text}")
        if p_value < 0.05:
            st.write("При уровне значимости 0,05 отвергаем H₀.")
        else:
            st.write("При уровне значимости 0,05 нет оснований отвергнуть H₀.")


def show_plots(lengths):
    limit = max(5, lengths.max())
    figure = Figure(figsize=(12, 4))
    histogram, distribution = figure.subplots(1, 2)

    draw_histogram(histogram, lengths, limit)
    histogram.set(xlabel="Длина вектора r", ylabel="Плотность")
    histogram.legend()

    # В каждой точке считаем долю наблюдений, не превышающих эту длину.
    ordered = np.sort(lengths)
    fractions = np.arange(1, len(lengths) + 1) / len(lengths)
    x = np.linspace(0, limit, 400)
    distribution.step(ordered, fractions, where="post", label="Выборка")
    distribution.plot(x, stats.maxwell.cdf(x), label="Теория")
    distribution.set(xlabel="Длина вектора r", ylabel="Функция распределения")
    distribution.legend()

    figure.tight_layout()
    st.pyplot(figure)


def main():
    st.set_page_config(page_title="Распределение Максвелла", layout="wide")
    st.title("Распределение Максвелла")

    kind = st.sidebar.selectbox(
        "Исходное распределение", list(DISTRIBUTIONS), format_func=DISTRIBUTIONS.get
    )
    n = st.sidebar.number_input("Слагаемых в каждой координате (n)", 1, 500, 30)
    N = st.sidebar.number_input("Векторов в выборке (N)", 100, 30_000, 10_000)
    seed = st.sidebar.number_input("Начальное состояние генератора", 0, 2**32 - 1, 17)
    scale = st.sidebar.slider("Масштаб третьей координаты", 0.2, 3.0, 1.0)

    vectors, lengths = sample(kind, n, N, seed, scales=(1, 1, scale))
    result = analyze(lengths)
    show_plots(lengths)
    show_results(result)

    data = pd.DataFrame(vectors, columns=["x", "y", "z"])
    data["r"] = lengths
    st.download_button(
        "Скачать выборку в CSV",
        data.to_csv(index=False).encode("utf-8-sig"),
        file_name="sample.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()

