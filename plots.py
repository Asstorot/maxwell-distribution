"""Пять рисунков для курсовой работы. Расчёты выполняет experiment.py."""

import numpy as np
from matplotlib.figure import Figure
from scipy import stats


def draw_histogram(axis, lengths, limit=5, bins=35):
    """Сравниваем плотность выборки с теоретической кривой при σ = 1."""
    x = np.linspace(0, limit, 500)
    axis.hist(lengths, bins=bins, density=True, color="#7096b5", alpha=0.8)
    axis.plot(x, stats.maxwell.pdf(x), color="black", label="Максвелл, σ = 1")


def density_plot():
    figure = Figure(figsize=(6, 3))
    axis = figure.subplots()
    x = np.linspace(0, 6, 400)

    for scale in (0.5, 1, 1.5):
        density = stats.maxwell.pdf(x, scale=scale)
        axis.plot(x, density, label=f"σ = {scale}")

    axis.set(xlabel="Длина вектора r", ylabel="Плотность f(r)")
    axis.legend()
    axis.grid(alpha=0.2)
    return figure


def control_plot(lengths):
    figure = Figure(figsize=(7, 3))
    histogram, quantiles = figure.subplots(1, 2)
    draw_histogram(histogram, lengths, bins=32)
    histogram.set(xlabel="Длина вектора r", ylabel="Плотность")

    # Если модель подходит, точки лежат близко к диагонали.
    count = len(lengths)
    probabilities = (np.arange(count) + 0.5) / count
    theoretical = stats.maxwell.ppf(probabilities)
    quantiles.plot(theoretical, np.sort(lengths), ".", markersize=1)
    quantiles.plot([0, 5], [0, 5], "k--")
    quantiles.set(xlabel="Теоретические квантили", ylabel="Выборочные квантили")
    return figure


def convergence_plot(samples, names):
    figure = Figure(figsize=(8, 4.7))
    axes = figure.subplots(2, 3, sharex=True)

    for row, kind in enumerate(("uniform", "exponential")):
        for column, n in enumerate((1, 5, 100)):
            axis = axes[row, column]
            draw_histogram(axis, samples[kind, n])
            axis.set_title(f"{names[kind]}, n = {n}", fontsize=9)
            axis.set_xlim(0, 5)

    figure.supxlabel("Длина вектора r")
    figure.supylabel("Плотность")
    return figure


def distance_plot(records, names, term_counts):
    figure = Figure(figsize=(6.2, 3.2))
    axis = figure.subplots()

    for kind, label in names.items():
        distances = []
        for n in term_counts:
            repeats = [row["D"] for row in records if row["kind"] == kind and row["n"] == n]
            distances.append(repeats)

        # Линия показывает среднее D, полоса охватывает все пять повторений.
        values = np.array(distances)
        axis.plot(term_counts, values.mean(axis=1), marker="o", label=label)
        axis.fill_between(term_counts, values.min(axis=1), values.max(axis=1), alpha=0.13)

    axis.set(xscale="log", yscale="log", xlabel="Число слагаемых n", ylabel="Статистика D")
    axis.legend()
    axis.grid(alpha=0.2)
    return figure


def unequal_variance_plot(lengths):
    figure = Figure(figsize=(6, 3))
    axis = figure.subplots()
    draw_histogram(axis, lengths, limit=9)
    axis.set(xlabel="Длина вектора r", ylabel="Плотность")
    axis.legend()
    return figure


def save_plots(folder, samples, records, scaled_lengths, names, term_counts):
    figures = {
        "density.png": density_plot(),
        "control.png": control_plot(samples["normal", 1]),
        "convergence.png": convergence_plot(samples, names),
        "distance.png": distance_plot(records, names, term_counts),
        "bad.png": unequal_variance_plot(scaled_lengths),
    }
    for filename, figure in figures.items():
        figure.tight_layout()
        figure.savefig(folder / filename, dpi=150)

