"""Вычислительный эксперимент из второй главы курсовой работы."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

DISTRIBUTIONS = {
    "normal": "Нормальное",
    "uniform": "Равномерное",
    "exponential": "Показательное",
}
TERM_COUNTS = (1, 5, 10, 30, 100, 500)
SAMPLE_SIZES = (500, 2_000, 10_000, 30_000)
SEEDS = (17, 42, 241, 731, 2026)
RESULTS = Path(__file__).parent / "results"


def generate_terms(rng, kind, shape):
    """Для каждого закона среднее слагаемого равно 0, дисперсия равна 1."""
    if kind == "normal":
        return rng.standard_normal(shape)

    if kind == "uniform":
        # Для интервала [-a, a] дисперсия равна a² / 3.
        bound = np.sqrt(3)
        return rng.uniform(-bound, bound, shape)

    if kind == "exponential":
        # У показательного закона с параметром 1 среднее равно 1.
        return rng.exponential(1, shape) - 1

    raise ValueError(f"Неизвестное распределение: {kind}")


def sample(kind, n, N, seed, scales=(1, 1, 1)):
    """n задаёт число слагаемых в координате, N задаёт число векторов."""
    if n < 1 or N < 1:
        raise ValueError("Число слагаемых и объём выборки должны быть положительными.")

    rng = np.random.default_rng(seed)
    vectors = np.empty((N, 3))

    # Генерация по частям экономит память при больших n и N.
    block_size = 1000
    for start in range(0, N, block_size):
        stop = min(start + block_size, N)
        terms = generate_terms(rng, kind, (stop - start, n, 3))

        # Складываем по отдельности слагаемые для X, Y и Z.
        # Деление на √n возвращает каждой сумме единичную дисперсию.
        coordinates = terms.sum(axis=1) / np.sqrt(n)
        vectors[start:stop] = coordinates * scales

    lengths = np.linalg.norm(vectors, axis=1)
    return vectors, lengths


def analyze(r):
    """Сравниваем длины векторов со стандартным законом Максвелла."""
    ks = stats.kstest(r, "maxwell", args=(0, 1))

    # Разбиваем ось на 10 интервалов с одинаковой вероятностью по теории.
    probabilities = np.linspace(0, 1, 11)
    boundaries = stats.maxwell.ppf(probabilities)
    observed, _ = np.histogram(r, bins=boundaries)
    expected = np.full(10, len(r) / 10)
    pearson = stats.chisquare(observed, expected)

    return {
        "mean": float(r.mean()),
        "variance": float(r.var(ddof=1)),
        "D": float(ks.statistic),
        "pKS": float(ks.pvalue),
        "chi": float(pearson.statistic),
        "pChi": float(pearson.pvalue),
    }


def run_series(kind, n, N):
    """Повторяем опыт пять раз. Первую выборку сохраняем для графиков."""
    rows = []
    for seed in SEEDS:
        _, lengths = sample(kind, n, N, seed)
        if seed == SEEDS[0]:
            first_sample = lengths

        row = {"kind": kind, "n": n, "N": N, "seed": seed}
        row.update(analyze(lengths))
        rows.append(row)

    return rows, first_sample


def save_csv(filename, rows):
    with (RESULTS / filename).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run():
    from plots import save_plots

    RESULTS.mkdir(exist_ok=True)

    # 1. Меняем исходный закон и число слагаемых. Объём выборки постоянный.
    records = []
    samples = {}
    for kind in DISTRIBUTIONS:
        for n in TERM_COUNTS:
            rows, lengths = run_series(kind, n, 10_000)
            records.extend(rows)
            samples[kind, n] = lengths

    # 2. Меняем только объём выборки в нормальной модели.
    size_results = []
    for size in SAMPLE_SIZES:
        rows, _ = run_series("normal", 1, size)
        size_results.extend(rows)

    # 3. Удваиваем Z. Дисперсия этой координаты возрастает с 1 до 4.
    _, scaled_lengths = sample("normal", 1, 10_000, 17, scales=(1, 1, 2))
    scaled_result = analyze(scaled_lengths)

    save_csv("experiments.csv", records)
    save_csv("sample_size.csv", size_results)
    save_csv("control.csv", [{"R": r} for r in samples["normal", 1]])

    summary = {"records": records, "sample_size": size_results, "bad": scaled_result}
    with (RESULTS / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    save_plots(RESULTS, samples, records, scaled_lengths, DISTRIBUTIONS, TERM_COUNTS)
    print(f"Основных опытов: {len(records)}. Опытов с разными N: {len(size_results)}.")
    print(f"Результаты и графики сохранены в папке {RESULTS}")


if __name__ == "__main__":
    run()
