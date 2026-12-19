"""Свести сохранённые оценки и построить графики без обучения моделей."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODELS = ("Dummy", "KNN", "Logistic Regression", "Random Forest", "SVM")
DESCRIPTORS = {"shape": "Форма", "texture": "Текстура", "margin": "Край"}
COLORS = ("#3f6385", "#ad542c", "#327865")


def check_predictions(folds, predictions, splits):
    from sklearn.metrics import accuracy_score, f1_score

    keys = ["experiment", "descriptor", "model", "n_classes", "cohort_seed", "fold"]
    if folds.duplicated(keys).any() or predictions.duplicated(keys + ["row"]).any():
        raise ValueError("Повторная оценка фолда или строки")
    linked = predictions.merge(splits, on=["descriptor", "row"], validate="many_to_one")
    if (
        len(linked) != len(predictions)
        or (linked["fold_x"] != linked["fold_y"]).any()
        or (linked["actual"] != linked["species"]).any()
    ):
        raise ValueError("Прогнозы не совпадают с сохранёнными внешними разбиениями")
    indexed = folds.set_index(keys)
    groups = predictions.groupby(keys, sort=False)
    if len(groups) != len(indexed):
        raise ValueError("Не для каждого фолда сохранены прогнозы")
    for key, rows in groups:
        fold = indexed.loc[key]
        actual, predicted = rows["actual"], rows["predicted"]
        if len(rows) != fold["test_size"] or actual.nunique() != key[3]:
            raise ValueError(f"Неполный набор прогнозов: {key}")
        recomputed = [f1_score(actual, predicted, average="macro", zero_division=0),
                      accuracy_score(actual, predicted)]
        reported = fold[["macro_f1", "accuracy"]].to_numpy(dtype=float)
        if not np.allclose(recomputed, reported, rtol=0, atol=1e-12):
            raise ValueError(f"Метрики не совпадают с прогнозами: {key}")


def summarize(folds):
    full = folds[folds["experiment"] == "models"].copy()
    baseline = full[full["model"] == "Dummy"].set_index(["descriptor", "fold"])["macro_f1"]
    full["delta_f1_vs_dummy"] = full["macro_f1"] - baseline.reindex(
        pd.MultiIndex.from_frame(full[["descriptor", "fold"]])
    ).to_numpy()
    summary = full.groupby(["descriptor", "model"], sort=False).agg(
        f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        delta_f1_vs_dummy=("delta_f1_vs_dummy", "mean"),
        mean_fit_seconds=("fit_seconds", "mean"),
        mean_refit_seconds=("refit_seconds", "mean"),
        total_fit_seconds=("fit_seconds", "sum"),
    )
    descriptors = folds[folds["experiment"] == "descriptors"].groupby("descriptor", sort=False).agg(
        f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
    )

    class_folds = folds[folds["experiment"] == "class_counts"]
    cohorts = class_folds.groupby(["model", "n_classes", "cohort_seed"]).agg(
        macro_f1=("macro_f1", "mean"), accuracy=("accuracy", "mean")
    ).reset_index()
    cohorts["chance_accuracy"] = 1 / cohorts["n_classes"]
    cohorts["accuracy_lift"] = cohorts["accuracy"] - cohorts["chance_accuracy"]
    class_counts = cohorts.groupby(["model", "n_classes"]).agg(
        cohorts=("cohort_seed", "size"),
        f1_mean=("macro_f1", "mean"), f1_min=("macro_f1", "min"), f1_max=("macro_f1", "max"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_min=("accuracy", "min"), accuracy_max=("accuracy", "max"),
        chance_accuracy=("chance_accuracy", "first"), accuracy_lift=("accuracy_lift", "mean"),
    )
    return summary, descriptors, cohorts, class_counts


def hypothesis_checks(summary, descriptors, counts):
    h1 = {}
    for descriptor in DESCRIPTORS:
        rows = summary.loc[descriptor].drop("Dummy")
        best = rows["delta_f1_vs_dummy"].idxmax()
        delta = rows.loc[best, "delta_f1_vs_dummy"]
        h1[descriptor] = {"model": best, "delta": delta, "threshold": 0.10,
                          "supported": bool(delta >= 0.10)}
    h2 = descriptors.loc["texture", "f1_mean"] - descriptors.loc["shape", "f1_mean"]
    h3 = counts.loc[("SVM", 10), "f1_mean"] - counts.loc[("SVM", 100), "f1_mean"]
    return {
        "H1": {"by_descriptor": h1, "supported": all(row["supported"] for row in h1.values())},
        "H2": {"delta": h2, "threshold": 0.02, "supported": bool(h2 >= 0.02)},
        "H3": {"delta": h3, "threshold": 0.05, "supported": bool(h3 >= 0.05)},
    }


def confusion_tables(predictions, output):
    main = predictions[predictions["experiment"] == "models"]
    all_cases, matrices = [], {}
    for (descriptor, model), rows in main.groupby(["descriptor", "model"], sort=False):
        species = sorted(rows["actual"].unique())
        matrix = pd.crosstab(rows["actual"], rows["predicted"]).reindex(
            index=species, columns=species, fill_value=0
        )
        if model == "SVM":
            matrices[descriptor] = matrix
            matrix.to_csv(output / f"confusion_{descriptor}_svm.csv", lineterminator="\n")
        values = matrix.to_numpy()
        left, right = np.triu_indices(len(species), k=1)
        for a, b in zip(left, right, strict=True):
            a_to_b, b_to_a = values[a, b], values[b, a]
            if a_to_b + b_to_a:
                all_cases.append((descriptor, model, species[a], species[b],
                                  a_to_b, b_to_a, a_to_b + b_to_a))
    errors = pd.DataFrame(all_cases, columns=[
        "descriptor", "model", "species_a", "species_b", "a_to_b", "b_to_a", "total"
    ]).sort_values(["descriptor", "model", "total", "species_a", "species_b"],
                  ascending=[True, True, False, True, True], ignore_index=True)
    return matrices, errors


def setup_plot():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#182a35", "text.color": "#182a35",
        "axes.edgecolor": "#98a6ad", "grid.color": "#d3dbdf", "axes.axisbelow": True,
    })


def save_figure(fig, directory, name):
    fig.savefig(directory / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(summary, descriptors, counts, matrices, directory):
    setup_plot()
    directory.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    x = np.arange(len(MODELS))
    for offset, ((descriptor, label), color) in enumerate(zip(DESCRIPTORS.items(), COLORS)):
        rows = summary.loc[descriptor].reindex(MODELS)
        axis.bar(x + (offset - 1) * .24, rows["f1_mean"], width=.22, label=label, color=color,
                 yerr=rows["f1_sd"], capsize=3, error_kw={"elinewidth": 1, "ecolor": "#263b49"})
    axis.set_xticks(x, ["Dummy", "KNN", "Логистическая\nрегрессия", "Случайный лес", "SVM"])
    axis.set(ylabel="Macro-F1", ylim=(0, 1), title="Классификация 100 видов")
    axis.grid(axis="y")
    axis.legend(frameon=False, ncols=3, loc="upper left")
    save_figure(fig, directory, "models.png")

    fig, axis = plt.subplots(figsize=(6.7, 4), layout="constrained")
    rows = descriptors.reindex(DESCRIPTORS)
    bars = axis.bar(list(DESCRIPTORS.values()), rows["f1_mean"], width=.55, color=COLORS,
                    yerr=rows["f1_sd"], capsize=4)
    axis.bar_label(bars, labels=[f"{value:.3f}" for value in rows["f1_mean"]], padding=6)
    axis.set(ylabel="Macro-F1", ylim=(0, 1), title="Сравнение дескрипторов на 99 видах")
    axis.grid(axis="y")
    save_figure(fig, directory, "descriptors.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    for axis, metric, title in zip(axes, ("f1", "accuracy"), ("Macro-F1", "Accuracy"), strict=True):
        for model, color in [("SVM", COLORS[2]), ("Dummy", COLORS[0])]:
            rows = counts.loc[model]
            axis.plot(rows.index, rows[f"{metric}_mean"], marker="o", label=model, color=color)
            axis.fill_between(rows.index, rows[f"{metric}_min"], rows[f"{metric}_max"],
                              alpha=.18, color=color)
        if metric == "accuracy":
            axis.plot(rows.index, rows["chance_accuracy"], color="#495761", linestyle=":",
                      label="Случайный уровень 1/K")
        axis.set(xlabel="Число видов", ylabel=title, ylim=(0, 1.02), xticks=rows.index)
        axis.grid(axis="y")
        axis.legend(frameon=False, loc="center right")
    fig.suptitle("Влияние числа видов при фиксированных признаках края")
    save_figure(fig, directory, "class_counts.png")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
    off_diagonal = ~np.eye(len(next(iter(matrices.values()))), dtype=bool)
    color_max = max(1, max(matrix.to_numpy()[off_diagonal].max() for matrix in matrices.values()))
    for axis, (descriptor, label) in zip(axes, DESCRIPTORS.items(), strict=True):
        matrix = matrices[descriptor].to_numpy()
        matrix = matrix.astype(float)
        np.fill_diagonal(matrix, np.nan)
        image = axis.imshow(matrix, vmin=0, vmax=color_max, cmap="Blues", interpolation="nearest")
        axis.set_title(label)
        axis.set(xlabel="Предсказанный вид", xticks=[], yticks=[])
    axes[0].set_ylabel("Истинный вид")
    fig.colorbar(image, ax=axes, shrink=.8, label="Число ошибок")
    fig.suptitle("Ошибки SVM по 100 видам, виды по алфавиту")
    save_figure(fig, directory, "svm_errors.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    output = args.results
    folds = pd.read_csv(output / "fold_metrics.csv")
    predictions = pd.read_csv(output / "predictions.csv")
    splits = pd.read_csv(output / "outer_splits.csv")
    check_predictions(folds, predictions, splits)
    summary, descriptors, cohorts, counts = summarize(folds)
    checks = hypothesis_checks(summary, descriptors, counts)
    matrices, errors = confusion_tables(predictions, output)
    for name, table in {
        "model_summary": summary.reset_index(), "descriptor_summary": descriptors.reset_index(),
        "class_cohorts": cohorts, "class_count_summary": counts.reset_index(), "confused_pairs": errors,
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    (output / "hypotheses.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    figures(summary, descriptors, counts, matrices, output / "figures")


if __name__ == "__main__":
    main()
