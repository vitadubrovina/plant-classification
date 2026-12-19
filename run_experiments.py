"""Выполнить зафиксированный протокол и сохранить внешние прогнозы."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple
from warnings import catch_warnings
from zipfile import ZipFile

from joblib import parallel_config
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_info, threadpool_limits

from download_data import DEFAULT_ARCHIVE, FILES, SHA256, download_archive, load_descriptor


ROOT = Path(__file__).resolve().parent
OUTER_SEED, INNER_SEED = 42, 43
COHORT_SEEDS = (101, 102, 103, 104, 105)
CLASS_COUNTS = (10, 25, 50, 100)
INCOMPLETE_CLASS = "Acer Campestre"
SCORER = make_scorer(f1_score, average="macro", zero_division=0)
CONFIGURATIONS = {
    "Dummy": (DummyClassifier(strategy="uniform", random_state=42), {}),
    "KNN": (
        Pipeline([("scale", StandardScaler()), ("model", KNeighborsClassifier(
            metric="euclidean", n_jobs=1
        ))]),
        {"model__n_neighbors": [1, 3, 5], "model__weights": ["uniform", "distance"]},
    ),
    "Logistic Regression": (
        Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(
            solver="lbfgs", max_iter=2000
        ))]),
        {"model__C": [0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
        {"max_depth": [None, 12], "min_samples_leaf": [1, 2]},
    ),
    "SVM": (
        Pipeline([("scale", StandardScaler()), ("model", SVC(kernel="rbf"))]),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
    ),
}
FIXED_SVM = {"model__C": 1, "model__gamma": "scale"}


class Split(NamedTuple):
    train: np.ndarray
    test: np.ndarray


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    folds: list[Split]

    def restrict(self, split, classes):
        mask = np.isin(self.y, classes)
        return Split(split.train[mask[split.train]], split.test[mask[split.test]])


def load_data(path):
    datasets = {}
    with ZipFile(path) as archive:
        for descriptor in FILES:
            labels, vectors = load_descriptor(archive, descriptor)
            x, y = np.asarray(vectors), np.asarray(labels)
            if not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x):
                raise ValueError(f"Невалидные или повторные векторы в {descriptor}")
            outer = StratifiedKFold(n_splits=4, shuffle=True, random_state=OUTER_SEED)
            datasets[descriptor] = Dataset(x, y, [Split(*fold) for fold in outer.split(x, y)])
    return datasets


def validate_split(data, split, classes, *, balanced):
    if np.intersect1d(split.train, split.test).size:
        raise ValueError("Обучающие и проверочные строки пересекаются")
    for indices, size in [(split.train, 12), (split.test, 4)]:
        labels, counts = np.unique(data.y[indices], return_counts=True)
        if not np.array_equal(labels, classes):
            raise ValueError("В разбиении отсутствует один из ожидаемых видов")
        if balanced and not (counts == size).all():
            raise ValueError("Нарушено фиксированное число листьев на вид")


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(content, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(data, split, model, experiment, jobs):
    estimator, grid = CONFIGURATIONS[model]
    estimator = clone(estimator)
    train_x, train_y = data.x[split.train], data.y[split.train]
    params = estimator.get_params(deep=True)
    if experiment != "models" and model == "SVM":
        estimator.set_params(**FIXED_SVM)
        params = FIXED_SVM
    elif grid:
        params = {}

    search = None
    if experiment == "models" and grid:
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=INNER_SEED)
        search = GridSearchCV(
            estimator, grid, cv=inner, scoring=SCORER, n_jobs=jobs,
            pre_dispatch=jobs, refit=True, error_score="raise"
        )

    with catch_warnings(record=True) as caught:
        started = perf_counter()
        fitted = (search if search is not None else estimator).fit(train_x, train_y)
        fit_seconds = perf_counter() - started
        best = None if search is None else search.best_score_
        refit_seconds = fit_seconds if search is None else search.refit_time_
        if search is not None:
            params = search.best_params_
        started = perf_counter()
        predictions = fitted.predict(data.x[split.test])
        predict_seconds = perf_counter() - started

    truth = data.y[split.test]
    fold_metrics = {
        "train_size": len(split.train),
        "test_size": len(split.test),
        "macro_f1": f1_score(truth, predictions, average="macro", zero_division=0),
        "accuracy": accuracy_score(truth, predictions),
        "inner_macro_f1": best,
        "fit_seconds": fit_seconds,
        "refit_seconds": refit_seconds,
        "predict_seconds": predict_seconds,
        "params": params,
        "warnings": sorted({str(warning.message) for warning in caught}),
    }
    rows = [
        {"row": int(index) + 1, "actual": actual, "predicted": predicted}
        for index, actual, predicted in zip(split.test, truth, predictions, strict=True)
    ]
    return {"metrics": fold_metrics, "predictions": rows}


def tasks(datasets):
    for descriptor, data in datasets.items():
        classes = np.unique(data.y)
        for number, split in enumerate(data.folds, start=1):
            validate_split(data, split, classes, balanced=descriptor != "texture")
            for model in CONFIGURATIONS:
                yield ("models", descriptor, model, 100, 0, number), data, split

            common = classes[classes != INCOMPLETE_CLASS]
            restricted = data.restrict(split, common)
            validate_split(data, restricted, common, balanced=True)
            yield ("descriptors", descriptor, "SVM", 99, 0, number), data, restricted

    data = datasets["margin"]
    classes = np.unique(data.y)
    for seed in (*COHORT_SEEDS, 0):
        permutation = np.random.default_rng(seed).permutation(classes) if seed else classes
        for count in CLASS_COUNTS[:-1] if seed else CLASS_COUNTS[-1:]:
            cohort = np.sort(permutation[:count])
            for number, split in enumerate(data.folds, start=1):
                restricted = data.restrict(split, cohort)
                validate_split(data, restricted, cohort, balanced=True)
                for model in ("Dummy", "SVM"):
                    yield ("class_counts", "margin", model, count, seed, number), data, restricted


def write_results(output, datasets, metrics, predictions):
    pd.DataFrame(metrics).to_csv(output / "fold_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False, lineterminator="\n")
    splits = [
        {"descriptor": descriptor, "fold": number, "row": int(index) + 1, "species": data.y[index]}
        for descriptor, data in datasets.items()
        for number, split in enumerate(data.folds, start=1)
        for index in split.test
    ]
    pd.DataFrame(splits).to_csv(output / "outer_splits.csv", index=False, lineterminator="\n")


def run(archive, output, jobs):
    started = perf_counter()
    download_archive(archive)
    datasets = load_data(archive)
    used = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
    metadata = {
        "archive_sha256": SHA256,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in used},
        "python": platform.python_version(),
    }
    if sklearn.get_config()["assume_finite"]:
        raise RuntimeError("Проверка конечности значений в scikit-learn должна быть включена")
    checkpoint_dir = output / ".checkpoints"
    signature = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    metadata.update({"jobs": jobs, "os": platform.platform(), "cpu": platform.processor()})
    metrics, predictions = [], []
    keys = ("experiment", "descriptor", "model", "n_classes", "cohort_seed", "fold")
    with threadpool_limits(limits=1), parallel_config(backend="threading"):
        metadata["threadpools"] = [
            {key: value for key, value in pool.items() if key != "filepath"}
            for pool in threadpool_info()
        ]
        for key, data, split in tasks(datasets):
            checkpoint = checkpoint_dir / signature / ("_".join(map(str, key)) + ".json")
            if checkpoint.exists():
                entry = json.loads(checkpoint.read_text(encoding="utf-8"))
            else:
                entry = evaluate(data, split, key[2], key[0], jobs)
                save_json(checkpoint, entry)
                print(f"{key}: macro-F1={entry['metrics']['macro_f1']:.4f}", flush=True)
            configuration = dict(zip(keys, key, strict=True))
            metrics.append(configuration | entry["metrics"])
            predictions.extend(configuration | row for row in entry["predictions"])

    for field in ("params", "warnings"):
        for row in metrics:
            row[field] = json.dumps(row[field], ensure_ascii=False, sort_keys=True)
    write_results(output, datasets, metrics, predictions)
    metadata["elapsed_seconds_this_run"] = perf_counter() - started
    metadata["fit_seconds_all_folds"] = sum(row["fit_seconds"] for row in metrics)
    metadata["fold_evaluations"] = len(metrics)
    save_json(output / "run_metadata.json", metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs должен быть положительным")
    run(args.archive, args.output, args.jobs)


if __name__ == "__main__":
    main()
