"""Загрузка и проверка архива UCI 241 без обучения моделей."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
from io import TextIOWrapper
from itertools import combinations
import json
from math import isinf, isnan
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


URL = (
    "https://archive.ics.uci.edu/static/public/241/"
    "one+hundred+plant+species+leaves+data+set.zip"
)
SHA256 = "2313a70de450a8a6b81696174f52be1c037090af53b37c6a6313f11245e5fd4c"
DEFAULT_ARCHIVE = Path(__file__).resolve().parent / "data" / "raw" / "uci_241.zip"
DATASET_ROOT = "100 leaves plant species"
FILES = {
    "shape": "data_Sha_64.txt",
    "texture": "data_Tex_64.txt",
    "margin": "data_Mar_64.txt",
}
N_FEATURES = 64
MISSING = {"", "?", "na", "n/a", "nan", "null"}


def verify_archive(path):
    with path.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError(f"{path}: SHA-256 не совпадает с проверенной версией UCI 241")


def download_archive(path):
    if path.exists():
        verify_archive(path)
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as file:
        temporary = Path(file.name)

    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as file:
            copyfileobj(response, file)
        verify_archive(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_descriptor(archive, descriptor):
    """Вернуть метки и числовые векторы в порядке исходного файла."""
    filename = FILES[descriptor]
    labels, vectors = [], []
    with archive.open(f"{DATASET_ROOT}/{filename}") as raw:
        reader = csv.reader(TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
        for line, row in enumerate(reader, start=1):
            if len(row) != N_FEATURES + 1:
                raise ValueError(f"{filename}, строка {line}: ожидается 65 полей")
            label = row[0].strip()
            if label.casefold() in MISSING:
                raise ValueError(f"{filename}, строка {line}: отсутствует метка класса")
            try:
                vector = tuple(
                    float("nan") if value.strip().casefold() in MISSING else float(value)
                    for value in row[1:]
                )
            except ValueError as error:
                raise ValueError(f"{filename}, строка {line}: нечисловой признак") from error
            labels.append(label)
            vectors.append(vector)
    return labels, vectors


def audit_dataset(path):
    tables, labels_by_descriptor = {}, {}
    with ZipFile(path) as archive:
        for name, filename in FILES.items():
            labels, vectors = load_descriptor(archive, name)
            counts = Counter(labels)
            labels_by_descriptor[name] = labels
            tables[name] = {
                "file": filename,
                "rows": len(labels),
                "features": N_FEATURES,
                "classes": len(counts),
                "class_size_distribution": dict(Counter(counts.values())),
                "classes_with_size_other_than_16": {
                    label: count for label, count in counts.items() if count != 16
                },
                "missing_feature_values": sum(isnan(v) for row in vectors for v in row),
                "infinite_feature_values": sum(isinf(v) for row in vectors for v in row),
                "duplicate_feature_vectors": len(vectors) - len(set(vectors)),
                "duplicate_labeled_rows": len(vectors) - len(set(zip(labels, vectors))),
                "sample_id_column": False,
            }

        images = [
            PurePosixPath(name)
            for name in archive.namelist()
            if name.startswith(f"{DATASET_ROOT}/data/") and name.lower().endswith(".jpg")
        ]
        image_counts = Counter(path.parent.name.replace("_", " ").casefold() for path in images)
        image_hashes = {sha256(archive.read(path.as_posix())).digest() for path in images}

    pairs = {}
    for (left_name, left), (right_name, right) in combinations(labels_by_descriptor.items(), 2):
        pairs[f"{left_name} / {right_name}"] = {
            "same_label_set": set(left) == set(right),
            "same_class_counts": Counter(left) == Counter(right),
            "same_label_sequence": left == right,
            "matching_labels_at_shared_positions": sum(a == b for a, b in zip(left, right)),
            "shared_positions": min(len(left), len(right)),
        }
    return {
        "archive_sha256": SHA256,
        "tables": tables,
        "table_pairs": pairs,
        "images": {
            "files": len(images),
            "classes": len(image_counts),
            "class_size_distribution": dict(Counter(image_counts.values())),
            "duplicate_files": len(images) - len(image_hashes),
            "same_classes_as_all_tables": all(
                {label.casefold() for label in labels} == image_counts.keys()
                for labels in labels_by_descriptor.values()
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=DEFAULT_ARCHIVE, help="путь к локальному ZIP-архиву"
    )
    args = parser.parse_args()
    try:
        download_archive(args.archive)
        report = audit_dataset(args.archive)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка загрузки или проверки данных. {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
