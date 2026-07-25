#!/usr/bin/env python3
"""Export processed EEG parquet features for local deep-learning smoke tests."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def dense_feature(value: Any) -> np.ndarray:
    """Convert Spark vector-like feature values to a dense float32 vector."""
    if isinstance(value, dict):
        if value.get("values") is not None:
            arr = np.asarray(value["values"], dtype=np.float32)
        elif {"size", "indices"}.issubset(value):
            arr = np.zeros(int(value["size"]), dtype=np.float32)
            arr[np.asarray(value["indices"], dtype=np.int64)] = np.asarray(
                value.get("values", []), dtype=np.float32
            )
        else:
            raise ValueError(f"Unsupported feature dict keys: {sorted(value)}")
    elif hasattr(value, "toArray"):
        arr = np.asarray(value.toArray(), dtype=np.float32)
    else:
        arr = np.asarray(value, dtype=np.float32)
    return np.ravel(arr).astype(np.float32)


def encode_binary_labels(raw_labels: list[Any]) -> tuple[np.ndarray, dict[str, int]]:
    labels = [str(x) for x in raw_labels]
    classes = sorted(set(labels))
    if len(classes) != 2:
        raise ValueError(f"Deep-learning smoke export requires exactly two classes, found {classes}")
    mapping = {label: idx for idx, label in enumerate(classes)}
    return np.asarray([mapping[label] for label in labels], dtype=np.int64), mapping


def read_subject_aware_subset(input_dir: Path, max_rows: int) -> pd.DataFrame:
    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {input_dir}")

    chunks: list[pd.DataFrame] = []
    total = 0
    for path in parquet_files:
        df = pd.read_parquet(path, columns=["SubjectID", "EpochID", "Group", "features", "label"])
        chunks.append(df)
        total += len(df)
        current = pd.concat(chunks, ignore_index=True)
        label_subject_counts = (
            current.assign(_label=current["label"].astype(str), _subject=current["SubjectID"].astype(str))
            .groupby("_label")["_subject"]
            .nunique()
            .to_dict()
        )
        has_two_labels = len(label_subject_counts) >= 2
        has_disjoint_subjects = has_two_labels and all(count >= 2 for count in label_subject_counts.values())
        if total >= max_rows and has_disjoint_subjects:
            break

    data = pd.concat(chunks, ignore_index=True).reset_index(drop=True)
    labels = sorted(set(data["label"].astype(str).tolist()))
    if len(labels) < 2:
        raise ValueError("Prepared subset is single-class after reading all available parquet files")
    if len(data) <= max_rows:
        return data.copy()

    per_class = max(1, max_rows // len(labels))
    parts: list[pd.DataFrame] = []
    for label in labels:
        label_df = data[data["label"].astype(str) == label]
        subject_ids = sorted(label_df["SubjectID"].astype(str).unique().tolist())
        per_subject = max(1, math.ceil(per_class / len(subject_ids)))
        subject_parts = []
        for offset, subject in enumerate(subject_ids):
            subject_df = label_df[label_df["SubjectID"].astype(str) == subject]
            subject_parts.append(subject_df.sample(n=min(per_subject, len(subject_df)), random_state=42 + offset))
        class_subset = pd.concat(subject_parts)
        if len(class_subset) > per_class:
            class_subset = class_subset.sample(n=per_class, random_state=45)
        parts.append(class_subset)

    subset = pd.concat(parts)
    if len(subset) < max_rows:
        remaining = data.drop(index=subset.index)
        if len(remaining):
            subset = pd.concat([subset, remaining.sample(n=min(max_rows - len(subset), len(remaining)), random_state=43)])
    return subset.sample(frac=1.0, random_state=44).head(max_rows).reset_index(drop=True)


def export_deep_learning_smoke_npz(input_dir: Path, output: Path, max_rows: int) -> dict[str, Any]:
    df = read_subject_aware_subset(input_dir, max_rows)
    features = [dense_feature(value) for value in df["features"].tolist()]
    lengths = {len(feature) for feature in features}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent feature lengths after conversion: {sorted(lengths)}")

    x = np.vstack(features).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("NaN/inf values appear after feature conversion")

    y, label_mapping = encode_binary_labels(df["label"].tolist())
    subjects = df["SubjectID"].astype(str).to_numpy()
    epochs = df["EpochID"].astype(str).to_numpy()
    groups = df["Group"].astype(str).to_numpy()
    class_counts = Counter(str(x) for x in df["label"].tolist())

    meta = {
        "source": str(input_dir),
        "rows": int(len(df)),
        "unique_subjects": int(len(set(subjects.tolist()))),
        "class_counts": dict(sorted(class_counts.items())),
        "feature_dim": int(x.shape[1]),
        "label_mapping": label_mapping,
        "exporter": "eeg_spark_etl.utils.deep_learning_smoke_export",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        x=x,
        y=y,
        SubjectID=subjects,
        EpochID=epochs,
        Group=groups,
        original_label=df["label"].astype(str).to_numpy(),
        meta=json.dumps(meta, sort_keys=True),
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export processed EEG parquet rows to a tiny DL smoke-test NPZ.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-rows", type=int, default=512)
    args = parser.parse_args()

    meta = export_deep_learning_smoke_npz(args.input_dir, args.output, args.max_rows)
    print(json.dumps(meta, indent=2, sort_keys=True))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
