"""Shared helpers for the T4 dish experiments (NumPy and Pillow only, no torch).

Every script uses the same label loading, split, metrics and token-trie code, so the
CLIP baselines and the Qwen model are scored on the same held-out images.
It does not verify labels or prove model quality.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

_ZIP_HANDLES: dict[str, zipfile.ZipFile] = {}


def load_labels(labels_csv: str) -> list[dict[str, str]]:
    """Load rows with path and canonical_id, keeping the CSV order."""
    with open(labels_csv, "r", encoding="utf-8", newline="") as handle:
        return [
            {"path": row["path"], "canonical_id": row["canonical_id"]}
            for row in csv.DictReader(handle)
            if row.get("path") and row.get("canonical_id")
        ]


def open_image(zip_path: str, path: str) -> Image.Image | None:
    """Read one RGB image from the zip. Returns None if it is missing or unreadable.

    The zip handle is cached because re-opening a 7,000-entry archive for every
    image is slow.
    """
    try:
        if zip_path not in _ZIP_HANDLES:
            _ZIP_HANDLES[zip_path] = zipfile.ZipFile(zip_path, "r")
        data = _ZIP_HANDLES[zip_path].read(path)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (KeyError, OSError, ValueError, zipfile.BadZipFile):
        return None


def group_id(path: str) -> str:
    """Name of the recipe a thumbnail belongs to.

    Thumbnails of one recipe differ only by a list number, a "short/long format"
    tag, a trailing -2 / _3 / _recipe_5, or the _400x320 size suffix. Stripping those
    gives the same group for near-duplicates.
    """
    name = Path(path).stem.lower()
    name = re.sub(r"[_-]?\d+x\d+$", "", name)
    name = re.sub(r"[_-]recipe[_-]?\d*$", "", name)
    name = re.sub(r"[_-]\d+$", "", name)
    name = re.sub(r"^\d+[-_]", "", name)
    name = re.sub(r"^(short|long)[-_]format[-_]", "", name)
    return name


def paths_sha1(labels: Sequence[dict[str, str]], indices: Iterable[int]) -> str:
    """Short fingerprint of a set of images, to prove two scripts used the same test set."""
    digest = hashlib.sha1()
    for path in sorted(labels[i]["path"] for i in indices):
        digest.update(path.encode("utf-8"))
    return digest.hexdigest()[:12]


def write_json_result(result: dict, regular_path: str | Path, smoke_path: str | Path) -> Path:
    """Write smoke and full results to separate paths so smoke cannot clobber full results."""
    path = Path(smoke_path if result.get("smoke", False) else regular_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def stratified_split(
    labels: Sequence[dict[str, str]],
    groups: Sequence[str],
    test_frac: float,
    seed: int,
    group_split: bool = True,
) -> tuple[list[int], list[int], list[str]]:
    """Pick train/test indices. A group is never split, and every class stays in train.

    Returns (train_indices, test_indices, classes_with_too_few_groups_to_test).
    """
    if not group_split:
        raise ValueError("The T4 scripts require grouped splits; group_split must remain ON.")
    rng = np.random.default_rng(seed)
    class_ids = sorted({row["canonical_id"] for row in labels})
    group_to_indices: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        group_to_indices.setdefault(group, []).append(index)

    test_groups: set[str] = set()
    too_small: list[str] = []
    for class_id in class_ids:
        class_groups = sorted({groups[i] for i, row in enumerate(labels) if row["canonical_id"] == class_id})
        if len(class_groups) < 2:
            too_small.append(class_id)  # nothing to hold out; the class stays in train
            continue
        n_test = max(1, int(round(len(class_groups) * test_frac)))
        n_test = min(n_test, len(class_groups) - 1)  # always leave at least one group in train
        test_groups.update(str(g) for g in rng.choice(class_groups, size=n_test, replace=False))

    test_set = {i for g in test_groups for i in group_to_indices[g]}
    train = [i for i in range(len(labels)) if i not in test_set]
    # A group can hold several classes, so re-check that every class still has a train image.
    train_classes = {labels[i]["canonical_id"] for i in train}
    for class_id in class_ids:
        if class_id not in train_classes:
            back = [i for i in test_set if labels[i]["canonical_id"] == class_id]
            train.extend(back)
            test_set -= set(back)
    return sorted(train), sorted(test_set), too_small


def stratified_kfold(
    labels: Sequence[dict[str, str]], groups: Sequence[str], k: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    """k folds where a group is never split and each class is spread over the folds.

    A class with a single group is never tested (it is always in train).
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    rng = np.random.default_rng(seed)
    group_fold: dict[str, int] = {}
    for class_id in sorted({row["canonical_id"] for row in labels}):
        class_groups = sorted({groups[i] for i, row in enumerate(labels) if row["canonical_id"] == class_id})
        if len(class_groups) < 2:
            continue
        rng.shuffle(class_groups)
        for position, group in enumerate(class_groups):
            group_fold.setdefault(group, position % k)
    result = []
    for fold in range(k):
        test = [i for i, g in enumerate(groups) if group_fold.get(g, -1) == fold]
        test_set = set(test)
        train = [i for i in range(len(labels)) if i not in test_set]
        result.append((train, test))
    return result


def recall_at_k(scores: np.ndarray, true: Sequence[int], k: int) -> float:
    """Fraction of rows whose true class is among the k highest scores."""
    top = np.argsort(scores, axis=1)[:, ::-1][:, :k]
    return float(np.mean([int(true[i]) in top[i] for i in range(len(true))]))


def macro_f1(pred: Sequence[int], true: Sequence[int], n_classes: int) -> float:
    """Average of per-class F1 scores. Classes absent from both pred and true count as 0."""
    values = []
    for class_id in range(n_classes):
        tp = sum(p == class_id and t == class_id for p, t in zip(pred, true))
        fp = sum(p == class_id and t != class_id for p, t in zip(pred, true))
        fn = sum(p != class_id and t == class_id for p, t in zip(pred, true))
        denominator = 2 * tp + fp + fn
        values.append((2 * tp / denominator) if denominator else 0.0)
    return float(np.mean(values))


def bootstrap_ci(correct: Iterable[bool], n: int = 2000, seed: int = 0) -> list[float]:
    """95% percentile bootstrap interval for the mean of a correct/incorrect vector."""
    values = np.asarray(list(correct), dtype=np.float64)
    if values.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(values, size=len(values), replace=True).mean()) for _ in range(n)]
    lower, upper = np.percentile(means, [2.5, 97.5])
    return [float(lower), float(upper)]


def build_token_trie(sequences: Sequence[Sequence[int]]) -> dict:
    """Prefix tree of the token sequences that are allowed as answers."""
    root: dict = {}
    for sequence in sequences:
        node = root
        for token in sequence:
            node = node.setdefault(int(token), {})
    return root


def allowed_next_tokens(trie: dict, prefix: Sequence[int], eos_id: int) -> list[int]:
    """Tokens that may follow `prefix` while still spelling one allowed answer."""
    node = trie
    for token in prefix:
        if int(token) not in node:
            return [eos_id]  # off the tree: stop instead of inventing text
        node = node[int(token)]
    return list(node.keys()) or [eos_id]
