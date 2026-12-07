# SPDX-License-Identifier: MIT
import pickle
from pathlib import Path

import numpy as np

CTC_SPECIAL = 1
GTC_SPECIAL = 4
GTC_EXTRA = 1
SPACE = 1
INIT_SEED = 1024


def expand_classes(source: Path, target: Path, base_characters: int, added: int) -> int:
    with source.open('rb') as file:
        params = pickle.load(file)
    ctc_classes = CTC_SPECIAL + base_characters + SPACE
    gtc_classes = GTC_SPECIAL + base_characters + SPACE + GTC_EXTRA
    rng = np.random.default_rng(INIT_SEED)
    changed = 0
    for name, value in list(params.items()):
        if not isinstance(value, np.ndarray):
            continue
        if '.ctc_head.' in name:
            classes, position = ctc_classes, ctc_classes - SPACE
        elif '.gtc_head.' in name:
            classes, position = gtc_classes, gtc_classes - SPACE - GTC_EXTRA
        else:
            continue
        for axis, size in enumerate(value.shape):
            if size == classes:
                params[name] = insert_classes(value, axis, position, added, rng)
                changed += 1
                break
    with target.open('wb') as file:
        pickle.dump(params, file, protocol=4)
    return changed


def insert_classes(value: np.ndarray, axis: int, position: int, count: int, rng: np.random.Generator) -> np.ndarray:
    if count <= 0:
        return value
    if value.ndim == 1:
        rows = np.full(count, value.mean(), dtype=value.dtype)
    else:
        shape = list(value.shape)
        shape[axis] = count
        rows = rng.normal(0.0, float(value.std()), shape).astype(value.dtype)
    return np.concatenate(
        [value.take(range(position), axis), rows, value.take(range(position, value.shape[axis]), axis)], axis
    )
