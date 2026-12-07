# SPDX-License-Identifier: MIT
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from .config import env

VL_MODEL = 'paddleocr-vl'
CUSTOM_PREFIX = 'custom/'
OFFICIAL_RECOGNIZERS = {
    'PP-OCRv6_small_rec': 'PP-OCRv6 small',
    'PP-OCRv6_medium_rec': 'PP-OCRv6 medium',
    'PP-OCRv6_tiny_rec': 'PP-OCRv6 tiny',
}
DEFAULT_BASE_MODEL = 'PP-OCRv6_small_rec'
MODEL_NAME_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
INFERENCE_CONFIG = 'inference.yml'
METADATA_FILE = 'metadata.json'
TRAIN_DIR = 'train'
TRAIN_WEIGHTS = 'best_accuracy.pdparams'
TRAIN_CONFIG = 'config.yml'


@dataclass(frozen=True)
class RecognitionModel:
    value: str
    label: str
    kind: Literal['vl', 'ppocr']
    model_name: str | None = None
    model_dir: Path | None = None
    train_dir: Path | None = None

    @property
    def trainable(self) -> bool:
        if self.kind != 'ppocr':
            return False
        if self.model_dir is None:
            return True
        return self.train_dir is not None and (self.train_dir / TRAIN_WEIGHTS).is_file()


def custom_root() -> Path:
    return Path(env.PADDLEOCR_CUSTOM_MODEL_DIR)


def inference_dir(folder: Path) -> Path | None:
    for candidate in (folder, folder / 'inference'):
        if (candidate / INFERENCE_CONFIG).is_file():
            return candidate
    return None


def custom_model(folder: Path) -> RecognitionModel | None:
    if folder.name.startswith('.') or not MODEL_NAME_PATTERN.fullmatch(folder.name) or not folder.is_dir():
        return None
    model_dir = inference_dir(folder)
    if model_dir is None:
        return None
    try:
        config = yaml.safe_load((model_dir / INFERENCE_CONFIG).read_text(encoding='utf-8')) or {}
        model_name = config['Global']['model_name']
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        return None
    if not isinstance(model_name, str) or not model_name:
        return None
    train_dir = folder / TRAIN_DIR
    return RecognitionModel(
        value=CUSTOM_PREFIX + folder.name,
        label=custom_label(folder),
        kind='ppocr',
        model_name=model_name,
        model_dir=model_dir,
        train_dir=train_dir if (train_dir / TRAIN_CONFIG).is_file() else None,
    )


def custom_label(folder: Path) -> str:
    try:
        metadata = json.loads((folder / METADATA_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return f'{folder.name} (custom)'
    details = [str(metadata.get('baseModel') or 'custom')]
    accuracy = metadata.get('accuracy')
    if isinstance(accuracy, int | float):
        details.append(f'{accuracy:.1%} line accuracy')
    return f'{folder.name} ({", ".join(details)})'


def custom_models() -> list[RecognitionModel]:
    root = custom_root()
    if not root.is_dir():
        return []
    models = (custom_model(folder) for folder in sorted(root.iterdir(), key=lambda path: path.name.lower()))
    return [model for model in models if model is not None]


def official_models() -> list[RecognitionModel]:
    return [
        RecognitionModel(value=name, label=f'{label} (official)', kind='ppocr', model_name=name)
        for name, label in OFFICIAL_RECOGNIZERS.items()
    ]


def vl_model() -> RecognitionModel:
    return RecognitionModel(value=VL_MODEL, label='PaddleOCR-VL', kind='vl')


def recognition_models() -> list[RecognitionModel]:
    return [vl_model(), *official_models(), *custom_models()]


def trainable_models() -> list[RecognitionModel]:
    return [model for model in [*official_models(), *custom_models()] if model.trainable]


def resolve(value: object, models: list[RecognitionModel]) -> RecognitionModel:
    for model in models:
        if model.value == value:
            return model
    raise ValueError(f'Unknown model {value!r}')


def resolve_recognition_model(value: object) -> RecognitionModel:
    if value == VL_MODEL:
        return vl_model()
    return resolve(value, recognition_models())


def recognition_model_choices() -> list[dict[str, object]]:
    return [
        {'value': model.value, 'label': model.label, 'default': model.value == VL_MODEL}
        for model in recognition_models()
    ]


def trainable_model_choices() -> list[dict[str, object]]:
    return [
        {'value': model.value, 'label': model.label, 'default': model.value == DEFAULT_BASE_MODEL}
        for model in trainable_models()
    ]
