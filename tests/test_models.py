# SPDX-License-Identifier: MIT
import json

import pytest

from larex_action import models
from larex_action.config import env


def write_model(folder, model_name='PP-OCRv6_small_rec', nested=True, trained=False, metadata=None):
    inference = folder / 'inference' if nested else folder
    inference.mkdir(parents=True)
    (inference / 'inference.yml').write_text(f'Global:\n  model_name: {model_name}\n')
    if trained:
        train = folder / 'train'
        train.mkdir()
        (train / 'config.yml').write_text('Global: {}\n')
        (train / 'best_accuracy.pdparams').write_bytes(b'weights')
    if metadata is not None:
        (folder / 'metadata.json').write_text(json.dumps(metadata))


@pytest.fixture
def custom(tmp_path, monkeypatch):
    monkeypatch.setattr(env, 'PADDLEOCR_CUSTOM_MODEL_DIR', str(tmp_path))
    write_model(tmp_path / 'hye-small', model_name='PP-OCRv6_small_rec')
    write_model(
        tmp_path / 'Register',
        nested=False,
        trained=True,
        metadata={'baseModel': 'PP-OCRv6_small_rec', 'accuracy': 0.8125},
    )
    write_model(tmp_path / '.staging')
    write_model(tmp_path / 'bad name')
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'broken' / 'inference').mkdir(parents=True)
    (tmp_path / 'broken' / 'inference' / 'inference.yml').write_text('Global: [')
    return tmp_path


def test_recognition_choices_list_vl_official_and_custom_models(custom):
    choices = models.recognition_model_choices()
    assert [choice['value'] for choice in choices] == [
        'paddleocr-vl',
        'PP-OCRv6_small_rec',
        'PP-OCRv6_medium_rec',
        'PP-OCRv6_tiny_rec',
        'custom/hye-small',
        'custom/Register',
    ]
    assert [choice['value'] for choice in choices if choice['default']] == ['paddleocr-vl']
    labels = {choice['value']: choice['label'] for choice in choices}
    assert labels['custom/hye-small'] == 'hye-small (custom)'
    assert labels['custom/Register'] == 'Register (PP-OCRv6_small_rec, 81.2% line accuracy)'


def test_custom_models_point_at_their_inference_folder(custom):
    hye = models.resolve_recognition_model('custom/hye-small')
    assert (hye.kind, hye.model_name, hye.model_dir) == (
        'ppocr',
        'PP-OCRv6_small_rec',
        custom / 'hye-small' / 'inference',
    )
    assert not hye.trainable
    register = models.resolve_recognition_model('custom/Register')
    assert register.model_dir == custom / 'Register'
    assert register.trainable


def test_only_models_with_training_weights_are_trainable(custom):
    choices = models.trainable_model_choices()
    assert [choice['value'] for choice in choices] == [
        'PP-OCRv6_small_rec',
        'PP-OCRv6_medium_rec',
        'PP-OCRv6_tiny_rec',
        'custom/Register',
    ]
    assert [choice['value'] for choice in choices if choice['default']] == ['PP-OCRv6_small_rec']


@pytest.mark.parametrize(
    'value', ['custom/missing', 'custom/../hye-small', 'custom/.staging', 'custom/broken', 'tesseract']
)
def test_unknown_models_are_rejected(custom, value):
    with pytest.raises(ValueError, match='Unknown model'):
        models.resolve_recognition_model(value)


def test_missing_custom_folder_lists_no_custom_models(tmp_path, monkeypatch):
    monkeypatch.setattr(env, 'PADDLEOCR_CUSTOM_MODEL_DIR', str(tmp_path / 'missing'))
    assert models.custom_models() == []
    assert models.resolve_recognition_model('paddleocr-vl').kind == 'vl'
