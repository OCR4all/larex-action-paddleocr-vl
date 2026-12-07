# SPDX-License-Identifier: MIT
import sys
from pathlib import Path

import pytest
import yaml

from larex_action import training
from larex_action.config import env
from larex_action.dataset import Shape
from larex_action.models import VL_MODEL

ROOT = Path(__file__).parents[1]
DEFINITION = yaml.safe_load((ROOT / 'training.yml').read_text())
ACTION = yaml.safe_load((ROOT / 'action.yml').read_text())
BASE_CONFIG = {
    'Global': {'model_name': 'PP-OCRv6_small_rec', 'max_text_length': 25, 'infer_img': 'doc/word.jpg'},
    'Optimizer': {'lr': {'name': 'Cosine', 'learning_rate': 0.0005, 'warmup_epoch': 5}},
    'Architecture': {
        'Head': {
            'name': 'MultiHead',
            'head_list': [{'CTCHead': {}}, {'NRTRHead': {'nrtr_dim': 384, 'max_text_length': 25}}],
        }
    },
    'Train': {'dataset': {'name': 'MultiScaleDataSet'}, 'sampler': {'name': 'MultiScaleSampler'}},
    'Eval': {},
}


@pytest.fixture(autouse=True)
def custom(tmp_path, monkeypatch):
    monkeypatch.setattr(env, 'PADDLEOCR_CUSTOM_MODEL_DIR', str(tmp_path))
    return tmp_path


def test_defaults_match_the_definition():
    parameters = training.training_parameters({'modelName': 'register'})
    defaults = DEFINITION['parameters']
    assert parameters.base_model.value == defaults['baseModel']['default']
    assert parameters.text_index == defaults['textIndex']['default']
    assert parameters.epochs == defaults['epochs']['default']
    assert parameters.learning_rate == defaults['learningRate']['default']


def test_definitions_use_the_providers():
    assert DEFINITION['parameters']['baseModel']['allowedValues']['provider'] == 'trainableModels'
    assert ACTION['parameters']['recognitionModel']['allowedValues']['provider'] == 'recognitionModels'
    assert ACTION['parameters']['recognitionModel']['default'] == VL_MODEL
    assert DEFINITION['endpoint']['auth'] == ACTION['endpoint']['auth']
    assert DEFINITION['endpoint']['url'].endswith('/training/dispatch')


@pytest.mark.parametrize(
    ('parameters', 'message'),
    [
        ({}, 'modelName'),
        ({'modelName': '../escape'}, 'modelName'),
        ({'modelName': 'existing'}, 'already exists'),
        ({'modelName': 'new', 'baseModel': 'paddleocr-vl'}, 'Unknown model'),
        ({'modelName': 'new', 'epochs': 0}, 'epochs'),
        ({'modelName': 'new', 'epochs': 2.5}, 'epochs'),
        ({'modelName': 'new', 'learningRate': 0}, 'learningRate'),
        ({'modelName': 'new', 'textIndex': -2}, 'textIndex'),
    ],
)
def test_invalid_parameters_are_rejected(custom, parameters, message):
    (custom / 'existing').mkdir()
    with pytest.raises(ValueError, match=message):
        training.training_parameters(parameters)


def test_training_config_trains_on_full_lines(tmp_path):
    config = training.training_config(BASE_CONFIG, tmp_path, Shape(960, 80), 30, 0.0001, 12, 16)
    assert BASE_CONFIG['Global']['max_text_length'] == 25
    assert config['Global']['model_name'] == 'PP-OCRv6_small_rec'
    assert config['Global']['max_text_length'] == 80
    assert config['Global']['eval_batch_step'] == [0, 12]
    assert config['Global']['distributed'] is False
    assert config['Global']['character_dict_path'] == str(tmp_path / 'dict.txt')
    assert config['Global']['pretrained_model'] == str(tmp_path / 'pretrained.pdparams')
    assert 'infer_img' not in config['Global']
    assert config['Optimizer']['lr'] == {'name': 'Cosine', 'learning_rate': 0.0001, 'warmup_epoch': 2}
    assert config['Architecture']['Head']['head_list'][1]['NRTRHead']['max_text_length'] == 80
    assert 'sampler' not in config['Train']
    train = config['Train']['dataset']
    assert train['name'] == 'SimpleDataSet'
    assert train['label_file_list'] == [str(tmp_path / 'train.txt')]
    assert {'RecResizeImg': {'image_shape': [3, 48, 960]}} in train['transforms']
    assert {'RecAug': None} in train['transforms']
    assert {'RecResizeImg': {'image_shape': [3, 48, 960]}} in config['Eval']['dataset']['transforms']
    assert config['Eval']['dataset']['label_file_list'] == [str(tmp_path / 'val.txt')]


def test_progress_reads_epochs_and_metrics():
    progress = training.TrainingProgress(10)
    progress.read('[2026/12/06 10:00:00] ppocr INFO: epoch: [3/10], global_step: 30, lr: 0.0002, acc: 0.1')
    progress.read('[2026/12/06 10:00:01] ppocr INFO: cur metric, acc: 0.6249, norm_edit_dis: 0.9, fps: 100')
    progress.read('[2026/12/06 10:00:01] ppocr INFO: best metric, acc: 0.6249, norm_edit_dis: 0.9, best_epoch: 3')
    progress.read('[2026/12/06 10:00:09] ppocr INFO: best metric, acc: 0.6249, norm_edit_dis: 0.9, best_epoch: 3')
    assert progress.epoch == 3
    assert progress.percent == 26
    assert progress.message == 'Training epoch 3/10, best validation accuracy 62.5%'
    assert progress.log == ['Epoch 3/10', 'Validation accuracy 62.5%, best 62.5%']


async def test_run_process_reports_output_and_failures(tmp_path):
    lines = []
    beats = []

    async def heartbeat():
        beats.append(True)

    await training.run_process(
        'Echo', [sys.executable, '-c', 'print("one"); print("two")'], tmp_path, lines.append, heartbeat, None
    )
    assert lines == ['one', 'two']
    with pytest.raises(RuntimeError, match='Fail exited with code 3:\nbroken'):
        await training.run_process(
            'Fail',
            [sys.executable, '-c', 'print("broken"); raise SystemExit(3)'],
            tmp_path,
            lines.append,
            heartbeat,
            None,
        )


async def test_run_process_stops_at_the_timeout(tmp_path):
    async def heartbeat():
        return None

    with pytest.raises(TimeoutError, match='Sleep did not finish within 1 seconds'):
        await training.run_process(
            'Sleep', [sys.executable, '-c', 'import time; time.sleep(30)'], tmp_path, print, heartbeat, 1
        )


async def test_training_endpoint_rejects_processing_runs():
    from conftest import FakeContext

    ctx = FakeContext([], parameters={'modelName': 'register'})
    await training.training_runner(ctx)
    assert 'received a PROCESSING run' in ctx.failed
