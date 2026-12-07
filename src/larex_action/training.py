# SPDX-License-Identifier: MIT
import asyncio
import contextlib
import copy
import json
import logging
import math
import os
import re
import shutil
import signal
import sys
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from larex_actions import ActionCancelled, ActionContext

from .config import env
from .dataset import (
    Sample,
    Shape,
    character_dict,
    fits,
    holdout,
    line_shape,
    page_samples,
    read_dict,
    write_dict,
    write_labels,
)
from .models import (
    DEFAULT_BASE_MODEL,
    METADATA_FILE,
    MODEL_NAME_PATTERN,
    TRAIN_CONFIG,
    TRAIN_DIR,
    TRAIN_WEIGHTS,
    RecognitionModel,
    custom_root,
    resolve,
    trainable_models,
)
from .runner import gpu_slot
from .weights import expand_classes

logger = logging.getLogger(__name__)

PRETRAINED_URL = (
    'https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/{name}_pretrained.pdparams'
)
OFFICIAL_CONFIG = 'configs/rec/PP-OCRv6/{name}.yml'
DICT_FILE = 'dict.txt'
MIN_TRAIN_LINES = 10
DEFAULT_EPOCHS = 50
MAX_EPOCHS = 1000
DEFAULT_LEARNING_RATE = 0.0002
MAX_LEARNING_RATE = 0.01
DEFAULT_TEXT_INDEX = 0
HEARTBEAT_SECONDS = 15
LOG_TAIL = 40
OUTPUT_LINE_LIMIT = 1 << 20
EPOCH_LINE = re.compile(r'epoch: \[(\d+)/(\d+)\]')
METRIC_LINE = re.compile(r'(cur|best) metric, acc: ([0-9.]+)')
DATASET_SHARE = 10
TRAINING_SHARE = 80


@dataclass(frozen=True)
class TrainingParameters:
    model_name: str
    base_model: RecognitionModel
    text_index: int
    epochs: int
    learning_rate: float


@dataclass(frozen=True)
class BaseFiles:
    config: Path
    characters: list[str]
    weights: Path | str


@dataclass
class TrainingProgress:
    epochs: int
    epoch: int = 0
    accuracy: float | None = None
    best_accuracy: float | None = None
    log: list[str] = field(default_factory=list)

    def read(self, line: str) -> None:
        if match := EPOCH_LINE.search(line):
            epoch = int(match.group(1))
            if epoch != self.epoch:
                self.epoch = epoch
                self.log.append(f'Epoch {epoch}/{self.epochs}')
        elif match := METRIC_LINE.search(line):
            value = float(match.group(2))
            if match.group(1) == 'cur':
                self.accuracy = value
            elif self.accuracy is not None:
                self.best_accuracy = value
                self.log.append(f'Validation accuracy {self.accuracy:.1%}, best {value:.1%}')
                self.accuracy = None

    @property
    def percent(self) -> int:
        return DATASET_SHARE + TRAINING_SHARE * min(max(self.epoch - 1, 0), self.epochs) // self.epochs

    @property
    def message(self) -> str:
        message = f'Training epoch {max(self.epoch, 1)}/{self.epochs}'
        if self.best_accuracy is not None:
            message += f', best validation accuracy {self.best_accuracy:.1%}'
        return message


def training_parameters(parameters: Mapping[str, Any]) -> TrainingParameters:
    name = parameters.get('modelName')
    if not isinstance(name, str) or not MODEL_NAME_PATTERN.fullmatch(name):
        raise ValueError('modelName must be 1 to 64 letters, digits, dots, hyphens or underscores')
    if (custom_root() / name).exists():
        raise ValueError(f'A model named {name!r} already exists')
    base_model = resolve(parameters.get('baseModel') or DEFAULT_BASE_MODEL, trainable_models())
    text_index = parameters.get('textIndex', DEFAULT_TEXT_INDEX)
    if isinstance(text_index, bool) or not isinstance(text_index, int) or text_index < -1:
        raise ValueError(f'textIndex must be an integer of at least -1, got {text_index!r}')
    epochs = parameters.get('epochs', DEFAULT_EPOCHS)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= MAX_EPOCHS:
        raise ValueError(f'epochs must be an integer between 1 and {MAX_EPOCHS}, got {epochs!r}')
    learning_rate = parameters.get('learningRate', DEFAULT_LEARNING_RATE)
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, int | float)
        or not 0 < learning_rate <= MAX_LEARNING_RATE
    ):
        raise ValueError(f'learningRate must be above 0 and at most {MAX_LEARNING_RATE}, got {learning_rate!r}')
    return TrainingParameters(name, base_model, text_index, epochs, float(learning_rate))


def base_files(model: RecognitionModel, source: Path, cache: Path) -> BaseFiles:
    if model.train_dir is not None:
        return BaseFiles(
            model.train_dir / TRAIN_CONFIG, read_dict(model.train_dir / DICT_FILE), model.train_dir / TRAIN_WEIGHTS
        )
    config = source / OFFICIAL_CONFIG.format(name=model.model_name)
    settings = yaml.safe_load(config.read_text(encoding='utf-8'))
    characters = read_dict(source / settings['Global']['character_dict_path'])
    return BaseFiles(config, characters, cache / f'{model.model_name}_pretrained.pdparams')


def download(url: str, target: Path) -> Path:
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f'.{target.name}.{os.getpid()}.part')
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as file:
            shutil.copyfileobj(response, file)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def training_config(
    base: Mapping[str, Any],
    work: Path,
    shape: Shape,
    epochs: int,
    learning_rate: float,
    steps_per_epoch: int,
    batch_size: int,
) -> dict[str, Any]:
    config = copy.deepcopy(dict(base))
    global_config = config['Global']
    global_config.update(
        {
            'epoch_num': epochs,
            'log_smooth_window': 20,
            'print_batch_step': max(1, min(10, steps_per_epoch)),
            'save_model_dir': str(work / 'output'),
            'save_epoch_step': epochs + 1,
            'eval_batch_step': [0, steps_per_epoch],
            'cal_metric_during_train': True,
            'pretrained_model': str(work / 'pretrained.pdparams'),
            'checkpoints': None,
            'save_inference_dir': None,
            'use_visualdl': False,
            'character_dict_path': str(work / DICT_FILE),
            'max_text_length': shape.max_text_length,
            'use_space_char': True,
            'distributed': False,
            'save_res_path': str(work / 'output' / 'predicts.txt'),
            'd2s_train_image_shape': [3, 48, shape.width],
            'uniform_output_enabled': False,
        }
    )
    global_config.pop('infer_img', None)
    lr = config['Optimizer']['lr']
    lr['learning_rate'] = learning_rate
    lr['warmup_epoch'] = min(2, max(0, epochs // 10))
    for head in config['Architecture']['Head'].get('head_list', []):
        if 'NRTRHead' in head:
            head['NRTRHead']['max_text_length'] = shape.max_text_length
    image_shape = [3, 48, shape.width]
    config['Train'] = {
        'dataset': {
            'name': 'SimpleDataSet',
            'data_dir': str(work),
            'label_file_list': [str(work / 'train.txt')],
            'transforms': [
                {'DecodeImage': {'img_mode': 'BGR', 'channel_first': False}},
                {'RecAug': None},
                {'MultiLabelEncode': {'gtc_encode': 'NRTRLabelEncode'}},
                {'RecResizeImg': {'image_shape': image_shape}},
                {'KeepKeys': {'keep_keys': ['image', 'label_ctc', 'label_gtc', 'length', 'valid_ratio']}},
            ],
        },
        'loader': {
            'shuffle': True,
            'batch_size_per_card': batch_size,
            'drop_last': False,
            'num_workers': 2,
            'use_shared_memory': False,
        },
    }
    config['Eval'] = {
        'dataset': {
            'name': 'SimpleDataSet',
            'data_dir': str(work),
            'label_file_list': [str(work / 'val.txt')],
            'transforms': [
                {'DecodeImage': {'img_mode': 'BGR', 'channel_first': False}},
                {'MultiLabelEncode': {'gtc_encode': 'NRTRLabelEncode'}},
                {'RecResizeImg': {'image_shape': image_shape}},
                {'KeepKeys': {'keep_keys': ['image', 'label_ctc', 'label_gtc', 'length', 'valid_ratio']}},
            ],
        },
        'loader': {
            'shuffle': False,
            'batch_size_per_card': batch_size,
            'drop_last': False,
            'num_workers': 2,
            'use_shared_memory': False,
        },
    }
    return config


def metadata(
    parameters: TrainingParameters,
    scores: Mapping[str, Any],
    train: int,
    val: int,
    characters: int,
    added: int,
    run_id: str,
    dataset_id: str | None,
) -> dict[str, Any]:
    return {
        'name': parameters.model_name,
        'baseModel': parameters.base_model.value,
        'createdAt': datetime.now(UTC).isoformat(timespec='seconds'),
        'accuracy': scores.get('accuracy'),
        'cer': scores.get('cer'),
        'trainLines': train,
        'valLines': val,
        'characters': characters,
        'addedCharacters': added,
        'epochs': parameters.epochs,
        'learningRate': parameters.learning_rate,
        'textIndex': parameters.text_index,
        'runId': run_id,
        'datasetId': dataset_id,
    }


async def run_process(
    name: str,
    args: list[str],
    cwd: Path,
    on_line: Callable[[str], None],
    heartbeat: Callable[[], Any],
    timeout: int | None,
) -> None:
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
        limit=OUTPUT_LINE_LIMIT,
    )
    tail: deque[str] = deque(maxlen=LOG_TAIL)
    deadline = time.monotonic() + timeout if timeout else math.inf
    next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
    try:
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'{name} did not finish within {timeout} seconds')
            if time.monotonic() >= next_heartbeat:
                await heartbeat()
                next_heartbeat = time.monotonic() + HEARTBEAT_SECONDS
            try:
                raw = await asyncio.wait_for(process.stdout.readline(), timeout=1)
            except TimeoutError:
                continue
            if not raw:
                break
            line = raw.decode('utf-8', errors='replace').rstrip()
            tail.append(line)
            logger.debug(line)
            on_line(line)
        code = await process.wait()
        if code != 0:
            details = '\n'.join(tail)
            raise RuntimeError(f'{name} exited with code {code}:\n{details}')
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()


async def prepare_dataset(
    ctx: ActionContext, action_input, parameters: TrainingParameters, work: Path
) -> tuple[list[Sample], list[Sample], list[str]]:
    (work / 'images').mkdir(parents=True)
    train: list[Sample] = []
    val: list[Sample] = []
    log: list[str] = []
    total = len(action_input.pages)
    for number, page in enumerate(action_input.pages, start=1):
        await ctx.heartbeat(
            progress_percent=DATASET_SHARE * (number - 1) // total,
            status_message=f'Cutting text lines from {page.name} ({number}/{total})',
            raise_on_cancel=True,
        )
        if not page.images or not page.xml:
            log.append(f'{page.name}: no image or PAGE XML, skipped')
            continue
        image = await ctx.download_bytes(page.images[0])
        xml = await ctx.download_bytes(page.xml[0])
        result = await asyncio.to_thread(page_samples, image, xml, parameters.text_index, work, f'{number:05d}')
        if not result.samples:
            log.append(f'{page.name}: no text lines with text at index {parameters.text_index}')
        (val if page.split == 'VAL' else train).extend(result.samples)
    return train, val, log


async def train_model(ctx: ActionContext) -> None:
    action_input = await ctx.pull_input()
    if action_input.kind != 'TRAINING':
        await ctx.fail(f'This endpoint trains models but received a {action_input.kind} run')
        return
    try:
        parameters = training_parameters(action_input.parameters)
    except ValueError as exc:
        await ctx.fail(str(exc))
        return

    root = Path(env.TRAINING_WORK_DIR)
    work = root / f'run-{action_input.run_id}'
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        await train_in(ctx, action_input, parameters, root, work)
    except (asyncio.CancelledError, ActionCancelled):
        logger.info('Training cancelled')
        raise
    except (RuntimeError, ValueError, OSError, TimeoutError) as exc:
        logger.error(str(exc))
        await ctx.fail(str(exc)[-4000:])
    except Exception:
        logger.exception('Unexpected training failure')
        await ctx.fail('Training failed')
    finally:
        shutil.rmtree(work, ignore_errors=True)


async def train_in(ctx: ActionContext, action_input, parameters: TrainingParameters, root: Path, work: Path) -> None:
    source = Path(env.TRAINING_SOURCE_DIR)
    train, val, log = await prepare_dataset(ctx, action_input, parameters, work)
    if not val and len(train) > MIN_TRAIN_LINES:
        train, val = holdout(train)
        log.append(f'No VAL split; holding out {len(val)} of {len(train) + len(val)} training lines for validation')
    shape = line_shape([*train, *val])
    dropped = [sample for sample in [*train, *val] if not fits(sample, shape)]
    train = [sample for sample in train if fits(sample, shape)]
    val = [sample for sample in val if fits(sample, shape)]
    if dropped:
        log.append(f'Skipped {len(dropped)} lines longer than {shape.max_text_length} characters')
    if len(train) < MIN_TRAIN_LINES or not val:
        raise ValueError(
            f'Training needs at least {MIN_TRAIN_LINES} training lines and one validation line with text at index '
            f'{parameters.text_index}; found {len(train)} and {len(val)}'
        )
    write_labels(work / 'train.txt', train)
    write_labels(work / 'val.txt', val)

    files = base_files(parameters.base_model, source, root / 'pretrained')
    characters = character_dict(files.characters, (sample.text for sample in [*train, *val]))
    added = len(characters) - len(files.characters)
    write_dict(work / DICT_FILE, characters)
    log.append(
        f'{len(train)} training and {len(val)} validation lines, line width {shape.width} px, {added} new characters'
    )
    await ctx.heartbeat(
        progress_percent=DATASET_SHARE,
        status_message=f'Preparing {parameters.base_model.label}',
        log='\n'.join(log),
        raise_on_cancel=True,
    )

    weights = files.weights
    if parameters.base_model.train_dir is None:
        weights = await asyncio.to_thread(
            download, PRETRAINED_URL.format(name=parameters.base_model.model_name), Path(weights)
        )
    await asyncio.to_thread(expand_classes, Path(weights), work / 'pretrained.pdparams', len(files.characters), added)

    batch_size = env.TRAINING_BATCH_SIZE
    steps_per_epoch = max(1, math.ceil(len(train) / batch_size))
    base_config = yaml.safe_load(files.config.read_text(encoding='utf-8'))
    config = training_config(
        base_config, work, shape, parameters.epochs, parameters.learning_rate, steps_per_epoch, batch_size
    )
    config_path = work / TRAIN_CONFIG
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')

    progress = TrainingProgress(parameters.epochs)

    async def heartbeat() -> None:
        lines, progress.log = progress.log, []
        await ctx.heartbeat(
            progress_percent=progress.percent,
            status_message=progress.message,
            log='\n'.join(lines) or None,
            raise_on_cancel=True,
        )

    await run_process(
        'Training',
        [sys.executable, '-m', 'larex_action.ppocr_train', str(source), '-c', str(config_path)],
        source,
        progress.read,
        heartbeat,
        env.TRAINING_TIMEOUT,
    )
    await heartbeat()
    best = work / 'output' / TRAIN_WEIGHTS
    if not best.is_file():
        raise RuntimeError('Training finished without saving a model')

    staged = work / 'staged'
    inference = staged / 'inference'
    await ctx.heartbeat(
        progress_percent=DATASET_SHARE + TRAINING_SHARE, status_message='Exporting the model', raise_on_cancel=True
    )
    await run_process(
        'Export',
        [
            sys.executable,
            str(source / 'tools' / 'export_model.py'),
            '-c',
            str(config_path),
            '-o',
            f'Global.pretrained_model={best.with_suffix("")}',
            f'Global.save_inference_dir={inference}',
        ],
        source,
        lambda line: None,
        lambda: ctx.heartbeat(raise_on_cancel=True),
        env.TRAINING_TIMEOUT,
    )
    model_name = config['Global']['model_name']

    await ctx.heartbeat(status_message='Measuring accuracy on the validation lines', raise_on_cancel=True)
    output: list[str] = []
    await run_process(
        'Evaluation',
        [
            sys.executable,
            '-m',
            'larex_action.evaluation',
            str(inference),
            model_name,
            str(work / 'val.txt'),
            env.PADDLEOCR_DEVICE or '',
            str(env.PADDLEOCR_RECOGNITION_BATCH_SIZE),
        ],
        work,
        output.append,
        lambda: ctx.heartbeat(raise_on_cancel=True),
        env.TRAINING_TIMEOUT,
    )
    scores = json.loads(next(line for line in reversed(output) if line.startswith('{')))

    train_dir = staged / TRAIN_DIR
    train_dir.mkdir()
    shutil.copy2(best, train_dir / TRAIN_WEIGHTS)
    shutil.copy2(work / DICT_FILE, train_dir / DICT_FILE)
    shutil.copy2(config_path, train_dir / TRAIN_CONFIG)
    details = metadata(
        parameters, scores, len(train), len(val), len(characters), added, action_input.run_id, action_input.dataset_id
    )
    (staged / METADATA_FILE).write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')

    target = custom_root() / parameters.model_name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise RuntimeError(f'A model named {parameters.model_name!r} was published while training')
    staged.rename(target)

    message = (
        f'Published {parameters.model_name}: {scores["accuracy"]:.1%} of {scores["lines"]} validation lines '
        f'exact, CER {scores["cer"]:.2%}'
    )
    logger.info(message)
    await ctx.complete(message=message)


async def training_runner(ctx: ActionContext) -> None:
    async with gpu_slot(ctx):
        await train_model(ctx)
