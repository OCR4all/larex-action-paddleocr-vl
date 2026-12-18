# SPDX-License-Identifier: MIT
import logging
from dataclasses import dataclass
from importlib.metadata import version
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Literal

from .config import PipelineVersion, VlBackend, env
from .models import RecognitionModel, vl_model
from .page_xml import Scope

if TYPE_CHECKING:
    from .engine import Recognition

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if env.ACTION_DEBUG else logging.INFO)

Task = Literal['layout', 'regions', 'lines']

LINE_MAX_NEW_TOKENS = 256
TABLE_CELL_THRESHOLD = 0.3
TABLE_CELL_MODELS = {
    'wired_table': 'RT-DETR-L_wired_table_cell_det',
    'wireless_table': 'RT-DETR-L_wireless_table_cell_det',
}


@dataclass(frozen=True)
class PipelineOptions:
    version: PipelineVersion
    device: str | None
    backend: VlBackend
    server_url: str | None
    line_detection_model: str
    task: Task = 'layout'
    recognition_model: RecognitionModel = vl_model()
    recognition_batch_size: int = 16

    @property
    def creator(self) -> str:
        parts = [f'PaddleOCR-VL {self.version.removeprefix("v")}'] if self.uses_layout or self.uses_vl else []
        if self.task != 'regions' and self.recognition_model.kind == 'ppocr':
            parts.append(self.recognition_model.label)
        return f'{" + ".join(parts)} (paddleocr {version("paddleocr")})'

    @property
    def uses_layout(self) -> bool:
        return self.task in ('layout', 'regions')

    @property
    def uses_vl(self) -> bool:
        return self.task != 'regions' and self.recognition_model.kind == 'vl'


@dataclass
class WorkerRequest:
    """Inputs for the worker process"""

    task: Task
    image: bytes
    file_name: str
    xml: bytes | None = None
    scope: Scope = 'PAGE'
    ids: tuple[str, ...] = ()
    layout_threshold: float = 0.3
    text_index: int = 1


@dataclass
class WorkerResponse:
    """Worker outputs on success"""

    xml: bytes | None


@dataclass
class WorkerStatus:
    """Status message from the worker"""

    type: Literal['loaded', 'error']
    message: str | None = None


def _send(connection: Connection, message: object) -> bool:
    """Send a message to the parent. Returns False if the parent is gone."""
    try:
        connection.send(message)
    except OSError:
        logger.warning(f'Could not send {type(message).__name__} to parent')
        return False
    return True


def load_pipeline(options: PipelineOptions):
    from paddleocr import PaddleOCRVL

    kwargs = {
        'pipeline_version': options.version,
        'use_doc_orientation_classify': False,
        'use_doc_unwarping': False,
        'vl_rec_backend': options.backend,
    }
    if options.device:
        kwargs['device'] = options.device
    if options.server_url:
        kwargs['vl_rec_server_url'] = options.server_url
    return PaddleOCRVL(**kwargs)


class VlRecognizer:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, crops):
        from .engine import Recognition, result_text

        results = self.pipeline.predict(
            crops,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_layout_detection=False,
            prompt_label='ocr',
            max_new_tokens=LINE_MAX_NEW_TOKENS,
        )
        return [Recognition(result_text(result)) for result in results]


class PpocrRecognizer:
    def __init__(self, model: RecognitionModel, device: str | None, batch_size: int):
        from paddleocr import TextRecognition

        kwargs = {'model_name': model.model_name}
        if model.model_dir is not None:
            kwargs['model_dir'] = str(model.model_dir)
        if device:
            kwargs['device'] = device
        self.predictor = TextRecognition(**kwargs)
        self.batch_size = batch_size

    def __call__(self, crops):
        from .engine import as_dict

        results = self.predictor.predict(crops, batch_size=self.batch_size)
        return [recognition(as_dict(result)) for result in results]


def recognition(result) -> 'Recognition':
    from .engine import Recognition

    text = ' '.join(str(result.get('rec_text') or '').split())
    score = result.get('rec_score')
    return Recognition(text, float(score) if score is not None else None)


class TableCells:
    def __init__(self, device: str | None):
        self.device = device
        self.models = None

    def load(self):
        if self.models is None:
            from paddleocr import TableCellsDetection, TableClassification

            kwargs = {'device': self.device} if self.device else {}
            detectors = {
                kind: TableCellsDetection(model_name=model, **kwargs) for kind, model in TABLE_CELL_MODELS.items()
            }
            self.models = TableClassification(**kwargs), detectors
        return self.models

    def __call__(self, crops):
        from .engine import as_dict

        classifier, detectors = self.load()
        results = []
        for crop in crops:
            kind = as_dict(classifier.predict([crop])[0])['label_names'][0]
            detection = detectors[kind].predict([crop], threshold=TABLE_CELL_THRESHOLD)[0]
            results.append(list(as_dict(detection).get('boxes') or []))
        return results


def load_models(options: PipelineOptions):
    from .engine import Models

    pipeline = load_pipeline(options) if options.uses_layout or options.uses_vl else None
    recognizer = None
    if options.uses_vl:
        recognizer = VlRecognizer(pipeline)
    elif options.task != 'regions':
        recognizer = PpocrRecognizer(options.recognition_model, options.device, options.recognition_batch_size)
    if not options.uses_layout:
        return Models(recognizer=recognizer)

    from paddleocr import TextDetection
    from paddlex.inference.pipelines.paddleocr_vl.utils import filter_overlap_boxes

    detector_kwargs = {'model_name': options.line_detection_model}
    if options.device:
        detector_kwargs['device'] = options.device
    return Models(
        recognizer=recognizer,
        layout=pipeline.paddlex_pipeline.layout_det_model,
        detector=TextDetection(**detector_kwargs),
        filter_overlaps=filter_overlap_boxes,
        table_cells=TableCells(options.device),
    )


def process(models, request: WorkerRequest, creator: str) -> WorkerResponse:
    from .engine import analyse_layout, decode_image, recognize_lines

    image = decode_image(request.image)
    if request.task in ('layout', 'regions'):
        xml = analyse_layout(
            models,
            image,
            request.file_name,
            request.layout_threshold,
            request.text_index,
            creator,
            recognize=request.task == 'layout',
        )
        return WorkerResponse(xml)
    if request.xml is None:
        raise ValueError('Text recognition needs PAGE XML with text lines.')
    lines = recognize_lines(models.recognizer, image, request.xml, request.scope, request.ids, request.text_index)
    return WorkerResponse(lines)


def worker(connection: Connection, options: PipelineOptions) -> None:
    """
    Process-isolated action worker.

    Protocol:
    1. Send exactly one `WorkerStatus` after startup: 'loaded', or 'error' followed by exit if loading failed.
    2. For every request (`request = connection.recv()`), send exactly one `WorkerResponse`
       or `WorkerStatus('error', ...)` (`connection.send(obj)`).
    3. Exit when `None` is received or the parent closes the pipe.
    """
    logger.debug('Initialize worker')

    with connection:
        try:
            models = load_models(options)
            creator = options.creator
        except Exception as exc:
            logger.exception('Failed to load worker')
            _send(connection, WorkerStatus('error', f'{type(exc).__name__} {exc}'))
            return

        if not _send(connection, WorkerStatus('loaded')):
            return

        while True:
            try:
                request = connection.recv()
            except (EOFError, OSError):
                logger.debug('Parent closed pipe; shutting down worker')
                break
            if request is None:
                logger.debug('Parent sent shutdown signal; shutting down worker')
                break

            try:
                if not isinstance(request, WorkerRequest):
                    raise TypeError(f'Unexpected request: {type(request).__name__}')
                connection.send(process(models, request, creator))

            except Exception as exc:
                logger.exception('Failed to process element')
                if not _send(connection, WorkerStatus('error', f'{type(exc).__name__} {exc}')):
                    break

    logger.info('Worker stopped successfully')
