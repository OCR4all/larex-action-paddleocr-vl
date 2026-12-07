# SPDX-License-Identifier: MIT
import asyncio
from functools import cached_property
from typing import Literal

from pydantic import PositiveInt
from pydantic_settings import BaseSettings

PipelineVersion = Literal['v1.6', 'v1.8']
VlBackend = Literal[
    'native',
    'vllm-server',
    'sglang-server',
    'fastdeploy-server',
    'mlx-vlm-server',
    'llama-cpp-server',
]


class Settings(BaseSettings):
    LAREX_PROCESSOR_ID: str
    LAREX_DISPATCH_HMAC_SECRET: str
    LAREX_ALLOWED_CALLBACK_ORIGINS: list[str]
    LAREX_ROUTE_PREFIXES: list[str] = []
    LAREX_SDK_TRANSPORT_DEBUG: bool = False

    ACTION_DEBUG: bool = False
    ACTION_MAX_CONCURRENT_RUNS: PositiveInt = 1
    ACTION_LOADING_TIMEOUT: PositiveInt | None = 600
    ACTION_PROCESSING_TIMEOUT: PositiveInt | None = None
    ACTION_TIMEOUT_MODE: Literal['fail_action', 'fail_page'] = 'fail_page'

    PADDLEOCR_VL_VERSION: PipelineVersion = 'v1.6'
    PADDLEOCR_DEVICE: str | None = None
    PADDLEOCR_VL_BACKEND: VlBackend = 'native'
    PADDLEOCR_VL_SERVER_URL: str | None = None
    PADDLEOCR_LINE_DETECTION_MODEL: str = 'PP-OCRv6_medium_det'
    PADDLEOCR_RECOGNITION_BATCH_SIZE: PositiveInt = 16
    PADDLEOCR_CUSTOM_MODEL_DIR: str = '/models/custom'

    TRAINING_PROCESSOR_ID: str | None = None
    TRAINING_WORK_DIR: str = '/models/.training'
    TRAINING_SOURCE_DIR: str = '/opt/PaddleOCR'
    TRAINING_TIMEOUT: PositiveInt | None = None
    TRAINING_BATCH_SIZE: PositiveInt = 16

    @cached_property
    def RUN_SEMAPHORE(self) -> asyncio.Semaphore:
        return asyncio.Semaphore(self.ACTION_MAX_CONCURRENT_RUNS)


env = Settings()
