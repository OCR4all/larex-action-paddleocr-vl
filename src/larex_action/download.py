# SPDX-License-Identifier: MIT
from .config import env
from .models import official_models
from .worker import PipelineOptions, PpocrRecognizer, load_models


def main() -> None:
    models = load_models(
        PipelineOptions(
            version=env.PADDLEOCR_VL_VERSION,
            device='cpu',
            backend=env.PADDLEOCR_VL_BACKEND,
            server_url=env.PADDLEOCR_VL_SERVER_URL,
            line_detection_model=env.PADDLEOCR_LINE_DETECTION_MODEL,
        )
    )
    models.table_cells.load()
    for model in official_models():
        PpocrRecognizer(model, 'cpu', 1)
    print(f'PaddleOCR-VL {env.PADDLEOCR_VL_VERSION} and PP-OCRv6 recognition models are ready.')


if __name__ == '__main__':
    main()
