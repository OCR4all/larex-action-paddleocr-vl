# SPDX-License-Identifier: MIT
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scores:
    lines: int
    accuracy: float
    cer: float


def edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for row, first_char in enumerate(first, start=1):
        current = [row]
        for column, second_char in enumerate(second, start=1):
            current.append(
                min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + (first_char != second_char))
            )
        previous = current
    return previous[-1]


def scores(predictions: Sequence[str], references: Sequence[str]) -> Scores:
    if not references:
        return Scores(0, 0.0, 0.0)
    exact = sum(prediction == reference for prediction, reference in zip(predictions, references, strict=True))
    errors = sum(
        edit_distance(prediction, reference) for prediction, reference in zip(predictions, references, strict=True)
    )
    characters = sum(len(reference) for reference in references)
    return Scores(len(references), exact / len(references), errors / max(characters, 1))


def main() -> None:
    import cv2

    from .models import RecognitionModel
    from .worker import PpocrRecognizer

    model_dir, model_name, labels, device, batch_size = sys.argv[1:6]
    base = Path(labels).parent
    entries = [line.split('\t', 1) for line in Path(labels).read_text(encoding='utf-8').split('\n') if line]
    images = [cv2.imread(str(base / path), cv2.IMREAD_COLOR) for path, _ in entries]
    model = RecognitionModel(
        value=model_name, label=model_name, kind='ppocr', model_name=model_name, model_dir=Path(model_dir)
    )
    recognizer = PpocrRecognizer(model, device or None, int(batch_size))
    predictions = [result.text for result in recognizer(images)]
    print(json.dumps(asdict(scores(predictions, [text for _, text in entries]))))


if __name__ == '__main__':
    main()
