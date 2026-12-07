# SPDX-License-Identifier: MIT
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2

from .engine import crop_polygon, decode_image, page_scale
from .page_xml import line_points, line_text, parse_xml, select_text_lines

LINE_HEIGHT = 48
MIN_LINE_WIDTH = 320
MAX_LINE_WIDTH = 2400
WIDTH_PERCENTILE = 0.95
SEQUENCE_STRIDE = 8
MIN_TEXT_LENGTH = 25
HOLDOUT_SHARE = 0.1
HOLDOUT_SEED = 1024


@dataclass(frozen=True)
class Sample:
    path: str
    text: str
    width: int
    height: int


@dataclass(frozen=True)
class PageSamples:
    samples: tuple[Sample, ...]
    lines: int


@dataclass(frozen=True)
class Shape:
    width: int
    max_text_length: int


def normalize_text(text: str | None) -> str:
    return ' '.join((text or '').split())


def page_samples(image: bytes, xml: bytes, text_index: int, directory: Path, prefix: str) -> PageSamples:
    decoded = decode_image(image)
    root = parse_xml(xml)
    scale = page_scale(root, decoded)
    lines = select_text_lines(root, 'PAGE', ())
    samples = []
    for number, line in enumerate(lines, start=1):
        text = normalize_text(line_text(line, text_index))
        if not text:
            continue
        crop = crop_polygon(decoded, line_points(line), scale)
        if crop is None:
            continue
        path = f'images/{prefix}_{number:04d}.png'
        if not cv2.imwrite(str(directory / path), crop):
            raise OSError(f'Could not write {path}')
        height, width = crop.shape[:2]
        samples.append(Sample(path, text, width, height))
    return PageSamples(tuple(samples), len(lines))


def holdout(samples: Sequence[Sample], share: float = HOLDOUT_SHARE) -> tuple[list[Sample], list[Sample]]:
    shuffled = list(samples)
    random.Random(HOLDOUT_SEED).shuffle(shuffled)
    count = min(max(1, round(len(shuffled) * share)), len(shuffled) - 1)
    return shuffled[count:], shuffled[:count]


def line_shape(samples: Iterable[Sample]) -> Shape:
    samples = list(samples)
    widths = sorted(LINE_HEIGHT * sample.width / sample.height for sample in samples)
    width = widths[min(len(widths) - 1, math.floor(WIDTH_PERCENTILE * len(widths)))] if widths else MIN_LINE_WIDTH
    width = min(max(math.ceil(width / SEQUENCE_STRIDE) * SEQUENCE_STRIDE, MIN_LINE_WIDTH), MAX_LINE_WIDTH)
    longest = max((len(sample.text) for sample in samples), default=0)
    return Shape(width, max(MIN_TEXT_LENGTH, min(longest, width // SEQUENCE_STRIDE)))


def fits(sample: Sample, shape: Shape) -> bool:
    return len(sample.text) <= shape.max_text_length


def character_dict(base: Sequence[str], texts: Iterable[str]) -> list[str]:
    known = set(base)
    added = sorted({char for text in texts for char in text if not char.isspace()} - known)
    return [*base, *added]


def read_dict(path: Path) -> list[str]:
    lines = path.read_text(encoding='utf-8').split('\n')
    return lines[:-1] if lines and not lines[-1] else lines


def write_dict(path: Path, characters: Sequence[str]) -> None:
    path.write_text(''.join(f'{char}\n' for char in characters), encoding='utf-8')


def write_labels(path: Path, samples: Iterable[Sample]) -> None:
    path.write_text(''.join(f'{sample.path}\t{sample.text}\n' for sample in samples), encoding='utf-8')
