# SPDX-License-Identifier: MIT
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import cv2
import numpy as np

from .page_xml import (
    LayoutRegion,
    PageImage,
    Point,
    Scope,
    clean_outline,
    clean_text,
    layout_page_xml,
    layout_regions,
    line_points,
    order_lines,
    page_size,
    parent_text_region,
    parse_xml,
    region_kind,
    select_text_lines,
    serialize,
    set_line_text,
    update_region_text,
)

LINE_MAX_NEW_TOKENS = 256


class Pipeline(Protocol):
    def predict(self, input: Any, **kwargs: Any) -> list[Any]: ...


class Detector(Protocol):
    def predict(self, input: Any, **kwargs: Any) -> list[Any]: ...


LayoutModel = Callable[..., Iterable[Any]]
OverlapFilter = Callable[[dict[str, Any], str], dict[str, Any]]


@dataclass(frozen=True)
class Models:
    pipeline: Pipeline
    layout: LayoutModel
    detector: Detector
    filter_overlaps: OverlapFilter


@dataclass(frozen=True)
class Crop:
    image: np.ndarray
    left: int
    top: int


def decode_image(content: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('The page image could not be decoded.')
    return image


def analyse_layout(
    models: Models,
    image: np.ndarray,
    file_name: str,
    layout_threshold: float,
    text_index: int,
    creator: str,
    recognize: bool = True,
) -> bytes | None:
    height, width = image.shape[:2]
    results = list(models.layout(image, threshold=layout_threshold, filter_overlap_boxes=False))
    if len(results) != 1:
        raise RuntimeError(f'The layout model returned {len(results)} results for one page.')
    boxes = models.filter_overlaps(as_dict(results[0]), 'auto').get('boxes') or []
    regions = with_lines(models.detector, image, layout_regions(boxes, width, height))
    xml = layout_page_xml(regions, PageImage(file_name, width, height), creator)
    if xml is None:
        return None
    if not recognize or not any(region.lines for region in regions):
        return xml
    return recognize_lines(models.pipeline, image, xml, 'PAGE', (), text_index)


def with_lines(detector: Detector, image: np.ndarray, regions: Sequence[LayoutRegion]) -> list[LayoutRegion]:
    height, width = image.shape[:2]
    text_indices = []
    crops = []
    for index, region in enumerate(regions):
        if not region_kind(region.label).text:
            continue
        crop = polygon_crop(image, region.outline, (1.0, 1.0))
        if crop is not None:
            text_indices.append(index)
            crops.append(crop)

    detected = detector.predict([crop.image for crop in crops]) if crops else []
    if len(detected) != len(crops):
        raise RuntimeError(f'The line detector returned {len(detected)} results for {len(crops)} regions.')

    result = list(regions)
    for index, crop, detection in zip(text_indices, crops, detected, strict=True):
        lines = []
        for polygon in as_dict(detection).get('dt_polys', []):
            points = np.asarray(polygon, dtype=float).reshape(-1, 2) + (crop.left, crop.top)
            outline = clean_outline(points, width, height)
            if outline is not None:
                lines.append(outline)
        result[index] = replace(regions[index], lines=tuple(order_lines(lines)) or (regions[index].outline,))
    return result


def recognize_lines(
    pipeline: Pipeline,
    image: np.ndarray,
    xml: bytes,
    scope: Scope,
    ids: Sequence[str],
    text_index: int,
) -> bytes:
    root = parse_xml(xml)
    lines = select_text_lines(root, scope, ids)
    if not lines:
        raise ValueError('The page has no text lines to recognize. Run a line segmentation Action first.')

    height, width = image.shape[:2]
    source_width, source_height = page_size(root) or (width, height)
    scale = (width / source_width, height / source_height)

    crops = []
    recognized = []
    for line in lines:
        crop = crop_polygon(image, line_points(line), scale)
        if crop is None:
            set_line_text(line, '', text_index)
            continue
        crops.append(crop)
        recognized.append(line)

    if crops:
        results = pipeline.predict(
            crops,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_layout_detection=False,
            prompt_label='ocr',
            max_new_tokens=LINE_MAX_NEW_TOKENS,
        )
        if len(results) != len(crops):
            raise RuntimeError(f'PaddleOCR-VL returned {len(results)} results for {len(crops)} text lines.')
        for line, result in zip(recognized, results, strict=True):
            set_line_text(line, result_text(result), text_index)

    regions = {id(region): region for line in lines if (region := parent_text_region(line)) is not None}
    for region in regions.values():
        update_region_text(region, text_index)
    return serialize(root)


def crop_polygon(
    image: np.ndarray,
    points: Sequence[tuple[float, float]],
    scale: tuple[float, float],
) -> np.ndarray | None:
    crop = polygon_crop(image, points, scale)
    return crop.image if crop is not None else None


def polygon_crop(
    image: np.ndarray,
    points: Sequence[tuple[float, float]] | Sequence[Point],
    scale: tuple[float, float],
) -> Crop | None:
    if len(points) < 3:
        return None
    height, width = image.shape[:2]
    polygon = np.asarray(points, dtype=np.float64) * np.asarray(scale)
    left = max(0, int(np.floor(polygon[:, 0].min())))
    top = max(0, int(np.floor(polygon[:, 1].min())))
    right = min(width, int(np.ceil(polygon[:, 0].max())) + 1)
    bottom = min(height, int(np.ceil(polygon[:, 1].max())) + 1)
    if right - left < 2 or bottom - top < 2:
        return None
    crop = image[top:bottom, left:right].copy()
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon - (left, top)).astype(np.int32)], 1)
    crop[mask == 0] = 255
    return Crop(crop, left, top)


def as_dict(result: Any) -> Mapping[str, Any]:
    if hasattr(result, 'json') and not isinstance(result, Mapping):
        return result.json['res']
    return result


def result_blocks(result: Any) -> list[Mapping[str, Any]]:
    data = result.json['res'] if hasattr(result, 'json') else result
    return list(data.get('parsing_res_list') or [])


def result_text(result: Any) -> str:
    texts = (clean_text(block.get('block_content')) for block in result_blocks(result))
    return ' '.join(' '.join(texts).split())
