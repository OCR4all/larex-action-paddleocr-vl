# SPDX-License-Identifier: MIT
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import cv2
import numpy as np

from .page_xml import (
    LayoutRegion,
    Line,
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
from .table import CellBox, table_structure

TABLE_LABEL = 'table'


class Detector(Protocol):
    def predict(self, input: Any, **kwargs: Any) -> list[Any]: ...


@dataclass(frozen=True)
class Recognition:
    text: str
    conf: float | None = None


LayoutModel = Callable[..., Iterable[Any]]
OverlapFilter = Callable[[dict[str, Any], str], dict[str, Any]]
TableCellDetector = Callable[[list[np.ndarray]], list[list[Mapping[str, Any]]]]
LineRecognizer = Callable[[list[np.ndarray]], list[Recognition]]


@dataclass(frozen=True)
class Models:
    recognizer: LineRecognizer | None = None
    layout: LayoutModel | None = None
    detector: Detector | None = None
    filter_overlaps: OverlapFilter | None = None
    table_cells: TableCellDetector | None = None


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
    regions = with_tables(models.table_cells, models.detector, image, regions)
    xml = layout_page_xml(regions, PageImage(file_name, width, height), creator)
    if xml is None:
        return None
    if not recognize or not any(region.lines or any(cell.lines for cell in region.cells) for region in regions):
        return xml
    return recognize_lines(models.recognizer, image, xml, 'PAGE', (), text_index)


def with_lines(detector: Detector, image: np.ndarray, regions: Sequence[LayoutRegion]) -> list[LayoutRegion]:
    text_indices = [index for index, region in enumerate(regions) if region_kind(region.label).text]
    detected = detect_lines(detector, image, [regions[index].outline for index in text_indices])
    result = list(regions)
    for index, lines in zip(text_indices, detected, strict=True):
        if lines is not None:
            result[index] = replace(regions[index], lines=tuple(lines) or (Line(regions[index].outline),))
    return result


def with_tables(
    table_cells: TableCellDetector, detector: Detector, image: np.ndarray, regions: Sequence[LayoutRegion]
) -> list[LayoutRegion]:
    height, width = image.shape[:2]
    table_indices = []
    crops = []
    for index, region in enumerate(regions):
        if region.label != TABLE_LABEL:
            continue
        crop = polygon_crop(image, region.outline, (1.0, 1.0))
        if crop is not None:
            table_indices.append(index)
            crops.append(crop)
    if not crops:
        return list(regions)

    detected = table_cells([crop.image for crop in crops])
    if len(detected) != len(crops):
        raise RuntimeError(f'The table cell detector returned {len(detected)} results for {len(crops)} tables.')

    result = list(regions)
    for index, crop, boxes in zip(table_indices, crops, detected, strict=True):
        structure = table_structure([cell_box(box, crop) for box in boxes], width, height)
        if structure is not None:
            result[index] = replace(
                regions[index], outline=structure.outline, cells=structure.cells, grid=structure.grid
            )

    tables = [index for index in table_indices if result[index].cells]
    outlines = [cell.outline for index in tables for cell in result[index].cells]
    detected_lines = iter(detect_lines(detector, image, outlines))
    for index in tables:
        cells = tuple(replace(cell, lines=tuple(next(detected_lines) or ())) for cell in result[index].cells)
        result[index] = replace(result[index], cells=cells)
    return result


def cell_box(box: Mapping[str, Any], crop: Crop) -> CellBox:
    left, top, right, bottom = (float(value) for value in box['coordinate'])
    return CellBox(left + crop.left, top + crop.top, right + crop.left, bottom + crop.top, float(box.get('score', 1.0)))


def detect_lines(detector: Detector, image: np.ndarray, outlines: Sequence[Sequence[Point]]) -> list[list[Line] | None]:
    height, width = image.shape[:2]
    crops = [polygon_crop(image, outline, (1.0, 1.0)) for outline in outlines]
    valid = [index for index, crop in enumerate(crops) if crop is not None]
    detected = detector.predict([crops[index].image for index in valid]) if valid else []
    if len(detected) != len(valid):
        raise RuntimeError(f'The line detector returned {len(detected)} results for {len(valid)} regions.')

    result: list[list[Line] | None] = [None] * len(outlines)
    for index, detection in zip(valid, detected, strict=True):
        crop = crops[index]
        detection = as_dict(detection)
        polygons = list(detection.get('dt_polys', []))
        scores = detection.get('dt_scores')
        scores = [float(score) for score in scores] if scores is not None else [None] * len(polygons)
        if len(scores) != len(polygons):
            raise RuntimeError(f'The line detector returned {len(scores)} scores for {len(polygons)} lines.')
        lines = []
        for polygon, score in zip(polygons, scores, strict=True):
            points = np.asarray(polygon, dtype=float).reshape(-1, 2) + (crop.left, crop.top)
            outline = clean_outline(points, width, height)
            if outline is not None:
                lines.append(Line(tuple(outline), score))
        result[index] = order_lines(lines)
    return result


def recognize_lines(
    recognizer: LineRecognizer,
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

    scale = page_scale(root, image)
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
        results = recognizer(crops)
        if len(results) != len(crops):
            raise RuntimeError(f'The recognizer returned {len(results)} results for {len(crops)} text lines.')
        for line, result in zip(recognized, results, strict=True):
            set_line_text(line, result.text, text_index, result.conf)

    regions = {id(region): region for line in lines if (region := parent_text_region(line)) is not None}
    for region in regions.values():
        update_region_text(region, text_index)
    return serialize(root)


def page_scale(root: Any, image: np.ndarray) -> tuple[float, float]:
    height, width = image.shape[:2]
    source_width, source_height = page_size(root) or (width, height)
    return width / source_width, height / source_height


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
