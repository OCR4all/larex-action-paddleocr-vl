# SPDX-License-Identifier: MIT
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from lxml import etree

NAMESPACE = 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2024-07-15'
LABEL_PATTERN = re.compile(r'[A-Za-z0-9_-]+')
INVALID_XML_CHARACTERS = re.compile('[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]')
REGION_ELEMENTS = {
    'TextRegion',
    'ImageRegion',
    'LineDrawingRegion',
    'GraphicRegion',
    'TableRegion',
    'ChartRegion',
    'SeparatorRegion',
    'MathsRegion',
    'ChemRegion',
    'MusicRegion',
    'AdvertRegion',
    'MapRegion',
    'NoiseRegion',
    'UnknownRegion',
    'CustomRegion',
}
TEXT_EQUIV_SUCCESSORS = {
    'TextLine': {'TextStyle', 'UserDefined', 'Labels'},
    'TextRegion': {'TextStyle'},
}

UNINDEXED = -1

Scope = Literal['PAGE', 'REGION', 'TEXT_LINE']
Point = tuple[int, int]
Grid = tuple[tuple[Point, ...], ...]


@dataclass(frozen=True)
class RegionKind:
    element: str
    type: str | None = None
    text: bool = True


@dataclass(frozen=True)
class PageImage:
    file_name: str
    width: int
    height: int


@dataclass(frozen=True)
class Line:
    outline: tuple[Point, ...]
    conf: float | None = None


@dataclass(frozen=True)
class TableCell:
    row: int
    column: int
    row_span: int
    column_span: int
    outline: tuple[Point, ...]
    lines: tuple[Line, ...] = ()
    conf: float | None = None


@dataclass(frozen=True)
class LayoutRegion:
    label: str
    outline: tuple[Point, ...]
    ordered: bool
    lines: tuple[Line, ...] = ()
    cells: tuple[TableCell, ...] = ()
    grid: Grid = ()
    conf: float | None = None


PARAGRAPH = RegionKind('TextRegion', 'paragraph')
HEADING = RegionKind('TextRegion', 'heading')
OTHER_TEXT = RegionKind('TextRegion', 'other')
IMAGE = RegionKind('ImageRegion', text=False)
MATHS = RegionKind('MathsRegion', text=False)

LABEL_KINDS = {
    'text': PARAGRAPH,
    'content': PARAGRAPH,
    'abstract': PARAGRAPH,
    'reference': PARAGRAPH,
    'reference_content': PARAGRAPH,
    'doc_title': HEADING,
    'paragraph_title': HEADING,
    'figure_title': RegionKind('TextRegion', 'caption'),
    'vision_footnote': RegionKind('TextRegion', 'footnote'),
    'footnote': RegionKind('TextRegion', 'footnote'),
    'header': RegionKind('TextRegion', 'header'),
    'footer': RegionKind('TextRegion', 'footer'),
    'number': RegionKind('TextRegion', 'page-number'),
    'aside_text': RegionKind('TextRegion', 'marginalia'),
    'display_formula': MATHS,
    'inline_formula': MATHS,
    'formula': MATHS,
    'image': IMAGE,
    'header_image': IMAGE,
    'footer_image': IMAGE,
    'chart': RegionKind('ChartRegion', text=False),
    'table': RegionKind('TableRegion', text=False),
    'seal': RegionKind('GraphicRegion', 'stamp', text=False),
}

SKIP_ORDER_LABELS = {
    'figure_title',
    'vision_footnote',
    'image',
    'chart',
    'header',
    'header_image',
    'footer',
    'footer_image',
    'footnote',
    'aside_text',
}


def layout_page_xml(regions: Sequence[LayoutRegion], image: PageImage, creator: str) -> bytes | None:
    if not regions:
        return None
    root, page = new_document(image, creator)
    ordered = [(f'r{index:04d}', region) for index, region in enumerate(regions, start=1) if region.ordered]
    if ordered:
        reading_order = etree.SubElement(page, tag('ReadingOrder'))
        group = etree.SubElement(reading_order, tag('OrderedGroup'), id='reading_order', caption='Reading order')
        for index, (region_id, region) in enumerate(ordered):
            if not region.cells:
                etree.SubElement(group, tag('RegionRefIndexed'), index=str(index), regionRef=region_id)
                continue
            cells = etree.SubElement(
                group, tag('OrderedGroupIndexed'), id=f'ro_{region_id}', index=str(index), regionRef=region_id
            )
            for cell_index in range(len(region.cells)):
                etree.SubElement(
                    cells, tag('RegionRefIndexed'), index=str(cell_index), regionRef=cell_id(region_id, cell_index)
                )
    for index, region in enumerate(regions, start=1):
        region_id = f'r{index:04d}'
        kind = region_kind(region.label)
        element = etree.SubElement(page, tag(kind.element), id=region_id)
        if kind.type:
            element.set('type', kind.type)
        if LABEL_PATTERN.fullmatch(region.label):
            element.set('custom', f'structure {{type:{region.label};}}')
        if region.grid:
            element.set('rows', str(len(region.grid) - 1))
            element.set('columns', str(len(region.grid[0]) - 1))
        add_coords(element, region.outline, region.conf)
        add_lines(element, region_id, region.lines)
        for cell_index, cell in enumerate(region.cells):
            add_cell(element, cell_id(region_id, cell_index), cell)
        if region.grid:
            grid = etree.SubElement(element, tag('Grid'))
            for row, points in enumerate(region.grid):
                etree.SubElement(grid, tag('GridPoints'), index=str(row), points=format_points(points))
    return serialize(root)


def cell_id(region_id: str, index: int) -> str:
    return f'{region_id}c{index + 1:03d}'


def add_cell(table: etree._Element, element_id: str, cell: TableCell) -> None:
    element = etree.SubElement(table, tag('TextRegion'), id=element_id)
    add_coords(element, cell.outline, cell.conf)
    roles = etree.SubElement(element, tag('Roles'))
    etree.SubElement(
        roles,
        tag('TableCellRole'),
        rowIndex=str(cell.row),
        columnIndex=str(cell.column),
        rowSpan=str(cell.row_span),
        colSpan=str(cell.column_span),
    )
    add_lines(element, element_id, cell.lines)


def add_lines(region: etree._Element, region_id: str, lines: Sequence[Line]) -> None:
    for line_index, line in enumerate(lines, start=1):
        text_line = etree.SubElement(region, tag('TextLine'), id=f'{region_id}l{line_index:03d}')
        add_coords(text_line, line.outline, line.conf)
        etree.SubElement(text_line, tag('Baseline'), points=format_points(baseline(line.outline)))


def add_coords(element: etree._Element, outline: Sequence[Point], conf: float | None) -> None:
    coords = etree.SubElement(element, tag('Coords'), points=format_points(outline))
    if conf is not None and math.isfinite(conf):
        coords.set('conf', format_conf(conf))


def region_kind(label: str) -> RegionKind:
    return LABEL_KINDS.get(label, OTHER_TEXT)


def layout_regions(boxes: Sequence[Mapping[str, Any]], width: int, height: int) -> list[LayoutRegion]:
    regions = []
    for box in boxes:
        outline = box_outline(box, width, height)
        if outline is None:
            continue
        label = str(box.get('label', ''))
        score = box.get('score')
        conf = float(score) if score is not None else None
        regions.append(LayoutRegion(label, tuple(outline), label not in SKIP_ORDER_LABELS, conf=conf))
    return regions


def box_outline(box: Mapping[str, Any], width: int, height: int) -> list[Point] | None:
    for key in ('polygon_points', 'quad'):
        if box.get(key) is None:
            continue
        try:
            points = np.asarray(box[key], dtype=float).reshape(-1, 2)
        except (TypeError, ValueError):
            continue
        outline = clean_outline(points, width, height)
        if outline is not None:
            return outline
    bbox = box.get('coordinate')
    if bbox is None or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in bbox)
    return clean_outline([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], width, height)


def baseline(outline: Sequence[Point]) -> list[Point]:
    if len(outline) == 4:
        return [outline[3], outline[2]]
    xs = [x for x, _ in outline]
    bottom = max(y for _, y in outline)
    return [(min(xs), bottom), (max(xs), bottom)]


def order_lines(lines: Iterable[Line]) -> list[Line]:
    return sorted(lines, key=lambda line: (sum(y for _, y in line.outline) / len(line.outline), line.outline[0][0]))


def new_document(image: PageImage, creator: str) -> tuple[etree._Element, etree._Element]:
    root = etree.Element(tag('PcGts'), nsmap={None: NAMESPACE})
    metadata = etree.SubElement(root, tag('Metadata'))
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    etree.SubElement(metadata, tag('Creator')).text = creator
    etree.SubElement(metadata, tag('Created')).text = now
    etree.SubElement(metadata, tag('LastChange')).text = now
    page = etree.SubElement(
        root,
        tag('Page'),
        imageFilename=clean_text(image.file_name) or 'page',
        imageWidth=str(image.width),
        imageHeight=str(image.height),
    )
    return root, page


def clean_outline(points: Iterable[Sequence[float]], width: int, height: int) -> list[Point] | None:
    outline: list[Point] = []
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        point = (min(max(round(x), 0), width - 1), min(max(round(y), 0), height - 1))
        if not outline or outline[-1] != point:
            outline.append(point)
    if len(outline) > 1 and outline[0] == outline[-1]:
        outline.pop()
    if len(outline) < 3 or polygon_area(outline) == 0:
        return None
    return outline


def polygon_area(points: Sequence[Point]) -> float:
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, [*points[1:], points[0]], strict=True))) / 2


def format_points(points: Iterable[Point]) -> str:
    return ' '.join(f'{x},{y}' for x, y in points)


def parse_points(value: str | None) -> list[tuple[float, float]]:
    if not value:
        return []
    points = []
    for pair in value.split():
        x, y = pair.split(',', 1)
        points.append((float(x), float(y)))
    return points


def clean_text(value: object) -> str:
    if value is None:
        return ''
    return INVALID_XML_CHARACTERS.sub('', str(value)).strip()


def parse_xml(content: bytes) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
    return etree.fromstring(content, parser=parser)


def serialize(root: etree._Element) -> bytes:
    return etree.tostring(root, encoding='utf-8', xml_declaration=True, pretty_print=True)


def page_size(root: etree._Element) -> tuple[int, int] | None:
    page = next((element for element in root.iter() if local_name(element) == 'Page'), None)
    if page is None:
        return None
    try:
        width, height = int(page.get('imageWidth', '')), int(page.get('imageHeight', ''))
    except ValueError:
        return None
    return (width, height) if width > 0 and height > 0 else None


def select_text_lines(root: etree._Element, scope: Scope, ids: Sequence[str]) -> list[etree._Element]:
    lines = [element for element in root.iter() if local_name(element) == 'TextLine']
    if scope == 'PAGE':
        return lines
    if scope == 'TEXT_LINE':
        by_id = {line.get('id'): line for line in lines}
        missing = [line_id for line_id in ids if line_id not in by_id]
        if missing:
            raise ValueError(f'Selected text lines are missing from PAGE XML: {", ".join(missing)}')
        return [by_id[line_id] for line_id in dict.fromkeys(ids)]

    regions = {
        element.get('id'): element
        for element in root.iter()
        if local_name(element) in REGION_ELEMENTS and element.get('id')
    }
    missing = [region_id for region_id in ids if region_id not in regions]
    if missing:
        raise ValueError(f'Selected regions are missing from PAGE XML: {", ".join(missing)}')
    selected = []
    for region_id in dict.fromkeys(ids):
        selected.extend(element for element in regions[region_id].iter() if local_name(element) == 'TextLine')
    return list(dict.fromkeys(selected))


def line_points(line: etree._Element) -> list[tuple[float, float]]:
    coords = child(line, 'Coords')
    return parse_points(coords.get('points') if coords is not None else None)


def set_line_text(line: etree._Element, text: str, index: int, conf: float | None = None) -> None:
    remove_text(line, index)
    for element in line.iter():
        if element is not line and local_name(element) in {'Word', 'Glyph'}:
            remove_text(element, index)
    if text:
        set_text(line, text, index, conf)


def update_region_text(region: etree._Element, index: int) -> None:
    texts = [line_text(line, index) for line in region if local_name(line) == 'TextLine']
    remove_text(region, index)
    if any(texts):
        set_text(region, '\n'.join(texts), index)


def line_text(line: etree._Element, index: int) -> str:
    equiv = next((item for item in text_equivs(line) if text_index(item) == index), None)
    unicode = child(equiv, 'Unicode') if equiv is not None else None
    if unicode is None:
        return ''
    return unicode.text or ''


def remove_text(element: etree._Element, index: int) -> None:
    for equiv in text_equivs(element):
        if text_index(equiv) == index:
            element.remove(equiv)


def set_text(element: etree._Element, text: str, index: int, conf: float | None = None) -> None:
    namespace = etree.QName(element).namespace
    equiv = etree.Element(f'{{{namespace}}}TextEquiv' if namespace else 'TextEquiv')
    if index >= 0:
        equiv.set('index', str(index))
    if conf is not None and math.isfinite(conf):
        equiv.set('conf', format_conf(conf))
    unicode = etree.SubElement(equiv, f'{{{namespace}}}Unicode' if namespace else 'Unicode')
    unicode.text = text
    successors = TEXT_EQUIV_SUCCESSORS.get(local_name(element), set())
    position = next(
        (
            position
            for position, item in enumerate(element)
            if local_name(item) in successors or (local_name(item) == 'TextEquiv' and text_index(item) > index)
        ),
        len(element),
    )
    element.insert(position, equiv)


def format_conf(conf: float) -> str:
    return f'{min(max(float(conf), 0.0), 1.0):.4f}'


def text_equivs(element: etree._Element) -> list[etree._Element]:
    return [item for item in element if local_name(item) == 'TextEquiv']


def text_index(equiv: etree._Element) -> int:
    try:
        index = int(equiv.get('index', ''))
    except ValueError:
        return UNINDEXED
    return max(index, UNINDEXED)


def parent_text_region(line: etree._Element) -> etree._Element | None:
    parent = line.getparent()
    return parent if parent is not None and local_name(parent) == 'TextRegion' else None


def child(element: etree._Element, name: str) -> etree._Element | None:
    return next((item for item in element if local_name(item) == name), None)


def local_name(element: etree._Element) -> str:
    if not isinstance(element.tag, str):
        return ''
    return etree.QName(element).localname


def tag(name: str) -> str:
    return f'{{{NAMESPACE}}}{name}'
