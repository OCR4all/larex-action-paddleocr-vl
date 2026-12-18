# SPDX-License-Identifier: MIT
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from .page_xml import Grid, Point, TableCell, clean_outline

EDGE_TOLERANCE = 0.25


@dataclass(frozen=True)
class CellBox:
    left: float
    top: float
    right: float
    bottom: float
    score: float = 1.0


@dataclass(frozen=True)
class TableStructure:
    grid: Grid
    cells: tuple[TableCell, ...]
    outline: tuple[Point, ...]


def table_structure(boxes: Sequence[CellBox], width: int, height: int) -> TableStructure | None:
    boxes = [box for box in boxes if box.right > box.left and box.bottom > box.top]
    if not boxes:
        return None
    columns = boundaries([value for box in boxes for value in (box.left, box.right)], [b.right - b.left for b in boxes])
    rows = boundaries([value for box in boxes for value in (box.top, box.bottom)], [b.bottom - b.top for b in boxes])
    if len(columns) < 2 or len(rows) < 2:
        return None

    taken: set[tuple[int, int]] = set()
    spans: list[tuple[int, int, int, int, float | None]] = []
    corners: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for box in sorted(boxes, key=lambda box: -box.score):
        first_column, last_column = nearest(columns, box.left), nearest(columns, box.right)
        first_row, last_row = nearest(rows, box.top), nearest(rows, box.bottom)
        if last_column <= first_column or last_row <= first_row:
            continue
        slots = {(row, column) for row in range(first_row, last_row) for column in range(first_column, last_column)}
        if slots & taken:
            continue
        taken |= slots
        spans.append((first_row, first_column, last_row, last_column, box.score))
        for row, y in ((first_row, box.top), (last_row, box.bottom)):
            for column, x in ((first_column, box.left), (last_column, box.right)):
                corners.setdefault((row, column), []).append((x, y))
    for row in range(len(rows) - 1):
        for column in range(len(columns) - 1):
            if (row, column) not in taken:
                spans.append((row, column, row + 1, column + 1, None))

    grid = tuple(
        tuple(
            grid_node(corners.get((row, column)), columns[column], y, width, height) for column in range(len(columns))
        )
        for row, y in enumerate(rows)
    )
    cells = []
    for first_row, first_column, last_row, last_column, conf in sorted(spans, key=lambda span: span[:4]):
        outline = clean_outline(span_outline(grid, first_row, first_column, last_row, last_column), width, height)
        if outline is not None:
            cells.append(
                TableCell(
                    first_row,
                    first_column,
                    last_row - first_row,
                    last_column - first_column,
                    tuple(outline),
                    conf=conf,
                )
            )
    outline = clean_outline(span_outline(grid, 0, 0, len(rows) - 1, len(columns) - 1), width, height)
    if not cells or outline is None:
        return None
    return TableStructure(grid, tuple(cells), tuple(outline))


def boundaries(values: Sequence[float], sizes: Sequence[float]) -> list[float]:
    tolerance = EDGE_TOLERANCE * median(sizes)
    clusters: list[list[float]] = []
    for value in sorted(values):
        if clusters and value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [sum(cluster) / len(cluster) for cluster in clusters]


def nearest(values: Sequence[float], value: float) -> int:
    return min(range(len(values)), key=lambda index: abs(values[index] - value))


def grid_node(points: list[tuple[float, float]] | None, x: float, y: float, width: int, height: int) -> Point:
    if points:
        x = sum(point[0] for point in points) / len(points)
        y = sum(point[1] for point in points) / len(points)
    return min(max(round(x), 0), width - 1), min(max(round(y), 0), height - 1)


def span_outline(grid: Grid, first_row: int, first_column: int, last_row: int, last_column: int) -> list[Point]:
    top = [grid[first_row][column] for column in range(first_column, last_column + 1)]
    right = [grid[row][last_column] for row in range(first_row + 1, last_row + 1)]
    bottom = [grid[last_row][column] for column in range(last_column - 1, first_column - 1, -1)]
    left = [grid[row][first_column] for row in range(last_row - 1, first_row, -1)]
    return top + right + bottom + left
