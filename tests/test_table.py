# SPDX-License-Identifier: MIT
from larex_action.table import CellBox, table_structure


def cells(structure):
    return [(cell.row, cell.column, cell.row_span, cell.column_span) for cell in structure.cells]


def test_cells_get_rows_columns_and_spans():
    structure = table_structure(
        [
            CellBox(10, 10, 190, 30),
            CellBox(11, 31, 70, 60),
            CellBox(69, 29, 131, 61),
            CellBox(129, 30, 190, 60),
        ],
        200,
        100,
    )
    assert cells(structure) == [(0, 0, 1, 3), (1, 0, 1, 1), (1, 1, 1, 1), (1, 2, 1, 1)]
    assert structure.grid == (
        ((10, 10), (70, 10), (130, 10), (190, 10)),
        ((10, 30), (70, 30), (130, 30), (190, 30)),
        ((11, 60), (70, 60), (130, 60), (190, 60)),
    )
    assert structure.cells[0].outline == (
        (10, 10),
        (70, 10),
        (130, 10),
        (190, 10),
        (190, 30),
        (130, 30),
        (70, 30),
        (10, 30),
    )
    assert structure.outline[0] == (10, 10)


def test_overlapping_cells_keep_the_more_confident_one():
    structure = table_structure(
        [CellBox(0, 0, 50, 20, 0.9), CellBox(50, 0, 100, 20, 0.9), CellBox(0, 0, 100, 20, 0.5)], 200, 100
    )
    assert cells(structure) == [(0, 0, 1, 1), (0, 1, 1, 1)]
    assert [cell.conf for cell in structure.cells] == [0.9, 0.9]


def test_uncovered_positions_get_empty_cells():
    structure = table_structure([CellBox(0, 0, 50, 20), CellBox(50, 0, 100, 20), CellBox(0, 20, 50, 40)], 200, 100)
    assert cells(structure) == [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]
    assert structure.cells[-1].outline == ((50, 20), (100, 20), (100, 40), (50, 40))
    assert [cell.conf for cell in structure.cells] == [1.0, 1.0, 1.0, None]


def test_no_cells_means_no_structure():
    assert table_structure([], 200, 100) is None
    assert table_structure([CellBox(5, 5, 5, 20)], 200, 100) is None
