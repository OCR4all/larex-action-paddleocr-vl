# SPDX-License-Identifier: MIT
import pytest

from larex_action.evaluation import edit_distance, scores


@pytest.mark.parametrize(
    ('first', 'second', 'distance'),
    [('', '', 0), ('abc', 'abc', 0), ('abc', 'abd', 1), ('', 'ab', 2), ('kitten', 'sitting', 3)],
)
def test_edit_distance(first, second, distance):
    assert edit_distance(first, second) == distance


def test_scores_count_exact_lines_and_character_errors():
    result = scores(['abc', 'abd', ''], ['abc', 'abc', 'ab'])
    assert result.lines == 3
    assert result.accuracy == pytest.approx(1 / 3)
    assert result.cer == pytest.approx(3 / 8)
