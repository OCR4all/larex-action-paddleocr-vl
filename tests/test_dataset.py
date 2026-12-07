# SPDX-License-Identifier: MIT
import cv2
import numpy as np

from larex_action.dataset import (
    Sample,
    character_dict,
    fits,
    holdout,
    line_shape,
    page_samples,
    read_dict,
    write_dict,
    write_labels,
)


def encoded_image(width=400, height=200):
    _, encoded = cv2.imencode('.png', np.full((height, width, 3), 200, dtype=np.uint8))
    return encoded.tobytes()


def test_page_samples_cut_lines_with_text_at_the_index(tmp_path, lines_xml):
    (tmp_path / 'images').mkdir()
    result = page_samples(encoded_image(), lines_xml, 0, tmp_path, '00001')
    assert result.lines == 3
    assert [(sample.path, sample.text) for sample in result.samples] == [('images/00001_0001.png', 'truth line')]
    sample = result.samples[0]
    assert (sample.width, sample.height) == (361, 41)
    assert cv2.imread(str(tmp_path / sample.path)).shape == (41, 361, 3)


def test_page_samples_read_other_indices(tmp_path, lines_xml):
    (tmp_path / 'images').mkdir()
    result = page_samples(encoded_image(), lines_xml, 1, tmp_path, 'p')
    assert [sample.text for sample in result.samples] == ['old line', 'second']


def samples(count, text='abc', width=480, height=48):
    return [Sample(f'images/{number}.png', text, width, height) for number in range(count)]


def test_holdout_keeps_a_tenth_and_is_repeatable():
    lines = [Sample(f'{number}.png', str(number), 100, 10) for number in range(50)]
    train, val = holdout(lines)
    assert (len(train), len(val)) == (45, 5)
    assert holdout(lines) == (train, val)
    assert set(train) | set(val) == set(lines)
    assert [len(part) for part in holdout(lines[:2])] == [1, 1]


def test_line_shape_follows_wide_lines_within_bounds():
    assert line_shape(samples(20, width=960, height=48)).width == 960
    assert line_shape(samples(20, width=100, height=48)).width == 320
    assert line_shape(samples(20, width=10000, height=48)).width == 2400
    shape = line_shape([*samples(39), Sample('long.png', 'x' * 200, 960, 48)])
    assert shape.width == 480
    assert shape.max_text_length == 60


def test_line_shape_keeps_room_for_short_lines():
    shape = line_shape(samples(3, text='ab'))
    assert shape.max_text_length == 25
    assert fits(Sample('a.png', 'x' * 25, 480, 48), shape)
    assert not fits(Sample('a.png', 'x' * 26, 480, 48), shape)


def test_character_dict_appends_new_characters_without_whitespace():
    assert character_dict(['a', 'b'], ['ab ṡ', 'ſa\tb']) == ['a', 'b', 'ſ', 'ṡ']


def test_dict_files_round_trip_unusual_characters(tmp_path):
    characters = ['a', ' ', '\x1c', 'ß']
    write_dict(tmp_path / 'dict.txt', characters)
    assert read_dict(tmp_path / 'dict.txt') == characters


def test_label_files_are_tab_separated(tmp_path):
    write_labels(tmp_path / 'train.txt', [Sample('images/1.png', 'a b', 1, 1)])
    assert (tmp_path / 'train.txt').read_text() == 'images/1.png\ta b\n'
