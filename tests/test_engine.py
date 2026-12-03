# SPDX-License-Identifier: MIT
import cv2
import numpy as np
import pytest
from conftest import NAMESPACES, valid_tree

from larex_action.engine import (
    LINE_MAX_NEW_TOKENS,
    Models,
    analyse_layout,
    crop_polygon,
    decode_image,
    recognize_lines,
)


class FakeResult:
    def __init__(self, blocks):
        self.json = {'res': {'parsing_res_list': blocks}}


class FakePipeline:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, input, **kwargs):
        self.calls.append((input, kwargs))
        count = len(input) if isinstance(input, list) else 1
        return [FakeResult(blocks) for blocks in self.results[:count]]


def image(width=200, height=100):
    return np.full((height, width, 3), 128, dtype=np.uint8)


def find(tree, path):
    return tree.xpath(path, namespaces=NAMESPACES)


def test_decode_image_reads_encoded_bytes():
    _, encoded = cv2.imencode('.png', image(30, 20))
    assert decode_image(encoded.tobytes()).shape == (20, 30, 3)


def test_decode_image_rejects_garbage():
    with pytest.raises(ValueError, match='decoded'):
        decode_image(b'not an image')


class FakeLayout:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = []

    def __call__(self, image, **kwargs):
        self.calls.append(kwargs)
        yield {'boxes': self.boxes}


class FakeDetector:
    def __init__(self, polys):
        self.polys = polys
        self.inputs = []

    def predict(self, crops):
        self.inputs.append(crops)
        return [{'dt_polys': np.asarray(polys).reshape(-1, 4, 2)} for polys in self.polys[: len(crops)]]


def keep_boxes(result, shape_mode):
    assert shape_mode == 'auto'
    return {'boxes': [box for box in result['boxes'] if box['label'] != 'overlap']}


def models(boxes, polys, texts):
    return Models(FakePipeline(texts), FakeLayout(boxes), FakeDetector(polys), keep_boxes)


def layout_box(label, coordinate):
    return {'label': label, 'coordinate': coordinate}


def test_layout_detects_lines_per_text_region_and_reads_them():
    page_models = models(
        [
            layout_box('header', [0, 0, 200, 8]),
            layout_box('overlap', [0, 0, 10, 10]),
            layout_box('text', [10, 20, 190, 60]),
            layout_box('image', [10, 70, 100, 95]),
        ],
        [
            [],
            [[[0, 22], [180, 22], [180, 38], [0, 38]], [[0, 2], [180, 2], [180, 18], [0, 18]]],
        ],
        [[{'block_content': 'Header'}], [{'block_content': 'first'}], [{'block_content': 'second'}]],
    )
    tree = valid_tree(analyse_layout(page_models, image(), 'page.png', 0.4, 0, 'creator'))
    assert page_models.layout.calls == [{'threshold': 0.4, 'filter_overlap_boxes': False}]
    assert [crop.shape[:2] for crop in page_models.detector.inputs[0]] == [(9, 200), (41, 181)]
    assert find(tree, '//pc:TextRegion[@id="r0001"]/pc:TextLine/pc:Coords/@points') == ['0,0 199,0 199,8 0,8']
    assert find(tree, '//pc:TextRegion[@id="r0002"]/pc:TextLine/pc:Coords/@points') == [
        '10,22 190,22 190,38 10,38',
        '10,42 190,42 190,58 10,58',
    ]
    assert find(tree, '//pc:TextLine/pc:TextEquiv[@index="0"]/pc:Unicode/text()') == ['Header', 'first', 'second']
    assert find(tree, '//pc:TextRegion[@id="r0002"]/pc:TextEquiv/pc:Unicode/text()') == ['first\nsecond']
    assert not find(tree, '//pc:ImageRegion/pc:TextLine')
    _, kwargs = page_models.pipeline.calls[0]
    assert kwargs['max_new_tokens'] == LINE_MAX_NEW_TOKENS


def test_layout_without_text_regions_skips_recognition():
    page_models = models([layout_box('image', [10, 10, 100, 90])], [], [])
    tree = valid_tree(analyse_layout(page_models, image(), 'page.png', 0.3, 1, 'creator'))
    assert find(tree, '//pc:ImageRegion/@id') == ['r0001']
    assert page_models.pipeline.calls == []
    assert page_models.detector.inputs == []


def test_layout_without_regions_returns_nothing():
    assert analyse_layout(models([], [], []), image(), 'page.png', 0.3, 1, 'creator') is None


def test_recognize_lines_writes_line_and_region_text(lines_xml):
    pipeline = FakePipeline(
        [
            [{'block_content': ' first \n line '}],
            [{'block_content': 'second'}, {'block_content': 'part'}],
            [],
        ]
    )
    tree = valid_tree(recognize_lines(pipeline, image(400, 200), lines_xml, 'PAGE', (), 1))
    assert find(tree, '//pc:TextLine/pc:TextEquiv[@index="1"]/pc:Unicode/text()') == ['first line', 'second part']
    assert find(tree, '//pc:TextEquiv[@index="0"]/pc:Unicode/text()') == ['truth', 'truth line', 'truth line']
    assert not find(tree, '//pc:TextLine[@id="r2l1"]/pc:TextEquiv | //pc:TextRegion[@id="r2"]/pc:TextEquiv')
    assert find(tree, '//pc:TextRegion/pc:TextEquiv[@index="1"]/pc:Unicode/text()') == ['first line\nsecond part']
    crops, kwargs = pipeline.calls[0]
    assert kwargs['use_layout_detection'] is False
    assert kwargs['prompt_label'] == 'ocr'
    assert crops[0].shape == (41, 361, 3)


def test_recognize_only_selected_lines(lines_xml):
    pipeline = FakePipeline([[{'block_content': 'heading'}]])
    tree = valid_tree(recognize_lines(pipeline, image(), lines_xml, 'TEXT_LINE', ['r2l1'], 3))
    assert find(tree, '//pc:TextLine[@id="r2l1"]/pc:TextEquiv[@index="3"]/pc:Unicode/text()') == ['heading']
    assert find(tree, '//pc:TextLine[@id="r1l1"]/pc:TextEquiv[@index="1"]/pc:Unicode/text()') == ['old line']
    assert find(tree, '//pc:TextRegion[@id="r2"]/pc:TextEquiv[@index="3"]/pc:Unicode/text()') == ['heading']


def test_recognize_lines_needs_lines():
    xml = b'<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2024-07-15"><Page/></PcGts>'
    with pytest.raises(ValueError, match='line segmentation'):
        recognize_lines(FakePipeline([]), image(), xml, 'PAGE', (), 1)


def test_recognize_lines_rejects_missing_results(lines_xml):
    with pytest.raises(RuntimeError, match='1 results for 3 text lines'):
        recognize_lines(FakePipeline([[]]), image(), lines_xml, 'PAGE', (), 1)


def test_crop_masks_outside_the_polygon():
    source = np.zeros((100, 100, 3), dtype=np.uint8)
    crop = crop_polygon(source, [(10, 10), (50, 10), (10, 50)], (1.0, 1.0))
    assert crop.shape == (41, 41, 3)
    assert crop[1, 1].tolist() == [0, 0, 0]
    assert crop[39, 39].tolist() == [255, 255, 255]


def test_crop_scales_page_coordinates():
    crop = crop_polygon(image(400, 200), [(10, 10), (50, 10), (50, 20), (10, 20)], (2.0, 2.0))
    assert crop.shape == (21, 81, 3)


@pytest.mark.parametrize('points', [[], [(1, 1), (5, 5)], [(500, 500), (600, 500), (600, 600)]])
def test_crop_rejects_unusable_polygons(points):
    assert crop_polygon(image(), points, (1.0, 1.0)) is None


def test_regions_mode_skips_recognition():
    page_models = models([layout_box('text', [10, 20, 190, 60])], [[[[0, 2], [180, 2], [180, 18], [0, 18]]]], [])
    tree = valid_tree(analyse_layout(page_models, image(), 'page.png', 0.3, 1, 'creator', recognize=False))
    assert find(tree, '//pc:TextLine/pc:Baseline/@points')
    assert not find(tree, '//pc:TextEquiv')
    assert page_models.pipeline.calls == []
