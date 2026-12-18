# SPDX-License-Identifier: MIT
import numpy as np
import pytest
from conftest import NAMESPACES, valid_tree
from lxml import etree

from larex_action.page_xml import (
    LayoutRegion,
    Line,
    PageImage,
    baseline,
    box_outline,
    clean_text,
    layout_page_xml,
    layout_regions,
    order_lines,
    parse_xml,
    select_text_lines,
    serialize,
    set_line_text,
    update_region_text,
)

IMAGE = PageImage('scan 1.png', 200, 100)
SQUARE = ((10, 10), (50, 10), (50, 40), (10, 40))


def box(label, coordinate=(10, 10, 50, 40), **extra):
    return {'label': label, 'coordinate': list(coordinate)} | extra


def regions(*boxes):
    return layout_regions(list(boxes), IMAGE.width, IMAGE.height)


def build(*items):
    content = layout_page_xml(list(items), IMAGE, 'PaddleOCR-VL 1.6 (paddleocr 3.8.0)')
    return valid_tree(content) if content is not None else None


def find(tree, path):
    return tree.xpath(path, namespaces=NAMESPACES)


def test_layout_document_metadata():
    tree = build(*regions(box('text')))
    page = find(tree, '//pc:Page')[0]
    assert find(tree, '//pc:Creator/text()') == ['PaddleOCR-VL 1.6 (paddleocr 3.8.0)']
    assert (page.get('imageFilename'), page.get('imageWidth'), page.get('imageHeight')) == ('scan 1.png', '200', '100')


def test_labels_map_to_page_regions():
    tree = build(
        *regions(
            box('doc_title'),
            box('text'),
            box('aside_text'),
            box('number'),
            box('image'),
            box('table'),
            box('display_formula'),
            box('chart'),
            box('seal'),
            box('unknown_label'),
        )
    )
    elements = find(tree, '//pc:Page/*[pc:Coords]')
    assert [(etree.QName(element).localname, element.get('type')) for element in elements] == [
        ('TextRegion', 'heading'),
        ('TextRegion', 'paragraph'),
        ('TextRegion', 'marginalia'),
        ('TextRegion', 'page-number'),
        ('ImageRegion', None),
        ('TableRegion', None),
        ('MathsRegion', None),
        ('ChartRegion', None),
        ('GraphicRegion', 'stamp'),
        ('TextRegion', 'other'),
    ]


def test_paddleocr_label_is_kept_in_custom():
    tree = build(*regions(box('reference_content'), box('bad label;')))
    assert find(tree, '//pc:TextRegion/@custom') == ['structure {type:reference_content;}']


def test_reading_order_skips_page_furniture():
    tree = build(*regions(box('header'), box('text'), box('image'), box('paragraph_title')))
    references = find(tree, '//pc:ReadingOrder/pc:OrderedGroup/pc:RegionRefIndexed')
    assert [(reference.get('index'), reference.get('regionRef')) for reference in references] == [
        ('0', 'r0002'),
        ('1', 'r0004'),
    ]


def test_no_reading_order_without_ordered_regions():
    tree = build(*regions(box('image')))
    assert not find(tree, '//pc:ReadingOrder')


def test_lines_get_ids_coords_and_baselines():
    line = ((12, 12), (48, 12), (48, 20), (12, 20))
    tree = build(LayoutRegion('text', SQUARE, True, (Line(line), Line(SQUARE))))
    lines = find(tree, '//pc:TextRegion/pc:TextLine')
    assert [element.get('id') for element in lines] == ['r0001l001', 'r0001l002']
    assert find(tree, '//pc:TextLine[@id="r0001l001"]/pc:Coords/@points') == ['12,12 48,12 48,20 12,20']
    assert find(tree, '//pc:TextLine[@id="r0001l001"]/pc:Baseline/@points') == ['12,20 48,20']


def test_detection_scores_become_coords_confidence():
    line = ((12, 12), (48, 12), (48, 20), (12, 20))
    [region] = regions(box('text', score=np.float32(0.87654)))
    tree = build(LayoutRegion('text', SQUARE, True, (Line(line, 0.5), Line(SQUARE)), conf=region.conf))
    assert find(tree, '//pc:TextRegion/pc:Coords/@conf') == ['0.8765']
    assert find(tree, '//pc:TextLine/pc:Coords/@conf') == ['0.5000']
    assert not find(tree, '//pc:TextLine[@id="r0001l002"]/pc:Coords/@conf')


def test_regions_without_score_have_no_confidence():
    assert not find(build(*regions(box('text'))), '//@conf')


def test_baseline_of_a_polygon_is_its_bottom_edge():
    assert baseline([(0, 0), (10, 2), (20, 0), (20, 8), (0, 9)]) == [(0, 9), (20, 9)]


def test_lines_are_ordered_top_to_bottom():
    lower = ((0, 30), (10, 30), (10, 40), (0, 40))
    upper = ((5, 0), (10, 0), (10, 10), (5, 10))
    left = ((0, 0), (4, 0), (4, 10), (0, 10))
    lines = [Line(lower), Line(upper), Line(left)]
    assert order_lines(lines) == [lines[2], lines[1], lines[0]]


def test_polygon_is_preferred_over_quad_and_bbox():
    polygon = [np.array([12, 11]), np.array([60, 11]), np.array([60, 30]), np.array([30, 45]), np.array([12, 30])]
    [region] = regions(box('text', polygon_points=polygon, quad=[0, 0, 5, 0, 5, 5, 0, 5]))
    assert region.outline == ((12, 11), (60, 11), (60, 30), (30, 45), (12, 30))


def test_quad_is_used_without_polygon():
    [region] = regions(box('text', quad=np.array([[10.4, 10], [80, 12], [79, 40], [10, 38]])))
    assert region.outline == ((10, 10), (80, 12), (79, 40), (10, 38))


def test_degenerate_polygon_falls_back_to_bbox():
    assert box_outline(box('text', polygon_points=[[1, 1], [2, 2], [3, 3]]), 200, 100) == list(SQUARE)


def test_outline_is_clamped_to_the_image():
    assert box_outline(box('text', coordinate=(-5, -5, 500, 500)), 200, 100) == [(0, 0), (199, 0), (199, 99), (0, 99)]


def test_boxes_without_area_are_dropped():
    assert regions(box('text', coordinate=(5, 5, 5, 50)), box('text', coordinate=(1, 1, 1, 1))) == []
    assert build() is None


def test_invalid_xml_characters_are_removed():
    assert clean_text(' Ä\x00b\x1fc \n') == 'Äbc'


def test_select_lines_for_page_region_and_line_scopes(lines_xml):
    root = parse_xml(lines_xml)
    assert [line.get('id') for line in select_text_lines(root, 'PAGE', ())] == ['r1l1', 'r1l2', 'r2l1']
    assert [line.get('id') for line in select_text_lines(root, 'REGION', ['r2'])] == ['r2l1']
    assert [line.get('id') for line in select_text_lines(root, 'TEXT_LINE', ['r1l2', 'r1l2'])] == ['r1l2']


@pytest.mark.parametrize(('scope', 'ids'), [('REGION', ['missing']), ('TEXT_LINE', ['r1l1', 'missing'])])
def test_missing_selection_is_rejected(lines_xml, scope, ids):
    with pytest.raises(ValueError, match='missing'):
        select_text_lines(parse_xml(lines_xml), scope, ids)


def texts(element, path='pc:TextEquiv'):
    return [(equiv.get('index'), equiv.findtext('pc:Unicode', namespaces=NAMESPACES)) for equiv in find(element, path)]


def test_line_text_replaces_only_its_index(lines_xml):
    root = parse_xml(lines_xml)
    line, second, _ = select_text_lines(root, 'PAGE', ())
    set_line_text(line, 'new line', 1)
    update_region_text(line.getparent(), 1)
    tree = valid_tree(serialize(root))
    assert [etree.QName(element).localname for element in line] == [
        'Coords',
        'Baseline',
        'Word',
        'TextEquiv',
        'TextEquiv',
        'TextStyle',
    ]
    assert texts(line) == [('0', 'truth line'), ('1', 'new line')]
    assert texts(tree, '//pc:Word/pc:TextEquiv') == [('0', 'truth')]
    assert texts(tree, '//pc:TextRegion[@id="r1"]/pc:TextEquiv') == [('0', 'truth line'), ('1', 'new line\nsecond')]
    assert texts(second) == [('1', 'second')]


def test_new_index_is_inserted_in_order(lines_xml):
    root = parse_xml(lines_xml)
    line, _, _ = select_text_lines(root, 'PAGE', ())
    set_line_text(line, 'unindexed', -1)
    set_line_text(line, 'third', 2)
    valid_tree(serialize(root))
    assert texts(line) == [(None, 'unindexed'), ('0', 'truth line'), ('1', 'old line'), ('2', 'third')]
    assert texts(line, 'pc:Word/pc:TextEquiv') == [('0', 'truth'), ('1', 'old')]


def test_empty_text_removes_only_its_index(lines_xml):
    root = parse_xml(lines_xml)
    line, second, _ = select_text_lines(root, 'PAGE', ())
    set_line_text(line, '', 0)
    set_line_text(second, '', 0)
    update_region_text(line.getparent(), 0)
    valid_tree(serialize(root))
    assert texts(line) == [('1', 'old line')]
    assert texts(line.getparent()) == [('1', 'old line\nsecond')]
