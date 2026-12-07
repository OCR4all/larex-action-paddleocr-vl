# SPDX-License-Identifier: MIT
import importlib

import fake_worker
import pytest
from conftest import FakeContext, page

runner = importlib.import_module('larex_action.runner')


@pytest.fixture(autouse=True)
def use_fake_worker(monkeypatch):
    monkeypatch.setattr(runner, 'worker', fake_worker.worker)


FILES = {'image-1': b'img1', 'image-2': b'img2', 'xml-1': b'xml1', 'xml-2': b'xml2'}


async def test_layout_mode_sends_images_only():
    ctx = FakeContext([page(1, xml=True), page(2)], parameters={'layoutThreshold': 0.5}, files=FILES)
    await runner.runner(ctx)
    assert ctx.failed is None
    assert ctx.outcomes == {'page-1': 'SUCCEEDED', 'page-2': 'SUCCEEDED'}
    assert ctx.results['page-1'] == [b'v1.6|layout|PAGE||0.5|1|img1|']
    assert ctx.results['page-2'] == []
    assert 'unchanged' in ctx.reasons['page-2']


async def test_lines_mode_needs_page_xml():
    ctx = FakeContext([page(1, xml=True), page(2)], parameters={'mode': 'lines'}, files=FILES)
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'SUCCEEDED', 'page-2': 'FAILED'}
    assert ctx.results['page-1'] == [b'v1.6|lines|PAGE||0.3|1|img1|xml1']
    assert 'PAGE XML' in ctx.reasons['page-2']


async def test_region_target_recognizes_selected_regions():
    selection = {'type': 'REGION', 'pages': [{'pageId': 'page-1', 'regionIds': ['r1', 'r2']}]}
    ctx = FakeContext([page(1, xml=True)], parameters={'mode': 'layout'}, target_selection=selection, files=FILES)
    await runner.runner(ctx)
    assert ctx.results['page-1'] == [b'v1.6|lines|REGION|r1,r2|0.3|1|img1|xml1']


async def test_text_line_target_recognizes_selected_lines():
    selection = {'type': 'TEXT_LINE', 'pages': [{'pageId': 'page-1', 'textLineIds': ['l1']}]}
    ctx = FakeContext([page(1, xml=True)], target_selection=selection, files=FILES)
    await runner.runner(ctx)
    assert ctx.results['page-1'] == [b'v1.6|lines|TEXT_LINE|l1|0.3|1|img1|xml1']


async def test_empty_selection_fails_the_page():
    selection = {'type': 'REGION', 'pages': [{'pageId': 'page-2', 'regionIds': ['r1']}]}
    ctx = FakeContext([page(1, xml=True)], target_selection=selection, files=FILES)
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED'}
    assert 'selection for this page is empty' in ctx.reasons['page-1']


async def test_page_without_image_fails():
    ctx = FakeContext([page(1, image=False)], files=FILES)
    await runner.runner(ctx)
    assert ctx.outcomes == {'page-1': 'FAILED'}
    assert 'no image' in ctx.reasons['page-1']


@pytest.mark.parametrize(
    ('parameters', 'message'),
    [
        ({'mode': 'words'}, 'Unknown mode'),
        ({'layoutThreshold': 2}, 'between 0 and 1'),
        ({'textIndex': 1.5}, 'textIndex'),
        ({'textIndex': -2}, 'textIndex'),
        ({'recognitionModel': 'tesseract'}, 'Unknown model'),
    ],
)
async def test_invalid_parameters_fail_the_run(parameters, message):
    ctx = FakeContext([page(1)], parameters=parameters, files=FILES)
    await runner.runner(ctx)
    assert message in ctx.failed
    assert ctx.outcomes == {}


async def test_text_index_is_passed_to_the_worker():
    ctx = FakeContext([page(1)], parameters={'textIndex': 0}, files=FILES)
    await runner.runner(ctx)
    assert ctx.results['page-1'] == [b'v1.6|layout|PAGE||0.3|0|img1|']
