# SPDX-License-Identifier: MIT
import os
from contextlib import ExitStack
from pathlib import Path

import pytest
from lxml import etree

os.environ.setdefault('LAREX_PROCESSOR_ID', 'paddleocr-vl')
os.environ.setdefault('LAREX_DISPATCH_HMAC_SECRET', 'test-dispatch-secret')
os.environ.setdefault('LAREX_ALLOWED_CALLBACK_ORIGINS', '["https://larex.example.org"]')
os.environ.setdefault('LAREX_ROUTE_PREFIXES', '[]')
os.environ.setdefault('ACTION_LOADING_TIMEOUT', '30')

from larex_actions import ResultBuilder  # noqa: E402
from larex_actions.models import ActionInput  # noqa: E402

FIXTURES = Path(__file__).parent / 'fixtures'
SCHEMA = etree.XMLSchema(etree.parse(FIXTURES / 'pagecontent-2024-07-15.xsd'))
NAMESPACES = {'pc': 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2024-07-15'}


def valid_tree(content: bytes) -> etree._ElementTree:
    tree = etree.ElementTree(etree.fromstring(content))
    SCHEMA.assertValid(tree)
    return tree


class FakeContext:
    def __init__(self, pages, *, parameters=None, target_selection=None, files=None):
        payload = {
            'protocolVersion': 1,
            'runId': 'run-1',
            'processorKey': 'paddleocr-vl',
            'projectId': 'project-1',
            'parameters': parameters or {},
            'pages': pages,
        }
        if target_selection is not None:
            payload['targetSelection'] = target_selection
        self.input = ActionInput.model_validate(payload)
        self.files = files or {}
        self.outcomes = {}
        self.reasons = {}
        self.results = {}
        self.completed = None
        self.failed = None

    async def pull_input(self):
        return self.input

    async def heartbeat(self, progress_percent=None, status_message=None, *, raise_on_cancel=False):
        if raise_on_cancel:
            await self.check_cancelled()

    async def check_cancelled(self):
        return None

    async def download_bytes(self, file):
        return self.files[file.id]

    def result_builder(self):
        return ResultBuilder()

    async def submit_page_results(self, page_id, results, message, *, page_status, reason):
        self.outcomes[page_id] = page_status
        self.reasons[page_id] = reason
        with ExitStack() as stack:
            self.results[page_id] = [file[1] for _, file in results.httpx_files(exit_stack=stack)[1:]]

    async def complete(self, message=None):
        self.completed = message

    async def fail(self, message):
        self.failed = message


def page(index, *, image=True, xml=False):
    result = {'id': f'page-{index}', 'name': f'page {index}', 'images': [], 'xml': []}
    if image:
        result['images'].append(
            {
                'id': f'image-{index}',
                'fileName': f'page-{index}.png',
                'downloadUrl': f'https://larex.example.org/i/{index}',
            }
        )
    if xml:
        result['xml'].append(
            {
                'id': f'xml-{index}',
                'fileName': f'page-{index}.xml',
                'downloadUrl': f'https://larex.example.org/x/{index}',
            }
        )
    return result


@pytest.fixture
def lines_xml() -> bytes:
    return (FIXTURES / 'lines.xml').read_bytes()
