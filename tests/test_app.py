# SPDX-License-Identifier: MIT
import base64
import hashlib
import hmac
import json
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from larex_actions.verifier import canonical_dispatch_request

from larex_action import app
from larex_action.config import env


def b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode('ascii').rstrip('=')


def parameter_values(client: TestClient, path: str, processor_id: str, provider: str):
    body = json.dumps(
        {
            'protocolVersion': 1,
            'requestId': f'request-{path}',
            'processorId': processor_id,
            'providers': [provider],
            'capabilities': {'parameterChoiceDefaults': True},
        }
    ).encode()
    timestamp = datetime.now(UTC).isoformat().replace('+00:00', 'Z')
    body_hash = b64url(hashlib.sha256(body).digest())
    nonce = f'nonce-{path}-{processor_id}'
    canonical = canonical_dispatch_request(
        method='POST',
        path_and_query=path,
        run_id=f'request-{path}',
        processor_id=processor_id,
        timestamp=timestamp,
        nonce=nonce,
        body_hash=body_hash,
    )
    signature = 'v1=' + b64url(hmac.new(env.LAREX_DISPATCH_HMAC_SECRET.encode(), canonical.encode(), 'sha256').digest())
    headers = {
        'X-LAREX-Action-Auth': 'hmac-sha256;v=1',
        'X-LAREX-Action-Processor': processor_id,
        'X-LAREX-Action-Run-Id': f'request-{path}',
        'X-LAREX-Action-Timestamp': timestamp,
        'X-LAREX-Action-Nonce': nonce,
        'X-LAREX-Action-Body-SHA256': body_hash,
        'X-LAREX-Action-Signature': signature,
    }
    return client.post(path, content=body, headers=headers)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(env, 'PADDLEOCR_CUSTOM_MODEL_DIR', str(tmp_path))
    return TestClient(app)


def test_both_actions_answer_health_checks(client):
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/training/health').json() == {'status': 'ok'}


def test_recognition_models_are_served_by_the_processing_action(client):
    response = parameter_values(client, '/parameter-values', env.LAREX_PROCESSOR_ID, 'recognitionModels')
    assert response.status_code == 200
    choices = response.json()['values']['recognitionModels']
    assert choices[0] == {'value': 'paddleocr-vl', 'label': 'PaddleOCR-VL', 'default': True}


def test_trainable_models_are_served_by_the_training_action(client):
    response = parameter_values(client, '/training/parameter-values', 'paddleocr-vl-training', 'trainableModels')
    assert response.status_code == 200
    values = [choice['value'] for choice in response.json()['values']['trainableModels']]
    assert values == ['PP-OCRv6_small_rec', 'PP-OCRv6_medium_rec', 'PP-OCRv6_tiny_rec']


def test_training_routes_reject_the_processing_processor_id(client):
    response = parameter_values(client, '/training/parameter-values', env.LAREX_PROCESSOR_ID, 'trainableModels')
    assert response.status_code == 401
