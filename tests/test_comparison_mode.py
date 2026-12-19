import io
import json
import pytest
import numpy as np
import cv2
from PIL import Image
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c

def create_img(cross=False):
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, :] = (30, 40, 50)
    cv2.line(img, (20, 128), (236, 128), (200, 200, 200), thickness=6)
    if cross:
        cv2.line(img, (128, 20), (128, 236), (200, 200, 200), thickness=6)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format='PNG')
    buf.seek(0)
    return buf

def test_compare_missing_inputs(client):
    res = client.post('/api/compare', data={}, content_type='multipart/form-data')
    assert res.status_code == 400

def test_compare_full_pipeline(client):
    data = {
        'file_a': (create_img(False), 'image_a.png'),
        'file_b': (create_img(True), 'image_b.png'),
        'year_a': '2016',
        'year_b': '2026',
        'name': 'Unit Test Comparison',
        'studyArea': 'Test County',
        'threshold': '0.30',
        'closing_radius': '6',
        'min_object_size': '16',
        'use_model': 'false'
    }
    res = client.post('/api/compare', data=data, content_type='multipart/form-data')
    assert res.status_code == 200
    res_json = json.loads(res.data)
    assert res_json['projectId'].startswith('compare-')
    assert res_json['projectName'] == 'Unit Test Comparison'
    assert 'addedLengthKm' in res_json
    assert 'removedLengthKm' in res_json
    assert 'unchangedLengthKm' in res_json
    assert 'deltaLengthKm' in res_json
    assert 'deltaJunctions' in res_json
    assert 'deltaConnectivity' in res_json
    assert 'addedGeojsonUrl' in res_json
    assert 'removedGeojsonUrl' in res_json
    assert 'unchangedGeojsonUrl' in res_json
    assert 'imageAUrl' in res_json
    assert 'imageBUrl' in res_json
