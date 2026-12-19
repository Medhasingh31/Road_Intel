import os
import shutil
import pytest
import io
import cv2
import numpy as np
import road_extractor.project_manager as pm

class MockFileStorage:
    def __init__(self, filename, content=None):
        self.filename = filename
        if content is None:
            # Create a 256x256 test image
            img = np.zeros((256, 256, 3), dtype=np.uint8)
            cv2.line(img, (0, 128), (255, 128), (255, 255, 255), 4)
            _, buf = cv2.imencode('.png', img)
            self.content = buf.tobytes()
        else:
            self.content = content

    def save(self, destination):
        with open(destination, 'wb') as f:
            f.write(self.content)

def test_project_crud():
    # 1. Create project
    proj = pm.create_project(name="Test Highland Corridor", study_area="Test Highland", description="Unit test project")
    assert proj is not None
    proj_id = proj["id"]
    assert proj["name"] == "Test Highland Corridor"
    assert proj["studyArea"] == "Test Highland"
    assert len(proj["images"]) == 0

    # 2. Add images
    mock_file1 = MockFileStorage("satellite_01.png")
    mock_file2 = MockFileStorage("satellite_02.png")
    
    img1 = pm.add_image_to_project(proj_id, mock_file1, "satellite_01.png", "Satellite 01")
    img2 = pm.add_image_to_project(proj_id, mock_file2, "satellite_02.png", "Satellite 02")
    
    assert img1 is not None
    assert img2 is not None
    assert img1["name"] == "Satellite 01"
    assert img2["name"] == "Satellite 02"
    assert os.path.exists(img1["local_path"])
    assert os.path.exists(img2["local_path"])

    # 3. Retrieve project
    fetched = pm.get_project(proj_id)
    assert fetched is not None
    assert len(fetched["images"]) == 2

    # 4. Link analysis job
    pm.link_image_analysis(proj_id, img1["id"], "job-test-123456")
    updated = pm.get_project(proj_id)
    img1_entry = next(i for i in updated["images"] if i["id"] == img1["id"])
    assert img1_entry["has_analysis"] is True
    assert img1_entry["analysis_job_id"] == "job-test-123456"

    # 5. Delete image
    del_img_res = pm.delete_image_from_project(proj_id, img2["id"])
    assert del_img_res is True
    after_del = pm.get_project(proj_id)
    assert len(after_del["images"]) == 1

    # 6. Delete project
    del_proj_res = pm.delete_project(proj_id)
    assert del_proj_res is True
    assert pm.get_project(proj_id) is None
