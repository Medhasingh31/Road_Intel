import os
import json
import uuid
import datetime
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
import cv2
import numpy as np

PROJECTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "projects"))

def get_projects_root() -> str:
    os.makedirs(PROJECTS_DIR, exist_ok=True)
    return PROJECTS_DIR

def list_projects() -> List[Dict[str, Any]]:
    """List all projects stored locally on disk."""
    root = get_projects_root()
    projects = []
    for item in os.listdir(root):
        proj_dir = os.path.join(root, item)
        if os.path.isdir(proj_dir):
            meta_file = os.path.join(proj_dir, "project.json")
            if os.path.exists(meta_file):
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        projects.append(data)
                except Exception as e:
                    print(f"Error reading project metadata {meta_file}: {e}")
    projects.sort(key=lambda p: p.get("created_at", ""), reverse=True)
    return projects

def create_project(name: str, study_area: str = "", description: str = "") -> Dict[str, Any]:
    """Create a new project directory and metadata file."""
    root = get_projects_root()
    proj_id = f"proj-{int(datetime.datetime.now().timestamp())}-{uuid.uuid4().hex[:6]}"
    proj_dir = os.path.join(root, proj_id)
    images_dir = os.path.join(proj_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    project_data = {
        "id": proj_id,
        "name": name.strip() or "Untitled Project",
        "studyArea": study_area.strip() or "Regional Area",
        "description": description.strip(),
        "created_at": datetime.datetime.now().isoformat(),
        "updated_at": datetime.datetime.now().isoformat(),
        "images": []
    }
    
    meta_file = os.path.join(proj_dir, "project.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(project_data, f, indent=2)
        
    return project_data

def get_project(project_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve project metadata by project ID."""
    root = get_projects_root()
    proj_dir = os.path.join(root, project_id)
    meta_file = os.path.join(proj_dir, "project.json")
    if not os.path.exists(meta_file):
        return None
    with open(meta_file, "r", encoding="utf-8") as f:
        return json.load(f)

def save_project(project_data: Dict[str, Any]) -> None:
    """Save updated project metadata to disk."""
    root = get_projects_root()
    proj_id = project_data["id"]
    proj_dir = os.path.join(root, proj_id)
    os.makedirs(proj_dir, exist_ok=True)
    project_data["updated_at"] = datetime.datetime.now().isoformat()
    meta_file = os.path.join(proj_dir, "project.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(project_data, f, indent=2)

def delete_project(project_id: str) -> bool:
    """Delete a project and all its image files from disk."""
    root = get_projects_root()
    proj_dir = os.path.join(root, project_id)
    if os.path.exists(proj_dir):
        shutil.rmtree(proj_dir)
        return True
    return False

def add_image_to_project(project_id: str, file_storage, filename: str, image_name: str = "") -> Optional[Dict[str, Any]]:
    """Save an uploaded image into the project's images folder and register in project.json."""
    project = get_project(project_id)
    if not project:
        return None
        
    root = get_projects_root()
    img_id = f"img-{int(datetime.datetime.now().timestamp())}-{uuid.uuid4().hex[:6]}"
    img_dir = os.path.join(root, project_id, "images", img_id)
    os.makedirs(img_dir, exist_ok=True)
    
    # Clean filename and save
    clean_filename = os.path.basename(filename)
    if not clean_filename:
        clean_filename = "image.png"
    save_path = os.path.join(img_dir, clean_filename)
    file_storage.save(save_path)
    
    # Read image dimensions
    width, height = 1024, 1024
    try:
        img = cv2.imread(save_path)
        if img is not None:
            height, width = img.shape[:2]
    except Exception as e:
        print(f"Warning reading dimensions for {save_path}: {e}")
        
    file_size = os.path.getsize(save_path) if os.path.exists(save_path) else 0
    file_size_str = f"{round(file_size / (1024 * 1024), 2)} MB" if file_size >= 1024 * 1024 else f"{round(file_size / 1024, 1)} KB"

    display_name = image_name.strip() if image_name.strip() else os.path.splitext(clean_filename)[0].replace("_", " ").title()

    image_entry = {
        "id": img_id,
        "name": display_name,
        "filename": clean_filename,
        "url": f"/api/projects/{project_id}/images/{img_id}/file",
        "local_path": save_path,
        "width": width,
        "height": height,
        "fileSize": file_size_str,
        "uploaded_at": datetime.datetime.now().isoformat(),
        "analysis_job_id": None,
        "analysis_date": None,
        "has_analysis": False
    }
    
    project["images"].append(image_entry)
    save_project(project)
    return image_entry

def delete_image_from_project(project_id: str, image_id: str) -> bool:
    """Delete an image from a project."""
    project = get_project(project_id)
    if not project:
        return False
    
    root = get_projects_root()
    img_dir = os.path.join(root, project_id, "images", image_id)
    if os.path.exists(img_dir):
        shutil.rmtree(img_dir)
        
    project["images"] = [img for img in project["images"] if img["id"] != image_id]
    save_project(project)
    return True

def link_image_analysis(project_id: str, image_id: str, job_id: str) -> None:
    """Link completed analysis job ID to project image entry."""
    project = get_project(project_id)
    if not project:
        return
    for img in project["images"]:
        if img["id"] == image_id:
            img["analysis_job_id"] = job_id
            img["analysis_date"] = datetime.datetime.now().isoformat()
            img["has_analysis"] = True
            break
    save_project(project)
