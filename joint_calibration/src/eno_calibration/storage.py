"""Atomic numerical input persistence and accepted sample image storage."""
import json
from pathlib import Path
import os
import tempfile


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+'.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_images(dataset, sample_id, images):
    """Archive only accepted rectified calibration images, never live preview."""
    if not images:return
    import cv2
    folder=Path(dataset)/'images'/str(sample_id);folder.mkdir(parents=True,exist_ok=True)
    for name,image in images.items():
        if not cv2.imwrite(str(folder/(name+'.png')),image):raise OSError('Cannot retain calibration image')
