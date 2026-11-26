"""Detected-corner coverage from sequential native wrist-camera observations."""
import json
from pathlib import Path

from real.common.image_coverage import generate_coverage as _generate_coverage
from real.Wrist_calibration.camera_capture import CAMERA_IDS, WIDTH, HEIGHT


def generate_coverage(output, workers=4):
    output = Path(output)
    manifest = json.loads((output / "dataset_manifest.json").read_text())
    ids = tuple(c["id"] for c in manifest["camera_config"]["cameras"])
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(CAMERA_IDS):
        raise ValueError("Unknown wrist camera configuration")
    return _generate_coverage(output, workers, camera_ids=ids, image_size=(WIDTH, HEIGHT), paired=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate_coverage(args.dataset, args.workers)
