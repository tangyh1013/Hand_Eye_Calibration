"""Detected-corner coverage from saved native head-camera pairs."""
from real.common.image_coverage import generate_coverage as _generate_coverage
from real.Head_calibration.camera_capture import CAMERA_IDS, WIDTH, HEIGHT


def generate_coverage(output, workers=4):
    return _generate_coverage(output, workers, camera_ids=CAMERA_IDS, image_size=(WIDTH, HEIGHT), paired=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    generate_coverage(args.dataset, args.workers)
