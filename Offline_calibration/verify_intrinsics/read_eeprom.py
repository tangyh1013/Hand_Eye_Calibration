"""Export both head-camera EEPROM calibrations without opening capture/control."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

CAMERAS = ("head_forward_left", "head_forward_right")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_eeprom(dataset, output):
    # Lazy SDK imports: verification from an exported JSON works without hardware.
    from stark_sdk_py import STARK_SDK_PY_ROOT_DIR
    from stark_sdk_py.media import CameraSet, parse_stereo_eeprom
    from stark_sdk_py.media.calibration import argus_eeprom_path

    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    config = manifest["camera_config"]
    if {c["id"] for c in config["cameras"]} != set(CAMERAS):
        raise ValueError("Expected the two forward head cameras")
    cameras = CameraSet.from_dict(config, "EnoA1")
    bindings = cameras.argus_configs()
    recorded = {c["stream_id"]: c["sensor_id"] for c in manifest["camera_startup"]["resolved_argus_configs"]}
    if {c.stream_id: c.sensor_id for c in bindings} != recorded:
        raise ValueError("Current head sensor mapping differs from the recorded dataset")
    native = cameras.load_argus_calibrations()
    sized = cameras.frame_calibrations(native)
    output.mkdir(parents=True, exist_ok=True)
    records = {}
    for cfg in bindings:
        device = Path(argus_eeprom_path(cfg.sensor_id))
        with device.open("rb") as handle:
            raw = handle.read(0xCE)
        parsed = parse_stereo_eeprom(raw)  # SDK verifies SOF and CRC for both nodes.
        eye = "left" if cfg.stream_id.endswith("left") else "right"
        if asdict(parsed.camera(eye)) != asdict(native[cfg.stream_id]):
            raise ValueError("EEPROM contents changed between API and evidence reads")
        raw_path = output / f"{cfg.stream_id}_eeprom.bin"
        with raw_path.open("xb") as handle:
            handle.write(raw)
        intr = sized[cfg.stream_id].intrinsics
        records[cfg.stream_id] = {
            "model": "mei", "sensor_id": cfg.sensor_id, "device": str(device),
            "raw_file": raw_path.name, "raw_sha256": digest(raw_path), "crc_validated_by_sdk": True,
            "native": asdict(native[cfg.stream_id]), "frame": asdict(sized[cfg.stream_id]),
            "K": [[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]],
            "xi": intr.xi, "D_order": ["k1", "k2", "p1", "p2"],
            "D": [intr.k1, intr.k2, intr.p1, intr.p2], "image_size": [intr.width, intr.height],
            "scaling": "SDK for_image_size; full-frame scaling only; no crop/rectification assumed",
        }
    sdk = Path(STARK_SDK_PY_ROOT_DIR).resolve()
    revision = subprocess.check_output(["git", "-c", f"safe.directory={sdk}", "-C", str(sdk), "rev-parse", "HEAD"], text=True).strip()
    result = {
        "format": "sw1_factory_mei_intrinsics_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "sdk_root": str(sdk), "sdk_commit": revision, "dataset": str(dataset),
        "dataset_manifest_sha256": digest(dataset / "dataset_manifest.json"),
        "source": "CameraSet.load_argus_calibrations + CameraSet.frame_calibrations",
        "cameras": records,
    }
    with (output / "intrinsics.json").open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = export_eeprom(args.dataset, args.output)
    print(json.dumps(data, indent=2), flush=True)


if __name__ == "__main__":
    main()
