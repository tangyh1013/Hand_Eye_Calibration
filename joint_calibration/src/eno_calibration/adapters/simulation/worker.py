"""Worker composition: explicit collector callback, no source manipulation."""
import argparse
import json
from pathlib import Path
import signal
from .collector import collect
from ...preview import Publisher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--publish', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    cancelled = False
    def stop(*_):
        nonlocal cancelled
        cancelled = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    publisher = Publisher(args.publish, json.loads(args.config.read_text()), args.preview)
    collect(args.scene, preview=args.preview, on_frame=publisher.publish,
            cancelled=lambda: cancelled, scene_view=args.publish)


if __name__ == '__main__':
    main()
