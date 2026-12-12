import argparse
from pathlib import Path

import uvicorn

from .app import create_app
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description='Run the AirLetters laptop library kiosk on loopback.')
    parser.add_argument('--mock', action='store_true', help='Explicitly enable development text and button input')
    parser.add_argument('--camera', type=int, default=Settings.camera)
    parser.add_argument('--capture-backend', choices=('auto', 'dshow', 'msmf'), default=Settings.capture_backend)
    parser.add_argument('--database', type=Path, default=Settings.database)
    parser.add_argument('--checkpoint', type=Path, default=Settings.checkpoint)
    parser.add_argument('--landmarks', type=Path, default=Settings.landmarks)
    parser.add_argument('--motion-threshold', type=int, default=Settings.motion_threshold)
    parser.add_argument('--confidence', type=float, default=Settings.confidence)
    parser.add_argument('--dwell', type=float, default=Settings.dwell)
    parser.add_argument('--torch-threads', type=int, default=Settings.torch_threads)
    parser.add_argument('--port', type=int, default=8765)
    args = vars(parser.parse_args())
    port = args.pop('port')
    if not (0 <= args['confidence'] <= 1 and .5 <= args['dwell'] <= 10 and args['camera'] >= 0
            and args['motion_threshold'] > 0 and args['torch_threads'] > 0 and 1 <= port <= 65535):
        parser.error('Check camera index, dwell (.5–10), confidence (0–1), motion threshold, threads and port.')
    uvicorn.run(create_app(Settings(**args)), host='127.0.0.1', port=port,
                workers=1, ws_max_size=16384)


if __name__ == '__main__':
    main()
