"""Run a real checkpoint forward pass on a frame from the laptop camera."""
import argparse
import json
import re
import time
from urllib.request import urlopen

from .runtime import DemoEngine, VisionLoop
from .settings import Settings


def check_kiosk(port):
    from websockets.sync.client import connect

    origin = f'http://127.0.0.1:{port}'
    with urlopen(origin, timeout=5) as response:
        document = response.read().decode()
    assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', document)
    if not assets:
        raise SystemExit('No compiled frontend assets were linked from the kiosk page.')
    for asset in assets:
        with urlopen(origin + asset, timeout=5) as response:
            if not response.read(1):
                raise SystemExit(f'Kiosk asset is empty: {asset}')
    deadline = time.monotonic() + 45
    with connect(f'ws://127.0.0.1:{port}/ws', origin=origin, open_timeout=5) as socket:
        state = json.loads(socket.recv(timeout=5))
        while True:
            if state['mock']:
                raise SystemExit('The kiosk is running in mock mode.')
            if state['camera'] == 'Camera ready' and state['preview']:
                print(f'HTML, {len(assets)} assets and real webcam WebSocket verified. Screen: {state["phase"]}.')
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                state = json.loads(socket.recv(timeout=remaining))
            except TimeoutError:
                break
    raise SystemExit(f'Kiosk did not reach live camera readiness: {state["camera"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--capture-backend', choices=('auto', 'dshow', 'msmf'), default='auto')
    parser.add_argument('--kiosk-port', type=int, help='Check an already running live kiosk via HTTP and WebSocket')
    args = parser.parse_args()
    if args.kiosk_port is not None:
        check_kiosk(args.kiosk_port)
        return
    settings = Settings(camera=args.camera, capture_backend=args.capture_backend)
    engine = DemoEngine(settings)
    vision = VisionLoop(settings)
    vision.start()
    try:
        deadline = time.monotonic() + 15
        while vision.is_alive() and time.monotonic() < deadline:
            sample = vision.sample
            if sample and vision.status == 'Camera ready':
                break
            time.sleep(.05)
        else:
            raise SystemExit(f'No camera frames: {vision.status}')
        print(f'Webcam frame: {sample.frame.shape}; landmark pipeline ran; pose: {sample.pose}', flush=True)
        started = time.perf_counter()
        label, score = engine.predict([sample.frame])
        if label not in engine.labels or not 0 <= score <= 1:
            raise SystemExit(f'Invalid model output: {label} ({score})')
        print(f'Real checkpoint: {label} ({score:.1%}), forward pipeline {time.perf_counter() - started:.2f}s')
    finally:
        vision.close()
        engine.close()


if __name__ == '__main__':
    main()
