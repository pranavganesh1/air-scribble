import base64
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .interaction import hand_pose
from .motion import MotionMask

logger = logging.getLogger(__name__)


class CharacterEngine(Protocol):
    frame_count: int

    def predict(self, frames: list) -> tuple[str, float]: ...


class FrameSource(Protocol):
    def read(self): ...

    def close(self): ...


class DemoEngine:
    def __init__(self, settings):
        import torch
        import demo

        if not settings.checkpoint.is_file():
            raise FileNotFoundError(settings.checkpoint)
        self.demo = demo
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cpu':
            torch.set_num_threads(settings.torch_threads)
        model, labels, self.frame_count = demo.load_model(str(settings.checkpoint), self.device)
        self.labels = labels
        self.transform = demo.build_transform(size=224)
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=1)
        self.worker = demo.InferenceWorker(model, self.device, labels, self.jobs, self.results)
        self.worker.start()

    def predict(self, frames):
        import cv2

        tensors = [self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
        self.jobs.put((self.demo.pad_frames(tensors, self.frame_count), len(tensors)))
        label, confidence, _, _ = self.results.get()
        return label, confidence

    def close(self):
        self.worker.stop()
        self.worker.join()


class WindowsCamera:
    def __init__(self, index, backend):
        import cv2

        api = {'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF}
        choices = ('dshow', 'msmf') if backend == 'auto' else (backend,)
        for choice in choices:
            cap = cv2.VideoCapture(index, api[choice])
            if cap.isOpened():
                self.cap = cap
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return
            cap.release()
        raise RuntimeError(f'Camera {index} could not open with {", ".join(choices)}')

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


@dataclass(frozen=True)
class Sample:
    time: float
    frame: object
    motion: bool
    pose: str
    point: tuple[float, float] | None
    tip: tuple[float, float] | None = None


class VisionLoop(threading.Thread):
    def __init__(self, settings, source=WindowsCamera):
        super().__init__(name='AirLettersCamera', daemon=True)
        self.settings = settings
        self.source = source
        self.stop_requested = threading.Event()
        self.sample = None
        self.preview = None
        self.status = 'Opening camera'

    def run(self):
        import cv2
        import mediapipe as mp

        camera = None
        try:
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.settings.landmarks)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                min_hand_detection_confidence=.65,
                min_hand_presence_confidence=.65,
                min_tracking_confidence=.6,
                num_hands=1,
            )
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
                camera = self.source(self.settings.camera, self.settings.capture_backend)
                self.capture(camera, detector, cv2, mp)
        except Exception as exc:
            logger.exception('Vision loop stopped')
            self.status = str(exc)
        finally:
            self.sample = self.preview = None
            if camera is not None:
                camera.close()

    def capture(self, camera, detector, cv2, mp):
        mask = MotionMask(self.settings.motion_threshold)
        last_preview = 0.0
        last_stamp = 0
        misses = 0
        ready_at = time.monotonic() + 1.2
        self.status = 'Calibrating camera'
        while not self.stop_requested.is_set():
            frame = camera.read()
            if frame is None:
                misses += 1
                if misses >= 30:
                    raise RuntimeError('Camera stopped delivering frames')
                self.stop_requested.wait(.03)
                continue
            misses = 0
            now = time.monotonic()
            moving = mask.moving(frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last_stamp = max(last_stamp + 1, int(now * 1000))
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_stamp)
            pose, point, tip = 'neutral', None, None
            if result.hand_landmarks and now >= ready_at:
                pose = hand_pose(result.hand_world_landmarks[0])
                palm = result.hand_landmarks[0][9]
                point = ((.86 - palm.x) / .72, (palm.y - .14) / .72)
                index = result.hand_landmarks[0][8]
                tip = (index.x, index.y)
            self.sample = Sample(now, frame, moving and now >= ready_at, pose, point, tip)
            if now >= ready_at:
                self.status = 'Camera ready'
            if now - last_preview >= .13:
                last_preview = now
                small = cv2.resize(cv2.flip(frame, 1), (240, 180))
                ok, jpeg = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 65])
                if ok:
                    self.preview = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii')

    def close(self):
        self.stop_requested.set()
        self.join(timeout=5)
