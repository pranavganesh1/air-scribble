import asyncio
import logging
import math
import time
from contextlib import asynccontextmanager

from anyio import create_task_group
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .catalog import Catalog
from .interaction import Dwell
from .motion import FingerMotion, MotionClip
from .runtime import DemoEngine, VisionLoop
from .session import ALPHANUMERIC, QUERY_LIMIT, Session
from .settings import Settings

logger = logging.getLogger(__name__)


class Controller:
    def __init__(self, settings):
        self.settings = settings
        self.catalog = Catalog(settings.database)
        self.session = Session(self.catalog, settings.confidence)
        self.dwell = Dwell(settings.dwell)
        self.engine = self.vision = self.clip = self.inference = None
        self.connected = False
        self.status = 'Development input' if settings.mock else 'Loading character model'
        self.layout = {}
        self.layout_generation = -1
        self.last_sample = 0.0
        self.last_palm = 0.0
        self.cooldown_until = 0.0
        self.pointer = None
        self.finger_motion = FingerMotion()
        self.short_stroke = False

    async def setup_vision(self):
        try:
            self.engine = await asyncio.to_thread(DemoEngine, self.settings)
            self.clip = MotionClip(self.engine.frame_count)
            self.vision = VisionLoop(self.settings)
            self.vision.start()
        except (Exception, SystemExit) as exc:
            logger.exception('Could not start live recognition')
            self.status = f'Character recognition unavailable: {exc}'

    async def recognize(self, token, frames):
        try:
            label, confidence = await asyncio.to_thread(self.engine.predict, frames)
        except Exception:
            logger.exception('Character inference failed')
            label, confidence = 'ERROR', 0.0
        self.session.complete_clip(token, label, confidence)
        if self.session.prediction:
            logger.info('Character inference: confidence=%.1f%%, accepted=%s',
                        self.session.prediction['confidence'] * 100, self.session.prediction['accepted'])
        self.cooldown_until = time.monotonic() + .45

    def action(self, target):
        if self.session.action(target) and self.clip:
            self.clip.reset()
            self.finger_motion.reset()
            self.short_stroke = False
            self.cooldown_until = time.monotonic() + .45

    def hit(self, x, y):
        if self.layout_generation == self.session.generation:
            for target, (left, top, right, bottom) in self.layout.items():
                if left <= x <= right and top <= y <= bottom:
                    return target
        return None

    def update(self, sample, now):
        if not self.connected or not sample or now - sample.time > .28:
            self.pointer = None
            self.dwell.update(None, now, armed=now - self.last_palm < .35)
            self.clip.reset()
            self.finger_motion.reset()
            return
        if sample.time <= self.last_sample:
            return
        self.last_sample = sample.time
        if sample.pose == 'command' and sample.point is not None:
            self.last_palm = sample.time
            self.clip.reset()
            self.finger_motion.reset()
            self.cooldown_until = now + .35
            x, y = sample.point
            previous = self.pointer
            if previous:
                x = .5 * (x + previous['x'])
                y = .5 * (y + previous['y'])
            target = self.hit(x, y)
            progress, activated = self.dwell.update(target, sample.time)
            self.pointer = {'x': x, 'y': y, 'target': target, 'progress': progress}
            if activated:
                self.action(target)
            return
        self.pointer = None
        self.dwell.update(None, sample.time, armed=sample.time - self.last_palm < .25)
        if self.session.phase != 'writing' or self.session.pending or now < self.cooldown_until:
            self.clip.reset()
            self.finger_motion.reset()
            return
        fingertip_moving = self.finger_motion.moving(sample.tip, sample.time)
        was_capturing = bool(self.clip.frames)
        frames = self.clip.update(sample.motion or fingertip_moving, sample.time, sample.frame)
        if self.clip.frames or frames:
            self.short_stroke = False
        elif was_capturing:
            self.short_stroke = True
        if frames:
            token = self.session.begin_clip()
            if token:
                self.inference = asyncio.create_task(self.recognize(token, frames))

    async def tick(self):
        while True:
            if self.vision:
                self.update(self.vision.sample, time.monotonic())
            await asyncio.sleep(.02)

    def receive(self, packet):
        if not isinstance(packet, dict):
            return
        kind = packet.get('type')
        if kind == 'layout' and packet.get('generation') == self.session.generation:
            bounds = packet.get('bounds')
            if not isinstance(bounds, dict):
                return
            layout = {}
            for target in self.session.targets():
                rect = bounds.get(target)
                if (isinstance(rect, list) and len(rect) == 4
                        and all(type(v) in (int, float) and 0 <= v <= 1 and math.isfinite(v) for v in rect)
                        and rect[0] < rect[2] and rect[1] < rect[3]):
                    layout[target] = rect
            if layout != self.layout or self.layout_generation != self.session.generation:
                self.dwell.update(None, time.monotonic())
            self.layout = layout
            self.layout_generation = self.session.generation
        if self.settings.mock:
            if kind == 'dev-command' and isinstance(packet.get('action'), str):
                self.action(packet['action'])
            if kind == 'dev-text' and isinstance(packet.get('text'), str):
                for char in packet['text'][:QUERY_LIMIT].upper():
                    if char == ' ':
                        self.action('SPACE')
                    elif char in ALPHANUMERIC:
                        self.session.complete_clip(self.session.begin_clip(), char, 1.0)

    def snapshot(self):
        now = time.monotonic()
        sample = self.vision.sample if self.vision else None
        fresh = sample is not None and now - sample.time <= .28
        return {**self.session.state(), 'pointer': self.pointer,
                'handDetected': fresh and sample.tip is not None,
                'captured': len(self.clip.frames) if self.clip else 0,
                'shortStroke': self.short_stroke,
                'cooling': self.session.phase == 'writing' and not self.pointer
                           and time.monotonic() < self.cooldown_until,
                'camera': self.vision.status if self.vision else self.status,
                'preview': self.vision.preview if self.vision else None,
                'mock': self.settings.mock}


def create_app(settings: Settings | None = None):
    settings = settings or Settings()
    controller = Controller(settings)

    @asynccontextmanager
    async def lifespan(_app):
        controller.catalog.initialize()
        setup = None if settings.mock else asyncio.create_task(controller.setup_vision())
        tick = asyncio.create_task(controller.tick())
        try:
            yield
        finally:
            tick.cancel()
            await asyncio.gather(tick, return_exceptions=True)
            if setup:
                await setup
            if controller.vision:
                await asyncio.to_thread(controller.vision.close)
            if controller.inference:
                await controller.inference
            if controller.engine:
                await asyncio.to_thread(controller.engine.close)

    app = FastAPI(title='AirLetters Library', lifespan=lifespan)

    @app.get('/api/health')
    async def health():
        state = controller.snapshot()
        return {'mock': settings.mock, 'camera': state['camera'],
                'recognitionReady': controller.engine is not None, 'mode': 'mock' if settings.mock else 'live'}

    @app.websocket('/ws')
    async def websocket(socket: WebSocket):
        origin = socket.headers.get('origin')
        host = socket.headers.get('host', '')
        origin_scheme = 'https' if socket.url.scheme == 'wss' else 'http'
        if (controller.connected or socket.url.hostname not in {'127.0.0.1', 'localhost'}
                or (origin and origin != f'{origin_scheme}://{host}')):
            await socket.close(code=1008)
            return
        controller.connected = True

        async def receive():
            while True:
                try:
                    controller.receive(await socket.receive_json())
                except ValueError:
                    continue

        async def send():
            previous = None
            while True:
                state = controller.snapshot()
                if state != previous:
                    await socket.send_json(state)
                    previous = state
                await asyncio.sleep(.04)

        try:
            await socket.accept()
            async with create_task_group() as tasks:
                async def run_until_disconnect(handler):
                    try:
                        await handler()
                    except (WebSocketDisconnect, OSError):
                        pass
                    finally:
                        tasks.cancel_scope.cancel()

                tasks.start_soon(run_until_disconnect, receive)
                await run_until_disconnect(send)
        finally:
            controller.session.reset()
            controller.layout.clear()
            controller.pointer = None
            controller.short_stroke = False
            controller.finger_motion.reset()
            if controller.clip:
                controller.clip.reset()
            controller.connected = False

    @app.get('/')
    async def index():
        entry = settings.frontend / 'index.html'
        if entry.is_file():
            return FileResponse(entry)
        return PlainTextResponse('Build the kiosk UI with npm.cmd run build in library_terminal/frontend.', 503)

    assets = settings.frontend / 'assets'
    if assets.is_dir():
        app.mount('/assets', StaticFiles(directory=assets), name='assets')
    return app


app = create_app()
