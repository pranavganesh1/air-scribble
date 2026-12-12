import tempfile
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None


@unittest.skipUnless(TestClient, 'install Windows kiosk dependencies for transport tests')
class TransportTests(unittest.TestCase):
    def test_rejects_non_loopback_host_even_when_origin_matches(self):
        from starlette.websockets import WebSocketDisconnect

        from library_terminal.app import create_app
        from library_terminal.settings import Settings

        with tempfile.TemporaryDirectory() as folder, TestClient(
            create_app(Settings(database=Path(folder) / 'test.sqlite', mock=True))
        ) as client:
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect('ws://outside.invalid/ws', headers={'Origin': 'http://outside.invalid'}):
                    pass

    def test_mock_websocket_catalog_round_trip(self):
        from library_terminal.app import create_app
        from library_terminal.settings import Settings

        with tempfile.TemporaryDirectory() as folder, TestClient(
            create_app(Settings(database=Path(folder) / 'test.sqlite', mock=True))
        ) as client:
            with client.websocket_connect('ws://127.0.0.1/ws', headers={'Origin': 'http://127.0.0.1'}) as socket:
                def expect(predicate):
                    for _ in range(30):
                        state = socket.receive_json()
                        if predicate(state):
                            return state
                    self.fail('expected state did not arrive')

                def command(name, phase):
                    socket.send_json({'type': 'dev-command', 'action': name})
                    return expect(lambda s: s['phase'] == phase)

                expect(lambda s: s['phase'] == 'welcome' and s['mock'])
                socket.send_text('{malformed')
                command('START', 'writing')
                socket.send_json({'type': 'dev-text', 'text': 'DUN'})
                expect(lambda s: s['query'] == 'DUN')
                self.assertEqual(command('SEARCH', 'results')['results'][0]['id'], 'BK001')
                self.assertEqual(command('BOOK:BK001', 'details')['book']['shelf'], 'FIC-A03')
                command('END', 'confirm')
                self.assertEqual(command('CONFIRM_END', 'welcome')['query'], '')

            with client.websocket_connect('ws://localhost/ws') as fresh:
                self.assertEqual(fresh.receive_json()['query'], '')


@unittest.skipUnless(TestClient, 'install Windows kiosk dependencies for transport tests')
class LiveControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_landmark_samples_drive_dwell_stroke_and_explicit_search(self):
        import time

        from library_terminal.app import Controller
        from library_terminal.motion import MotionClip
        from library_terminal.runtime import Sample
        from library_terminal.settings import Settings

        class RecordedPrediction:
            def predict(self, frames):
                assert frames == [0, 1, 2, 3]
                return 'D', .90

        with tempfile.TemporaryDirectory() as folder:
            c = Controller(Settings(database=Path(folder) / 'test.sqlite', dwell=.5))
            c.catalog.initialize()
            c.connected = True
            c.clip = MotionClip(16)
            c.engine = RecordedPrediction()
            c.receive({'type': 'dev-command', 'action': 'START'})
            c.receive({'type': 'dev-text', 'text': 'DUNE'})
            self.assertEqual(c.session.phase, 'welcome')

            def layout(action):
                c.receive({'type': 'layout', 'generation': c.session.generation,
                           'bounds': {action: [.1, .1, .9, .9]}})

            start = time.monotonic()

            def sample(offset, pose, moving=False, frame=None, tip=None):
                now = start + offset
                c.update(Sample(now, frame, moving, pose, (.5, .5), tip), now)

            layout('START')
            for t in (0, .1, .2, .3, .4, .55):
                sample(t, 'command')
            self.assertEqual(c.session.phase, 'writing')
            for frame, t in enumerate((1.1, 1.3, 1.5, 1.7)):
                x = .3 + frame * .04
                sample(t - .04, 'neutral', tip=(x - .04, .5))
                sample(t, 'neutral', frame=frame, tip=(x, .5))
            self.assertEqual(c.snapshot()['captured'], 4)
            sample(2.3, 'write')
            await c.inference
            self.assertEqual(c.session.query, 'D')
            self.assertEqual(c.session.phase, 'writing')
            layout('SEARCH')
            for t in (2.4, 2.5, 2.6, 2.7, 2.8, 2.95):
                sample(t, 'command')
            self.assertEqual(c.session.phase, 'results')
            self.assertIn('BK001', {row['id'] for row in c.session.results})
