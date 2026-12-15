import tempfile
import unittest
from pathlib import Path

from library_terminal.catalog import Catalog
from library_terminal.session import Session
from library_terminal.interaction import Dwell
from library_terminal.motion import MotionClip


class CatalogSessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.catalog = Catalog(Path(folder.name) / 'test.db')
        self.catalog.initialize()
        self.session = Session(self.catalog)

    def test_partial_search_each_field(self):
        self.catalog.initialize()
        for term in ('dun', 'frank her', 'science fic', '978-044117', 'bk 001'):
            with self.subTest(term=term):
                self.assertEqual(self.catalog.search(term)[0]['id'], 'BK001')
        self.assertEqual(self.catalog.search('%'), [])

    def test_workflow_and_stale_predictions(self):
        s = self.session
        s.action('START')
        token = s.begin_clip()
        self.assertIsNone(s.begin_clip())
        s.action('PAUSE')
        s.action('RESUME')
        self.assertIsNone(s.begin_clip())
        s.complete_clip(token, 'X', .98)
        self.assertEqual(s.query, '')
        for label in ('NOTHING', 'OTHER_THINGS', 'D', 'U', 'N', 'N'):
            token = s.begin_clip()
            s.complete_clip(token, label, .98)
            s.complete_clip(token, label, .98)
        self.assertEqual(s.query, 'DUNN')
        s.action('DELETE')
        self.assertIn('SUGGEST:BK001', s.targets())
        self.assertTrue(s.action('SUGGEST:BK001'))
        self.assertEqual(s.state()['book']['id'], 'BK001')
        self.assertTrue(s.action('BACK'))
        self.assertEqual((s.phase, s.query), ('writing', 'DUN'))
        s.action('SPACE')
        s.action('PAUSE')
        s.action('SEARCH')
        self.assertEqual(s.phase, 'results')
        s.action('BOOK:invalid')
        self.assertEqual(s.phase, 'results')
        s.action('BOOK:BK001')
        self.assertEqual(s.state()['book']['shelf'], 'FIC-A03')
        s.action('BACK')
        s.action('BACK')
        s.action('CLEAR')
        self.assertEqual(s.query, '')
        s.action('END')
        s.action('BACK')
        self.assertEqual(s.phase, 'paused')
        s.action('END')
        s.action('CONFIRM_END')
        self.assertEqual(s.phase, 'welcome')
        self.assertEqual(s.results, [])


class InteractionTests(unittest.TestCase):
    def test_dwell_requires_continuity_and_release(self):
        dwell = Dwell(seconds=.5)
        self.assertFalse(dwell.update('START', 0)[1])
        self.assertFalse(dwell.update('START', .6)[1])
        for t in (.7, .8, .9, 1.0):
            self.assertFalse(dwell.update('START', t)[1])
        self.assertTrue(dwell.update('START', 1.12)[1])
        self.assertFalse(dwell.update('CLEAR', 1.22)[1])
        self.assertFalse(dwell.update(None, 1.32, armed=False)[1])
        for t in (1.4, 1.52, 1.65, 1.76, 1.88):
            self.assertFalse(dwell.update('START', t)[1])
        self.assertTrue(dwell.update('START', 2)[1])

    def test_clip_short_expiry_and_settling(self):
        clip = MotionClip(6)
        for i, t in enumerate((0, .2)):
            self.assertIsNone(clip.update(True, t, i))
        clip.update(False, .8, 'idle')
        self.assertEqual(clip.frames, [])
        for i, t in enumerate((1, 1.2, 1.4, 1.6)):
            self.assertIsNone(clip.update(True, t, i))
        self.assertEqual(clip.update(False, 2.2, 'idle'), [0, 1, 2, 3])
        self.assertIsNone(clip.update(False, 3, 'idle'))
