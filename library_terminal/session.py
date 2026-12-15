import math
import string

ALPHANUMERIC = frozenset(string.ascii_uppercase + string.digits)
QUERY_LIMIT = 80
PAGE_SIZE = 4


class Session:
    """Event-loop-owned kiosk state. A canceled job keeps its slot until it returns."""

    def __init__(self, catalog, confidence=.35):
        self.catalog = catalog
        self.confidence = confidence
        self.phase = 'welcome'
        self.previous = 'welcome'
        self.query = ''
        self.results = []
        self.book = None
        self.detail_back = 'results'
        self.suggestions = []
        self.page = 0
        self.generation = 0
        self.sequence = 0
        self.pending = None
        self.prediction = None

    def page_rows(self):
        start = self.page * PAGE_SIZE
        return self.results[start:start + PAGE_SIZE]

    def targets(self):
        if self.phase == 'welcome':
            return ['START']
        if self.phase == 'confirm':
            return ['BACK', 'CONFIRM_END']
        if self.phase == 'details':
            return ['BACK', 'END']
        if self.phase == 'results':
            pages = (['PREVIOUS'] if self.page else [])
            if (self.page + 1) * PAGE_SIZE < len(self.results):
                pages.append('NEXT')
            return ['BACK', 'END', *pages, *('BOOK:' + row['id'] for row in self.page_rows())]
        controls = ['PAUSE' if self.phase == 'writing' else 'RESUME', 'END']
        if self.query.strip():
            controls.extend(['SPACE', 'DELETE', 'CLEAR', 'SEARCH'])
            controls.extend('SUGGEST:' + row['id'] for row in self.suggestions)
        return controls

    def begin_clip(self):
        if self.phase != 'writing' or self.pending is not None:
            return None
        self.sequence += 1
        self.pending = self.generation, self.sequence
        return self.pending

    def complete_clip(self, token, label, confidence):
        if token is None or token != self.pending:
            return
        self.pending = None
        if token[0] != self.generation or self.phase != 'writing':
            return
        accepted = (label in ALPHANUMERIC and math.isfinite(confidence)
                    and confidence >= self.confidence and len(self.query) < QUERY_LIMIT)
        self.prediction = {'label': label, 'accepted': accepted,
                           'confidence': confidence if math.isfinite(confidence) else 0}
        if accepted:
            self.edit(self.query + label)
            self.generation += 1

    def edit(self, query):
        self.query = query
        self.suggestions = self.catalog.search(query, 3)

    def action(self, action):
        if action not in self.targets():
            return False
        self.generation += 1
        self.prediction = None
        if action in ('START', 'RESUME'):
            self.phase = 'writing'
        elif action == 'PAUSE':
            self.phase = 'paused'
        elif action == 'SPACE':
            if not self.query.endswith(' ') and len(self.query) < QUERY_LIMIT:
                self.edit(self.query + ' ')
        elif action == 'DELETE':
            self.edit(self.query[:-1])
        elif action == 'CLEAR':
            self.edit('')
        elif action == 'SEARCH':
            self.results = self.catalog.search(self.query, 100)
            self.page = 0
            self.phase = 'results'
        elif action.startswith('BOOK:'):
            self.book = next(row for row in self.page_rows() if row['id'] == action[5:])
            self.detail_back = 'results'
            self.phase = 'details'
        elif action.startswith('SUGGEST:'):
            self.book = next(row for row in self.suggestions if row['id'] == action[8:])
            self.detail_back = self.phase
            self.phase = 'details'
        elif action in ('PREVIOUS', 'NEXT'):
            self.page += 1 if action == 'NEXT' else -1
        elif action == 'BACK':
            self.phase = {'details': self.detail_back, 'results': 'paused', 'confirm': self.previous}[self.phase]
        elif action == 'END':
            self.previous = self.phase
            self.phase = 'confirm'
        elif action == 'CONFIRM_END':
            self.reset()
        return True

    def reset(self):
        self.generation += 1
        self.phase = self.previous = 'welcome'
        self.query = ''
        self.suggestions = []
        self.results = []
        self.book = self.prediction = None
        self.page = 0

    def state(self):
        return {'phase': self.phase, 'query': self.query, 'suggestions': self.suggestions,
                'results': self.page_rows(), 'resultCount': len(self.results), 'page': self.page,
                'book': self.book if self.phase == 'details' else None, 'targets': self.targets(),
                'detailBack': self.detail_back,
                'prediction': self.prediction, 'busy': self.pending is not None,
                'generation': self.generation}
