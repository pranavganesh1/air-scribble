import json
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ('title', 'author', 'category', 'isbn', 'id')


def normalize(value: str) -> str:
    value = unicodedata.normalize('NFKD', value.casefold())
    return ' '.join(''.join(c if c.isalnum() else ' ' for c in value
                            if not unicodedata.combining(c)).split())


class Catalog:
    def __init__(self, path: Path):
        self.path = path

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.create_function('normalized', 1, normalize, deterministic=True)
        return db

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        records = json.loads((HERE / 'books.json').read_text(encoding='utf-8'))
        with closing(self.connect()) as db, db:
            db.executescript((HERE / 'schema.sql').read_text(encoding='utf-8'))
            db.executemany('INSERT INTO books VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) '
                           'ON CONFLICT(id) DO NOTHING', records)

    def search(self, query: str, limit: int = 10) -> list[dict]:
        phrase = normalize(query)
        if not phrase:
            return []
        compact = phrase.replace(' ', '')
        scores = []
        arguments = []
        for field in FIELDS:
            term = compact if field in ('isbn', 'id') else phrase
            value = f'normalized({field})'
            scores.append(f'CASE WHEN {value} = ? THEN 3 WHEN {value} LIKE ? '
                          f'THEN 2 WHEN {value} LIKE ? THEN 1 ELSE 0 END')
            arguments.extend((term, f'{term}%', f'%{term}%'))
        sql = (f'SELECT *, max({", ".join(scores)}) AS rank FROM books '
               'WHERE rank > 0 ORDER BY rank DESC, title, id LIMIT ?')
        with closing(self.connect()) as db:
            return [{key: row[key] for key in row.keys() if key != 'rank'}
                    for row in db.execute(sql, (*arguments, limit))]
