CREATE TABLE IF NOT EXISTS books (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    category TEXT NOT NULL,
    isbn TEXT NOT NULL UNIQUE,
    shelf TEXT NOT NULL,
    available INTEGER NOT NULL CHECK (available >= 0),
    total INTEGER NOT NULL CHECK (total >= available),
    description TEXT NOT NULL
);
