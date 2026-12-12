import argparse
from pathlib import Path

from .catalog import Catalog
from .settings import Settings


def main():
    parser = argparse.ArgumentParser(description='Seed the demonstration catalog without replacing existing rows.')
    parser.add_argument('--database', type=Path, default=Settings.database)
    args = parser.parse_args()
    Catalog(args.database).initialize()
    print(f'Catalog ready at {args.database.resolve()}')


if __name__ == '__main__':
    main()
