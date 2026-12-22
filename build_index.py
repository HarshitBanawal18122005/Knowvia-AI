"""Step 2 of 2: turn wikipedia_articles.csv into wikipedia_index.db, the database Knowvia searches.

Run:  python build_index.py            (or: python build_index.py --csv other.csv --db other.db)

It can be stopped at any time with Ctrl + C and continues where it was when you run it again.
A database that is already complete is never changed.
"""
import argparse
import csv
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

BATCH_SIZE = 5_000
MIN_FREE_GB = 5

# Allow unusually long Wikipedia abstracts.
csv.field_size_limit(10_000_000)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path.resolve().parent).free / (1024 ** 3)


def has_table(db, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


def import_articles(db, csv_path: Path, db_path: Path) -> bool:
    """Copy the CSV into the articles table, skipping rows that are already there. False = stopped early."""
    db.execute("CREATE TABLE IF NOT EXISTS articles (id INTEGER PRIMARY KEY, title TEXT, abstract TEXT, url TEXT)")
    done = db.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    print(f"Articles already in the database: {done:,}")

    with csv_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for _ in range(done):
            if next(reader, None) is None:
                print("ERROR: the database has more rows than the CSV. Is this the right CSV? Nothing was changed.")
                return False
        while True:
            if free_gb(db_path) < MIN_FREE_GB:
                print(f"\nSTOPPED: less than {MIN_FREE_GB} GB of disk space is free. Free some space and run this again.")
                return False
            rows = []
            for row in reader:
                rows.append((row.get("title") or "", row.get("abstract") or "", row.get("url") or ""))
                if len(rows) == BATCH_SIZE:
                    break
            if not rows:
                break
            db.executemany("INSERT INTO articles (title, abstract, url) VALUES (?, ?, ?)", rows)
            db.commit()
            done += len(rows)
            print(f"\rImported {done:,} articles", end="", flush=True)
    print()
    return done > 0


def build_search_index(db):
    """Create and fill the full-text index in one step, so it is either complete or not there at all."""
    print("Building the search index. For the full Wikipedia this takes a long time, please wait...")
    db.execute("BEGIN")
    db.execute("""CREATE VIRTUAL TABLE article_search
                  USING fts5(title, abstract, content='articles', content_rowid='id')""")
    db.execute("INSERT INTO article_search (rowid, title, abstract) SELECT id, title, abstract FROM articles")
    db.commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", type=Path, default=Path("wikipedia_articles.csv"))
    parser.add_argument("--db", type=Path, default=Path("wikipedia_index.db"))
    args = parser.parse_args()

    if not args.csv.exists() and not args.db.exists():
        print(f"ERROR: {args.csv} was not found. Run build_dataset.py first.")
        return

    with closing(sqlite3.connect(args.db)) as db:
        db.execute("PRAGMA synchronous = NORMAL")
        db.execute("PRAGMA temp_store = FILE")
        try:
            if has_table(db, "article_search"):
                print(f"{args.db} already has its search index. Nothing to do.")
                return
            if not args.csv.exists():
                print(f"ERROR: {args.csv} was not found, so the import can't continue. The database was not changed.")
                return
            if import_articles(db, args.csv, args.db):
                build_search_index(db)
                print(f"\nDONE: {args.db.resolve()} ({args.db.stat().st_size / 1024 ** 3:.2f} GB)")
                print("Put this path in the .env file as WIKIPEDIA_DB_PATH.")
        except KeyboardInterrupt:
            db.rollback()
            print("\nStopped. What was imported so far is saved: run this again to continue.")


if __name__ == "__main__":
    main()
