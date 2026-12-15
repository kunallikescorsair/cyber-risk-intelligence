import csv
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"

load_dotenv(PROJECT_ROOT / ".env")

TABLES = {
    "clients": 25,
    "engagements": 70,
    "assets": 2115,
    "findings": 20_000,
    "triage_decisions": 20_000,
}


def seed_database() -> None:
    with (
        psycopg.connect(
            host=os.environ["POSTGRES_HOST"],
            port=os.environ["POSTGRES_PORT"],
            dbname=os.environ["POSTGRES_DB"],
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
        ) as connection,
        connection.cursor() as cursor,
    ):
        # Prevent accidental duplicate data loading.

        for table in TABLES:
            cursor.execute(
                sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table))
            )

            result = cursor.fetchone()

            if result is None or result[0] != 0:
                raise RuntimeError(f"Table {table} is not empty. Seeding cancelled.")

        # Load tables in foreign-key dependency order.

        for table, expected_count in TABLES.items():
            file_path = DATA_DIR / f"{table}.csv"

            with file_path.open("r", encoding="utf-8", newline="") as file:
                columns = next(csv.reader(file))

            copy_query = sql.SQL(
                "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE)"
            ).format(
                sql.Identifier(table),
                sql.SQL(", ").join(sql.Identifier(column) for column in columns),
            )

            with (
                file_path.open("rb") as file,
                cursor.copy(copy_query) as copy,
            ):
                while chunk := file.read(1024 * 1024):
                    copy.write(chunk)

            cursor.execute(
                sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table))
            )

            result = cursor.fetchone()

            if result is None or result[0] != expected_count:
                raise RuntimeError(f"Unexpected record count for {table}.")

            print(f"{table:<20} {result[0]:>7,} records loaded")

        # Validate temporal integrity.

        cursor.execute("""
                SELECT COUNT(*)
                FROM findings AS f
                JOIN triage_decisions AS t
                    ON f.finding_id = t.finding_id
                JOIN engagements AS e
                    ON f.engagement_id = e.engagement_id
                WHERE f.detected_at < e.started_at
                   OR f.snapshot_at < f.detected_at
                   OR t.reviewed_at <= f.snapshot_at
                   OR t.reviewed_at > e.completed_at
            """)

        result = cursor.fetchone()

        if result is None or result[0] != 0:
            raise RuntimeError("Temporal integrity validation failed.")

    print("\nDatabase population successful.")
    print("All integrity checks passed.")


if __name__ == "__main__":
    seed_database()
