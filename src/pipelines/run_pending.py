import argparse
from datetime import date

from sqlalchemy import text

from src.pipelines.batch_inference import run_inference
from src.pipelines.database import get_engine


def get_pending_engagements(
    from_date: date,
) -> list[str]:
    engine = get_engine()

    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("""
                    SELECT DISTINCT e.engagement_id
                    FROM engagements AS e
                    JOIN findings AS f
                        ON e.engagement_id = f.engagement_id
                    WHERE e.started_at >= :from_date
                      AND NOT EXISTS (
                          SELECT 1
                          FROM model_predictions AS p
                          WHERE p.finding_id = f.finding_id
                      )
                    ORDER BY e.engagement_id
                """),
                {"from_date": from_date},
            )

            return list(result.scalars().all())

    finally:
        engine.dispose()


def process_pending(
    engagement_ids: list[str],
    dry_run: bool = False,
) -> None:
    print(f"Pending engagements: {len(engagement_ids)}")

    if not engagement_ids:
        print("No pending engagements found.")
        return

    for engagement_id in engagement_ids:
        print(f"\nEngagement: {engagement_id}")

        if dry_run:
            continue

        run_inference(engagement_id)

    if dry_run:
        print("\nDry run completed. No predictions written.")
    else:
        print("\nPending engagement processing completed.")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--from-date",
        type=date.fromisoformat,
        required=True,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    pending = get_pending_engagements(args.from_date)

    process_pending(
        pending,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
