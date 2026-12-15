from unittest.mock import call, patch

from src.pipelines.run_pending import process_pending


def test_pending_engagements_processed():
    with patch("src.pipelines.run_pending.run_inference") as inference:
        process_pending(
            [
                "ENG-061",
                "ENG-062",
            ]
        )

        assert inference.call_args_list == [
            call("ENG-061"),
            call("ENG-062"),
        ]


def test_dry_run_does_not_write_predictions():
    with patch("src.pipelines.run_pending.run_inference") as inference:
        process_pending(
            ["ENG-061"],
            dry_run=True,
        )

        inference.assert_not_called()


def test_empty_pending_queue():
    with patch("src.pipelines.run_pending.run_inference") as inference:
        process_pending([])

        inference.assert_not_called()
