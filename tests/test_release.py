"""Reading the release's events tables."""

import numpy as np

from analysis import release

EVENTS = """trial_type\tonset\tduration\tonset_in_video\tframe_start\tframe_stop\tbutton\tstim_file
Repetition\t0.016\t1.0\t0.0\t0\t59\tn/a\tsub-01/ses-003/game_replays/sub-01_ses-003_task-mario_run-01_level-w3l3_rep-000_recording.mp4
Action/Right\t0.1\t0.1\t0.083\t5\t10\tRIGHT\tn/a
Action/Jump\t0.2\t0.05\t0.183\t11\t13\tA\tn/a
Action/Start\t0.3\t0.05\t0.283\t17\t19\tSTART\tn/a
LevelCompleted\t0.9\t0.0\t0.883\t53\t53\tn/a\tn/a
Repetition\t2.0\t0.5\t0.0\t0\t29\tn/a\tsub-01/ses-003/game_replays/sub-01_ses-003_task-mario_run-01_level-w3l3_rep-001_recording.mp4
Action/Run\t2.1\t0.1\t0.1\t6\t29\tB\tn/a
PlayerDied/Fall\t2.4\t0.0\t0.4\t24\t24\tn/a\tn/a
"""


def test_repetitions_and_buttons(tmp_path):
    path = tmp_path / "sub-01_ses-003_task-mario_run-01_desc-annotated_events.tsv"
    path.write_text(EVENTS)
    reps = release.repetitions(path)
    assert list(reps["name"]) == [
        "sub-01_ses-003_task-mario_run-01_level-w3l3_rep-000",
        "sub-01_ses-003_task-mario_run-01_level-w3l3_rep-001",
    ]
    assert list(reps["n_frames"]) == [60, 30]
    assert list(reps["completed"]) == [True, False]
    assert list(reps["died"]) == [False, True]
    assert list(reps["first_in_run"]) == [True, False]

    first = release.button_presses(path, reps.iloc[0])
    assert first.shape == (60, 6)
    right, jump = release.BUTTONS.index("RIGHT"), release.BUTTONS.index("A")
    assert first[5:11, right].all() and first[:, right].sum() == 6
    assert first[11:14, jump].all() and first[:, jump].sum() == 3
    assert first.sum() == 9  # START is not one of the six buttons

    second = release.button_presses(path, reps.iloc[1])
    run = release.BUTTONS.index("B")
    assert second[6:, run].all() and second.sum() == 24


def test_bk2_relpath():
    assert release.bk2_relpath("sub-01_ses-003_task-mario_run-01_level-w3l3_rep-000") == (
        "sub-01/ses-003/gamelogs/sub-01_ses-003_task-mario_level-w3l3_rep-000.bk2")


def test_parse_name():
    parts = release.parse_name("sub-05_ses-011_task-mario_run-04_level-w8l2_rep-001")
    assert parts == {"subject": "sub-05", "session": "ses-011", "run": "run-04",
                     "level": "w8l2", "rep": "001"}
    assert np.isscalar(parts["rep"])
