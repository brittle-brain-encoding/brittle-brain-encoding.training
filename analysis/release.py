"""Read the Algonauts 2027 release: repetitions, button presses, video frames.

The release (`courtois-neuromod/algonauts_2027.competitors`) holds, for each run of
the `mario` task, one annotated events table
(`mario/gamelogs/sub-XX/ses-YYY/game_events/*_desc-annotated_events.tsv`) and, for
each repetition of a level, one `.mp4` replay
(`mario/gamelogs/sub-XX/ses-YYY/game_replays/*_recording.mp4`, 240 x 224, 60 fps).

In an events table:

- a `Repetition` row gives the onset of a repetition in the run, its duration, its
  last frame (`frame_stop`, so the video has `frame_stop + 1` frames) and its video
  (`stim_file`);
- an `Action/*` row gives a button held from `frame_start` to `frame_stop`
  (inclusive, relative to its repetition) and the raw button (`button`);
- every other row (`LevelCompleted`, `PlayerDied/*`, ...) falls inside exactly one
  repetition, by onset.

A repetition is named after its video, without `_recording.mp4`:
`sub-01_ses-003_task-mario_run-01_level-w3l3_rep-000`.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

FRAME_RATE = 60
# The six buttons the models use, in the order of ppo_study's USED_BUTTONS:
# [run(B), up, down, left, right, jump(A)].
BUTTONS = ("B", "UP", "DOWN", "LEFT", "RIGHT", "A")

_NAME = re.compile(
    r"(?P<subject>sub-\d+)_(?P<session>ses-\d+)_task-mario_(?P<run>run-\d+)_"
    r"level-(?P<level>w\dl\d)_rep-(?P<rep>\d+)"
)


def parse_name(name):
    """Split a repetition name into subject, session, run, level and rep."""
    match = _NAME.search(name)
    if match is None:
        raise ValueError(f"Not a repetition name: {name}")
    return match.groupdict()


def bk2_relpath(name):
    """Path of a repetition's .bk2 replay, relative to cneuromod.all's `mario/bids`.

    The bids dataset names a replay like the release, without the run:
    `sub-01/ses-003/gamelogs/sub-01_ses-003_task-mario_level-w3l3_rep-000.bk2`.
    """
    parts = parse_name(name)
    stem = re.sub(r"_run-\d+", "", name)
    return f"{parts['subject']}/{parts['session']}/gamelogs/{stem}.bk2"


def events_files(gamelogs_dir, subjects=None, sessions=None):
    """Sorted annotated events tables under the release's `mario/gamelogs`.

    Only tables whose content is present: an annexed file not fetched yet is a
    broken symlink, and is left out.
    """
    files = sorted(f for f in Path(gamelogs_dir).glob(
        "sub-*/ses-*/game_events/*_desc-annotated_events.tsv") if f.is_file())
    if subjects:
        files = [f for f in files if f.parts[-4] in subjects]
    if sessions:
        files = [f for f in files if f.parts[-3] in sessions]
    return files


def read_events(path):
    """Read one events table, keeping `n/a` as missing values."""
    return pd.read_csv(path, sep="\t", na_values=["n/a"], keep_default_na=False)


def repetitions(events_path):
    """One row per repetition of an events table, with what the pipeline needs.

    Columns: `name`, `subject`, `session`, `run`, `level`, `rep`, `onset` (s from
    the start of the run), `duration` (s), `n_frames`, `video` (path relative to
    `mario/gamelogs`), `completed` (a `LevelCompleted` event falls inside the
    repetition), `died` (a `PlayerDied/*` event does), `first_in_run` (the first
    `Repetition` row of its events table) and `events` (the table's path).
    Repetitions without a video are dropped.
    """
    events = read_events(events_path)
    reps = events[events["trial_type"] == "Repetition"].reset_index(drop=True)
    rows = []
    for i, rep in reps.iterrows():
        if not isinstance(rep["stim_file"], str) or not rep["stim_file"].endswith(".mp4"):
            continue
        start, stop = rep["onset"], rep["onset"] + rep["duration"]
        inside = events[(events["onset"] >= start) & (events["onset"] <= stop)]
        name = Path(rep["stim_file"]).name.removesuffix("_recording.mp4")
        rows.append({
            "name": name,
            **parse_name(name),
            "onset": float(rep["onset"]),
            "duration": float(rep["duration"]),
            "n_frames": int(rep["frame_stop"]) + 1,
            "video": rep["stim_file"],
            "completed": bool((inside["trial_type"] == "LevelCompleted").any()),
            "died": bool(inside["trial_type"].str.startswith("PlayerDied").any()),
            "first_in_run": i == 0,
            "events": str(events_path),
        })
    return pd.DataFrame(rows)


def button_presses(events_path, rep_row):
    """Boolean array (n_frames, 6) of the buttons held on each frame of a repetition.

    Built from the `Action/*` rows whose onset falls inside the repetition; a press
    covers `frame_start` to `frame_stop` inclusive. Columns follow `BUTTONS`.
    """
    events = read_events(events_path)
    start, stop = rep_row["onset"], rep_row["onset"] + rep_row["duration"]
    actions = events[
        events["trial_type"].str.startswith("Action/")
        & (events["onset"] >= start)
        & (events["onset"] <= stop)
        & events["button"].isin(BUTTONS)
    ]
    pressed = np.zeros((rep_row["n_frames"], len(BUTTONS)), dtype=bool)
    for _, row in actions.iterrows():
        col = BUTTONS.index(row["button"])
        pressed[int(row["frame_start"]): int(row["frame_stop"]) + 1, col] = True
    return pressed


def read_video(path):
    """Decode a replay video into an RGB uint8 array (n_frames, height, width, 3)."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video {path} (is its content fetched?)")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return np.stack(frames)
