"""Model inputs built from the release's videos and button presses.

One HDF5 file per subject (`inputs_sub-XX.h5`), one group per repetition, named
after it (`sub-01_ses-003_task-mario_run-01_level-w3l3_rep-000`), holding:

- `gray`    uint8 (n_frames, 84, 84): each video frame, grayscaled then resized to
  84 x 84, exactly the first two steps of `preprocess_frames`;
- `actions` bool (n_frames, 6): buttons held on each frame (`release.BUTTONS`);
- attributes `onset` (s from the start of the run), `level`, `completed`, `died`,
  `first_in_run`, `video`.

The samples the models see are rebuilt from `gray` by `stack_samples`, which is
numerically identical to calling `preprocess_frames` on each window of 16 raw
frames (as `preprocess_dataset.py` did in ppo_study): sample `i` covers raw frames
`i` to `i + 15`, its target action is the one of raw frame `i + 16`, and its time
is that of raw frame `i + 15`. Storing grayscale frames rather than stacked floats
makes the file 16 times smaller; `tests/test_inputs.py` checks the identity.
"""

from pathlib import Path

import cv2
import h5py
import numpy as np
from joblib import Parallel, delayed

from analysis import release

N_FRAME = 4
DOWNSAMPLE = 4
CONTEXT = N_FRAME * DOWNSAMPLE  # 16 raw frames per sample


def gray_frames(rgb_frames):
    """uint8 (n, 84, 84): grayscale then 84 x 84 resize, as in `preprocess_frames`."""
    return np.stack([
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (84, 84)) for f in rgb_frames
    ])


def stack_samples(gray, n_frame=N_FRAME, downsample=DOWNSAMPLE, as_uint8=False):
    """Stacked samples (n - 16, 4, 84, 84) from per-frame grayscale images.

    Within a window of 16 raw frames, `preprocess_frames` keeps, for each of the 4
    output frames, the max of raw frames (4k + 2, 4k + 3). The max commutes with
    the division by 255, so it is taken on uint8 and divided at the end.
    With `as_uint8`, returns the uint8 values (divide by 255 to get the floats).
    """
    gray = np.asarray(gray)
    n = len(gray) - n_frame * downsample
    if n <= 0:
        empty = np.zeros((0, n_frame, 84, 84), dtype=np.uint8 if as_uint8 else np.float32)
        return empty
    pair_max = np.maximum(gray[:-1], gray[1:])  # pair_max[t] = max(gray[t], gray[t + 1])
    offsets = [downsample * k + downsample - 2 for k in range(n_frame)]  # 2, 6, 10, 14
    samples = np.stack([pair_max[o: o + n] for o in offsets], axis=1)
    if as_uint8:
        return samples
    return samples.astype(np.float32) / 255.0


def load_samples(group):
    """(frames float32 (n - 16, 4, 84, 84), target actions bool (n - 16, 6)) of a group."""
    gray = group["gray"][:]
    return stack_samples(gray), group["actions"][CONTEXT:]


def sample_onsets(group):
    """Time of each sample (s from the start of the run): its last context frame."""
    n = group["gray"].shape[0] - CONTEXT
    return group.attrs["onset"] + (np.arange(n) + CONTEXT - 1) / release.FRAME_RATE


def _build_one(gamelogs_dir, rep, tmp_dir):
    """Decode one repetition into a temporary .npz; return (name, warning or None)."""
    rep = dict(rep)
    out = Path(tmp_dir) / f"{rep['name']}.npz"
    if out.is_file():
        return rep["name"], None
    video = Path(gamelogs_dir) / rep["video"]
    rgb = release.read_video(video)
    actions = release.button_presses(rep["events"], rep)
    warning = None
    if len(rgb) != len(actions):
        warning = (f"{rep['name']}: {len(rgb)} video frames, {len(actions)} in events; "
                   f"kept the first {min(len(rgb), len(actions))}")
        n = min(len(rgb), len(actions))
        rgb, actions = rgb[:n], actions[:n]
    np.savez(out, gray=gray_frames(rgb), actions=actions)
    return rep["name"], warning


def build_subject(gamelogs_dir, subject, out_path, tmp_dir, sessions=None, n_jobs=1):
    """Write the inputs file of one subject; return the warnings met.

    Repetitions whose video content is missing (not fetched) are skipped with a
    warning, never fetched: run `invoke fetch` first.
    """
    tables = [release.repetitions(f)
              for f in release.events_files(gamelogs_dir, [subject], sessions)]
    tables = [t for t in tables if len(t)]
    if not tables:
        raise FileNotFoundError(
            f"No events tables for {subject} under {gamelogs_dir}: run `invoke fetch`.")
    import pandas as pd

    reps = pd.concat(tables, ignore_index=True)
    present = reps["video"].map(lambda v: (Path(gamelogs_dir) / v).is_file())
    warnings = [f"{n}: video not fetched, skipped" for n in reps.loc[~present, "name"]]
    reps = reps[present]
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_build_one)(gamelogs_dir, row, tmp_dir) for row in reps.to_dict("records")
    )
    warnings += [w for _, w in results if w]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(out_path) + ".partial")
    with h5py.File(partial, "w") as h5:
        for rep in reps.to_dict("records"):
            data = np.load(Path(tmp_dir) / f"{rep['name']}.npz")
            group = h5.create_group(rep["name"])
            group.create_dataset("gray", data=data["gray"], chunks=(1, 84, 84),
                                 compression="gzip", compression_opts=4, shuffle=True)
            group.create_dataset("actions", data=data["actions"])
            for key in ("onset", "level", "completed", "died", "first_in_run", "video"):
                group.attrs[key] = rep[key]
    partial.rename(out_path)
    return reps, warnings
