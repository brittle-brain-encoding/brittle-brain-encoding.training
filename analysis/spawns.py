"""Human button sequences that spawn the PPO agent across each training level.

Follows ppo_study's `player_actions_for_ppo.py`: for each level, the first
repetition of one subject (in name order) that the player finished without dying
gives a full sequence of 9-button presses; at each reset, the environment replays
a random prefix of it (up to 80 %) to start the agent at a random point.

Two adaptations to the release (decision 0005):

- the repetition is chosen from the release's events: a `LevelCompleted` and no
  `PlayerDied/*` event inside it, where ppo_study read `lives == 2` on the last
  frame of its emulator replay;
- the presses are read from the repetition's .bk2 file in cneuromod.all's
  `mario/bids`, skipping the first movie step when the repetition is the first of
  its run, as `make_dataset.py` did when it replayed it.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis import release
from analysis.datasets.splitting import CATEGORIES


def select(gamelogs_dir, subject, category, levels=None):
    """One row per level of `category` (or of `levels`, for run-smoke): the
    repetition whose presses spawn the agent."""
    tables = [release.repetitions(f) for f in release.events_files(gamelogs_dir, [subject])]
    reps = pd.concat([t for t in tables if len(t)], ignore_index=True)
    wanted = [lvl for lvl in CATEGORIES[category] if levels is None or lvl in levels]
    reps = reps[reps["level"].isin(wanted)]
    reps = reps[reps["completed"] & ~reps["died"]]
    # ppo_study's file had no run in its names: sort as it did.
    reps = reps.assign(bk2=reps["name"].map(release.bk2_relpath))
    reps = reps.sort_values("bk2").drop_duplicates("level")
    missing = sorted(set(wanted) - set(reps["level"]))
    if missing:
        raise ValueError(f"No completed repetition without a death for {subject} on {missing}")
    return reps.sort_values("level").reset_index(drop=True)


def write(selection, bids_dir, out_path):
    """Read each selected .bk2 and write `{level: (n_frames, 9) actions}` to HDF5."""
    from analysis.ppo.emulation import read_bk2_actions

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5:
        for row in selection.to_dict("records"):
            path = Path(bids_dir) / row["bk2"]
            if not path.is_file():
                raise FileNotFoundError(f"{path} is not fetched: run `invoke fetch-bk2`.")
            actions = read_bk2_actions(path, skip_first_step=row["first_in_run"])
            h5.create_dataset(row["level"], data=np.array(actions))
            h5[row["level"]].attrs["repetition"] = row["name"]
