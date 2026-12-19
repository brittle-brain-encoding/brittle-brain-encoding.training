"""The release's videos and events against an emulator replay of the .bk2 files.

Needs fetched data (run-smoke fetches it): sub-01 ses-003 videos and events, the
two spawn .bk2 of run-smoke, and the ROM. Skipped when they are absent.

Measured on 2026-12-19 (first 1500 frames): the events' buttons equal the .bk2
presses on every frame; the model inputs built from the video differ from those
built from the emulator by 0.0034 on average (0-1 scale). For the first
repetition of a run, ppo_study's replay skips the first movie step and the release
keeps it, so the release is one frame ahead.
"""

from pathlib import Path

import numpy as np
import pytest

from analysis import release
from analysis.inputs import gray_frames, stack_samples

ROOT = Path(__file__).resolve().parent.parent / "source_data"
GAMELOGS = ROOT / "algonauts_2027.competitors" / "mario" / "gamelogs"
BIDS = ROOT / "cneuromod.all" / "mario" / "bids"
STIMULI = ROOT / "mario.stimuli"
CASES = [
    # (repetition, frames by which the release is ahead of ppo_study's replay)
    ("sub-01_ses-003_task-mario_run-01_level-w3l3_rep-001", 0),
    ("sub-01_ses-003_task-mario_run-02_level-w4l1_rep-000", 1),
]
N_FRAMES = 1500


def _replay(name):
    import retro

    from analysis.ppo.emulation import replay_bk2

    parts = release.parse_name(name)
    events = next(f for f in release.events_files(GAMELOGS, [parts["subject"]], [parts["session"]])
                  if parts["run"] in f.name)
    reps = release.repetitions(events)
    row = reps[reps["name"] == name].iloc[0]
    retro.data.Integrations.add_custom_path(str(STIMULI.resolve()))
    emulator = retro.make("SuperMarioBros-Nes", inttype=retro.data.Integrations.CUSTOM_ONLY,
                          state=f"Level{parts['level'][1]}-{parts['level'][3]}", render_mode=None)
    images, actions, *_ = replay_bk2(str(BIDS / release.bk2_relpath(name)), emulator,
                                     skip_first_step=row["first_in_run"])
    emulator.close()
    return events, row, np.moveaxis(images, 1, -1), np.array(actions)


@pytest.mark.parametrize("name,ahead", CASES)
def test_release_matches_emulator(name, ahead):
    bk2 = BIDS / release.bk2_relpath(name)
    rom = STIMULI / "SuperMarioBros-Nes" / "rom.nes"
    if not (bk2.is_file() and rom.is_file()):
        pytest.skip("needs fetched data: run `invoke run-smoke` first")
    events, row, emulator_frames, bk2_actions = _replay(name)
    pressed = release.button_presses(events, row)[ahead:]
    bk2_pressed = bk2_actions[:, [0, 4, 5, 6, 7, 8]].astype(bool)  # USED_BUTTONS
    n = min(len(pressed), len(bk2_pressed))
    assert np.array_equal(pressed[:n], bk2_pressed[:n])

    video = release.read_video(GAMELOGS / row["video"])[ahead:]
    n = min(len(video), len(emulator_frames), N_FRAMES)
    difference = np.abs(stack_samples(gray_frames(video[:n]))
                        - stack_samples(gray_frames(emulator_frames[:n])))
    assert difference.mean() < 0.02
