"""The training wrapper still gives ppo_study's observations (issue #1).

`CustomWrapper` now keeps each frame after `gray_frame` instead of the raw RGB frame.
These tests rebuild ppo_study's raw stack beside it and check that ppo_study's
`preprocess_frames` (analysis/ppo/preprocess.py, unchanged) gives equal arrays.
"""

from collections import deque
from pathlib import Path

import numpy as np
import pytest

from analysis.ppo.env import CustomWrapper, gray_frame, preprocess_frames, stack_gray_frames
from analysis.ppo.preprocess import preprocess_frames as ppo_study_preprocess_frames

STIMULI = Path(__file__).resolve().parent.parent / "source_data" / "mario.stimuli"


def test_gray_stack_matches_ppo_study_on_random_frames():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(40, 224, 240, 3), dtype=np.uint8)
    raw, gray = deque(maxlen=16), deque(maxlen=16)
    for frame in rgb:
        raw.append(frame)
        gray.append(gray_frame(frame))
        if len(raw) == 16:
            expected = ppo_study_preprocess_frames(raw, 4, 4)
            assert np.array_equal(stack_gray_frames(gray, 4, 4), expected)
            assert np.array_equal(preprocess_frames(raw, 4, 4), expected)


class _Recorder:
    """Passes calls to the emulator and mirrors ppo_study's raw frame stack."""

    def __init__(self, env):
        self.env = env
        self.raw = deque(maxlen=16)

    def reset(self):
        obs, info = self.env.reset()
        self.raw.extend([obs.copy()] * 16)
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.raw.append(out[0].copy())
        return out


def test_wrapper_matches_ppo_study_on_a_replay():
    if not (STIMULI / "SuperMarioBros-Nes" / "rom.nes").is_file():
        pytest.skip("needs fetched data: run `invoke fetch-stimuli` first")
    import retro

    retro.data.Integrations.add_custom_path(str(STIMULI.resolve()))
    emulator = retro.make("SuperMarioBros-Nes", inttype=retro.data.Integrations.CUSTOM_ONLY,
                          state="Level1-1", render_mode=None)
    rng = np.random.default_rng(0)
    spawn_presses = rng.integers(0, 2, size=(60, 9)).astype(bool)
    recorder = _Recorder(emulator)
    env = CustomWrapper(recorder, spawn_presses)
    try:
        for step in range(300):
            if step % 100 == 0:
                obs = env.reset()  # replays up to 48 spawn presses
            else:
                obs, *_ = env.step(int(rng.integers(12)))
            assert np.array_equal(np.array(obs),
                                  np.array(ppo_study_preprocess_frames(recorder.raw, 4, 4)))
    finally:
        emulator.close()
