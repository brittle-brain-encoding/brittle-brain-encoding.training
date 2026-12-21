"""The training wrapper still gives ppo_study's observations (issue #1).

`CustomWrapper` now keeps each frame after `gray_frame` instead of the raw RGB frame.
These tests rebuild ppo_study's raw stack beside it and check that ppo_study's
`preprocess_frames` (analysis/ppo/preprocess.py, unchanged) gives equal arrays. The
profiling counters (`CustomWrapper.pop_stats`) count what was run, and change nothing.
Resets from snapshots (issue #2) give what a replay gives, frame for frame. A wrapper
set to another's state (exact resume) continues as it does.
"""

from collections import deque
from pathlib import Path

import numpy as np
import pytest

from analysis.ppo.env import (
    SNAPSHOT_EVERY,
    CustomWrapper,
    gray_frame,
    preprocess_frames,
    stack_gray_frames,
)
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
        self.frames = 0  # emulator frames run

    def reset(self):
        obs, info = self.env.reset()
        self.raw.extend([obs.copy()] * 16)
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.frames += 1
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


class _FakeEmulator:
    """A stand-in for stable-retro: random frames, a game that ends at given frames."""

    def __init__(self, end_at):
        self.rng = np.random.default_rng(1)
        self.end_at = set(end_at)
        self.frames = 0  # emulator frames run, by `step`
        self.resets = 0

    def _frame(self):
        return self.rng.integers(0, 256, size=(224, 240, 3), dtype=np.uint8)

    def reset(self):
        self.resets += 1
        return self._frame(), {}

    def step(self, action):
        self.frames += 1
        info = {"time": 400, "player_x_posHi": 0, "player_x_posLo": self.frames % 256,
                "lives": 2, "score": 0}
        return self._frame(), 0.0, self.frames in self.end_at, False, info


def test_counters_follow_steps_and_resets():
    spawn_presses = np.zeros((60, 9), dtype=bool)
    emulator = _FakeEmulator(end_at=[])
    env = CustomWrapper(emulator, spawn_presses)
    expected = np.random.default_rng(2024)  # the wrapper's own stream of replay lengths
    env.reset()
    first = int(expected.integers(48))
    stats = env.pop_stats()
    assert stats.pop("reset_s") > 0
    assert stats == {"steps": 0, "step_frames": 0, "resets": 1, "reset_frames": first}
    assert env.pop_stats() == {"steps": 0, "step_frames": 0, "resets": 0,
                               "reset_frames": 0, "reset_s": 0.0}
    # the game ends on the 2nd frame of the 3rd step, which resets before its 3rd frame
    emulator.end_at = {emulator.frames + 10}
    for _ in range(5):
        env.step(1)
    second = int(expected.integers(48))
    stats = env.pop_stats()
    assert stats["steps"] == 5
    assert stats["step_frames"] == 4 * 4 + 2
    assert stats["resets"] == 1
    assert stats["reset_frames"] == second
    assert stats["reset_s"] > 0
    assert emulator.frames == first + 18 + second
    assert emulator.resets == 2


def test_counters_on_a_replay_leave_observations_unchanged():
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
    expected = np.random.default_rng(2024)
    n_steps = n_resets = replayed = 0
    try:
        for step in range(300):
            if step % 100 == 0:
                obs = env.reset()
                n_resets += 1
                replayed += int(expected.integers(48))
            else:
                obs, _, done, _ = env.step(int(rng.integers(12)))
                n_steps += 1
                if done:
                    n_resets += 1
                    replayed += int(expected.integers(48))
            assert np.array_equal(np.array(obs),
                                  np.array(ppo_study_preprocess_frames(recorder.raw, 4, 4)))
        stats = env.pop_stats()
        assert stats["steps"] == n_steps
        assert stats["resets"] == n_resets
        assert stats["reset_frames"] == replayed
        assert stats["step_frames"] <= 4 * n_steps
        assert stats["step_frames"] + stats["reset_frames"] == recorder.frames
    finally:
        emulator.close()


class _RawLog:
    """Passes calls to the emulator and logs stable-retro's own reward and end flags,
    which the scenario reads as changes from the previous frame's RAM."""

    def __init__(self, env):
        self.env = env
        self.em, self.data = env.em, env.data
        self.log = []

    def reset(self):
        return self.env.reset()

    def step(self, action):
        out = self.env.step(action)
        self.log.append(out[1:4])
        return out


@pytest.mark.parametrize("snapshot_every", [SNAPSHOT_EVERY, 1])
def test_snapshot_resets_match_replayed_resets(snapshot_every):
    """With `snapshot_every=1`, every reset lands on a snapshot and replays no press,
    so the reset's own `update_ram` is all that sets the RAM the next frame reads."""
    if not (STIMULI / "SuperMarioBros-Nes" / "rom.nes").is_file():
        pytest.skip("needs fetched data: run `invoke fetch-stimuli` first")
    import retro

    retro.data.Integrations.add_custom_path(str(STIMULI.resolve()))
    emulator = retro.make("SuperMarioBros-Nes", inttype=retro.data.Integrations.CUSTOM_ONLY,
                          state="Level1-1", render_mode=None)
    # random B and A, always RIGHT, never START, SELECT or LEFT: Mario runs and the
    # screen scrolls, so the scenario's reward (a change in scroll) checks the RAM a
    # restored reset leaves for its first frame (Level1-1 scrolls from frame 162 on)
    spawn_presses = np.random.default_rng(0).integers(0, 2, size=(400, 9)).astype(bool)
    spawn_presses[:, [2, 3, 6]] = False
    spawn_presses[:, 7] = True

    def play(snapshot_every):
        raw = _RawLog(emulator)
        env = CustomWrapper(raw, spawn_presses, snapshot_every=snapshot_every)
        actions = np.random.default_rng(1)
        out = []
        for step in range(400):
            if step % 50 == 0:
                obs, rest = env.reset(), None  # replays up to 319 spawn presses
            else:
                first = len(raw.log)
                obs, *rest = env.step(int(actions.integers(12)))
                rest.append(raw.log[first])  # the step's first frame, read against the reset's
            out.append((np.array(obs), rest, emulator.get_ram().copy()))
        return out, env.pop_stats()

    try:
        replayed, replayed_stats = play(None)
        restored, restored_stats = play(snapshot_every)
    finally:
        emulator.close()
    for (obs_a, rest_a, ram_a), (obs_b, rest_b, ram_b) in zip(replayed, restored):
        assert np.array_equal(obs_a, obs_b)
        assert rest_a == rest_b
        assert np.array_equal(ram_a, ram_b)
    assert replayed_stats["resets"] == restored_stats["resets"] == 8
    assert restored_stats["reset_frames"] < replayed_stats["reset_frames"]
    assert any(rest and rest[-1][0] > 0 for _, rest, _ in restored)  # it scrolled


def _continue(env, actions):
    """Observations, rewards and end flags of `env` over `actions`, then its counters."""
    out = []
    for action in actions:
        obs, reward, done, _ = env.step(int(action))
        out.append((np.array(obs), reward, done))
    return out, env.pop_stats()


@pytest.mark.parametrize("snapshot_every", [SNAPSHOT_EVERY, None])
def test_state_continues_the_same_sequence(snapshot_every):
    """A wrapper set to another's state (exact resume) steps and resets as it does."""
    from _fake_retro import SavableEmulator

    spawn_presses = np.zeros((60, 9), dtype=bool)
    actions = np.random.default_rng(3).integers(12, size=330)
    first, twin = (CustomWrapper(SavableEmulator(), spawn_presses,
                                 snapshot_every=snapshot_every) for _ in range(2))
    for env in (first, twin):
        env.reset()
        _continue(env, actions[:30])
    state = first.get_state()  # twin: the same, without get_state
    resumed = CustomWrapper(SavableEmulator(), spawn_presses, snapshot_every=snapshot_every)
    resumed.set_state(state)
    assert first.rng.bit_generator.state == twin.rng.bit_generator.state
    expected, expected_stats = _continue(first, actions[30:])
    twin_out, twin_stats = _continue(twin, actions[30:])
    got, got_stats = _continue(resumed, actions[30:])
    assert expected_stats["resets"] >= 3  # resets drew from the restored stream
    for (obs_a, rew_a, done_a), (obs_t, rew_t, done_t), (obs_b, rew_b, done_b) in zip(
            expected, twin_out, got):
        assert np.array_equal(obs_a, obs_t) and np.array_equal(obs_a, obs_b)
        assert rew_a == rew_t == rew_b and done_a == done_t == done_b
    for key in ("steps", "step_frames", "resets", "reset_frames"):
        assert expected_stats[key] == twin_stats[key] == got_stats[key]


def test_state_continues_the_same_game_on_the_emulator():
    """Exact resume on Level1-1: same observations, flags and RAM as without a stop."""
    if not (STIMULI / "SuperMarioBros-Nes" / "rom.nes").is_file():
        pytest.skip("needs fetched data: run `invoke fetch-stimuli` first")
    import retro

    retro.data.Integrations.add_custom_path(str(STIMULI.resolve()))
    emulator = retro.make("SuperMarioBros-Nes", inttype=retro.data.Integrations.CUSTOM_ONLY,
                          state="Level1-1", render_mode=None)
    spawn_presses = np.random.default_rng(0).integers(0, 2, size=(400, 9)).astype(bool)
    spawn_presses[:, [2, 3, 6]] = False  # no START, SELECT or LEFT: Mario runs right
    spawn_presses[:, 7] = True
    actions = np.random.default_rng(1).integers(12, size=400)

    def play(env, raw, steps):
        out = []
        for step in steps:
            if step % 50 == 0:
                obs, rest = env.reset(), None
            else:
                first = len(raw.log)
                obs, *rest = env.step(int(actions[step]))
                rest.append(raw.log[first])
            out.append((np.array(obs), rest, emulator.get_ram().copy()))
        return out

    try:
        raw = _RawLog(emulator)
        env = CustomWrapper(raw, spawn_presses, snapshot_every=SNAPSHOT_EVERY)
        play(env, raw, range(75))
        state = env.get_state()
        expected = play(env, raw, range(75, 400))
        raw = _RawLog(emulator)
        resumed = CustomWrapper(raw, spawn_presses, snapshot_every=SNAPSHOT_EVERY)
        resumed.set_state(state)
        got = play(resumed, raw, range(75, 400))
    finally:
        emulator.close()
    for (obs_a, rest_a, ram_a), (obs_b, rest_b, ram_b) in zip(expected, got):
        assert np.array_equal(obs_a, obs_b)
        assert rest_a == rest_b
        assert np.array_equal(ram_a, ram_b)
