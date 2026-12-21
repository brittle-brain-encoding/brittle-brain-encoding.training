"""A stopped PPO run, resumed, is the same training as one that never stopped.

Run A trains 4 episodes straight. Run B is killed during episode 3, after its state
was saved before episode 2 (and after some of episode 2's log rows were written),
resumed up to `max_episode=3`, then extended to 4. Weights and every count in the
logs must be equal, on CPU. With the fake emulator (tests/_fake_retro.py) this runs
everywhere: the workers are forked, so they build the fake in place of stable-retro.
With the ROM, the same on the real emulator.

Each training runs in its own spawned process, as a job does: forking one from
pytest, which already runs threads, can deadlock it.
"""

import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from analysis import train_ppo
from analysis.config import load
from analysis.ppo import env as ppo_env
from analysis.ppo.resume import RESUME_NAME, load_resume, resume_episode

STIMULI = Path(__file__).resolve().parent.parent / "source_data" / "mario.stimuli"
LEVELS = ["w1l1", "w1l2"]
COUNTS = {"env_log.csv": ["episode", "level", "steps", "step_frames", "resets",
                          "reset_frames"],
          "timing_log.csv": ["episode", "steps", "emulator_frames", "resets",
                             "reset_frames"]}


def _cfg(max_episode, **changes):
    overrides = {"device": "cpu", "num_local_steps": 16, "num_epochs": 1, "n_batch": 2,
                 "num_processes": 2, "save_interval": 2, "max_episode": max_episode,
                 **changes}
    return load("ppo", overrides=[f"{k}={v}" for k, v in overrides.items()])


def _fake_env(level, int_path, player_actions):
    from _fake_retro import SavableEmulator

    return ppo_env.CustomWrapper(SavableEmulator(seed=LEVELS.index(level)), player_actions,
                                 snapshot_every=ppo_env.SNAPSHOT_EVERY)


def _job(fake, max_episode, spawns, out_dir, die_at_call):
    """One training job; with `die_at_call`, it dies like a killed job at that
    counters request (1 before episode 0, then one after each episode)."""
    multiprocessing.set_start_method("fork", force=True)  # as a job on Linux
    if fake:
        ppo_env.create_train_env = _fake_env  # inherited by the forked workers
    if die_at_call:
        calls, real = [0], train_ppo.env_stats

        def stats_then_die(envs):
            calls[0] += 1
            if calls[0] == die_at_call:
                envs.close()  # a killed job's workers die with it
                os._exit(1)  # no flush, no cleanup
            return real(envs)

        train_ppo.env_stats = stats_then_die
    train_ppo.train(_cfg(max_episode), spawns, STIMULI, out_dir)


def _run(fake, max_episode, spawns, out_dir, die_at_call=None):
    job = multiprocessing.get_context("spawn").Process(
        target=_job, args=(fake, max_episode, spawns, out_dir, die_at_call))
    job.start()
    job.join()
    return job.exitcode


@pytest.fixture(params=["fake", "rom"])
def fake(request):
    if request.param == "rom" and not (STIMULI / "SuperMarioBros-Nes" / "rom.nes").is_file():
        pytest.skip("needs fetched data: run `invoke fetch-stimuli` first")
    return request.param == "fake"


def test_resumed_run_equals_uninterrupted_run(tmp_path, fake):
    spawns = tmp_path / "spawns.h5"
    rng = np.random.default_rng(0)
    with h5py.File(spawns, "w") as f:
        for level in LEVELS:
            presses = rng.integers(0, 2, size=(60, 9)).astype(bool)
            presses[:, [2, 3]] = False  # no SELECT or START
            f[level] = presses
    stopped, straight = tmp_path / "stopped", tmp_path / "straight"
    # dies after episode 3: episode 2's counters are on disk past the state saved
    # before episode 2, and must be cut on resume
    assert _run(fake, 4, spawns, stopped, die_at_call=5) == 1
    assert resume_episode(stopped) == 2
    assert pd.read_csv(stopped / "env_log.csv")["episode"].max() == 2
    assert _run(fake, 3, spawns, stopped) == 0
    assert resume_episode(stopped) == 3
    assert _run(fake, 4, spawns, stopped) == 0  # extended by one episode
    assert _run(fake, 4, spawns, straight) == 0

    for name in ["ppo_mario.pt", "checkpoints/ppo_mario_ep-2.pt",
                 "checkpoints/ppo_mario_ep-4.pt"]:
        weights_a, weights_b = (torch.load(d / name) for d in (straight, stopped))
        assert weights_a.keys() == weights_b.keys()
        assert all(torch.equal(weights_a[k], weights_b[k]) for k in weights_a)
    assert (straight / "loss_log.csv").read_text() == (stopped / "loss_log.csv").read_text()
    for name, columns in COUNTS.items():
        log_a, log_b = (pd.read_csv(d / name)[columns] for d in (straight, stopped))
        assert list(log_b["episode"].drop_duplicates()) == [0, 1, 2, 3]
        pd.testing.assert_frame_equal(log_a, log_b)

    with pytest.raises(ValueError, match="lr"):
        load_resume(stopped / RESUME_NAME, _cfg(4, lr=2e-4), LEVELS, "cpu")
    load_resume(stopped / RESUME_NAME, _cfg(10), LEVELS, "cpu")  # extending is allowed
