import time
from collections import deque

import cv2
import numpy as np
import retro
import torch
import torch.multiprocessing as mp

from analysis.ppo.emulation import add_unused_buttons

# Added (issue #2): a reset restores the emulator state saved every this many presses
# of the spawn sequence, then replays at most this many minus one.
SNAPSHOT_EVERY = 16


def complex_movement_to_button_presses(action):
    """Convert an action in COMPLEX_MOVEMENT moveset to a binary vector of button presses."""

    # Buttons : [run, up, down, left, right, jump]
    # COMPLEX_MOVEMENT : (A is jump, B is run)
    # 0    ['NOOP']
    # 1    ['right']
    # 2    ['right', 'A']
    # 3    ['right', 'B']
    # 4    ['right', 'A', 'B']
    # 5    ['A']
    # 6    ['left']
    # 7    ['left', 'A']
    # 8    ['left', 'B']
    # 9    ['left', 'A', 'B']
    # 10   ['down']
    # 11   ['up']

    buttons = np.zeros(6, dtype=bool)
    if action in (1, 2, 3, 4):
        buttons[4] = True  # right
    if action in (6, 7, 8, 9):
        buttons[3] = True  # left
    if action in (2, 4, 5, 7, 9):
        buttons[5] = True  # jump
    if action in (3, 4, 8, 9):
        buttons[0] = True  # run
    if action == 10:
        buttons[2] = True  # down
    if action == 11:
        buttons[1] = True  # up
    return buttons


def gray_frame(frame):
    """uint8 84x84: one raw RGB frame grayscaled, then resized (ppo_study's first two steps)."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (84, 84))


def stack_gray_frames(gray_list, n_frame, downsample):
    """The rest of `preprocess_frames`, on frames already passed through `gray_frame`."""
    frame_list = np.array(gray_list, dtype=np.float32) / 255.0
    out_frames = []
    for i in range(n_frame - 1, -1, -1):
        frame = np.stack(
            (frame_list[-i * downsample - 2], frame_list[-i * downsample - 1])
        ).max(axis=0)
        out_frames.append(frame)
    return out_frames


def preprocess_frames(frame_list, n_frame, downsample):
    """Prepprocess the raw frames for the PPO.
    The max of the two last frames is kept for every 'dowsample' frames.
    The frames are resized to 84x84, grayscaled,
    and rescaled to floats in the range [0,1].
    """
    return stack_gray_frames([gray_frame(f) for f in frame_list], n_frame, downsample)


def create_train_env(level, int_path, player_actions):
    """One training environment, its emulator in the calling process.

    stable-retro allows one emulator per process. ppo_study ran each one in an extra
    subprocess through `retrowrapper`, which pickled every frame back through a queue;
    `MultipleEnvironments` now calls this inside each worker instead, so the worker
    is the emulator's only process. Same emulator, wrapper and random streams.
    Resets restore snapshots of the spawn sequence (issue #2, `CustomWrapper`).
    """
    world = level[1]
    stage = level[3]
    retro.data.Integrations.add_custom_path(str(int_path))
    env = retro.make(
        "SuperMarioBros-Nes",
        inttype=retro.data.Integrations.CUSTOM_ONLY,
        state=f"Level{world}-{stage}",
        render_mode=None,
    )
    env = CustomWrapper(env, player_actions, snapshot_every=SNAPSHOT_EVERY)
    return env


class CustomWrapper:
    """Wrapper around the retro environment to preprocess frames and compute reward.

    A reset replays the first `n_actions` presses of a human spawn sequence, `n_actions`
    drawn from `rng`. With `snapshot_every` (added, issue #2), the first reset replays
    the longest sequence a reset can draw once, keeping the emulator state
    (`em.get_state`) every `snapshot_every` presses and the gray frame of every press.
    Each reset then restores the last state at or before `n_actions` and replays only
    the remaining presses; its frame stack is taken from the kept gray frames. Same
    draws from `rng`, same emulator states, same observations (tests/test_env.py).
    Without it (the default, and stand-in emulators in tests), every press is replayed.
    """

    def __init__(self, env, player_actions, n_frame=4, downsample=4, seed=2024,
                 snapshot_every=None):
        self.env = env
        self.n_frame = n_frame
        self.player_actions = player_actions
        self.downsample = downsample
        # Changed (issue #1): the stack holds each frame after `gray_frame`, so a step
        # converts its 4 new frames instead of all 16. Same values as ppo_study
        # (tests/test_env.py).
        self.frame_stack = deque([], maxlen=n_frame * downsample)
        self.curr_score = 0.0
        self.curr_lives = 2
        self.last_x = 0
        self.last_time = None
        self.rng = np.random.default_rng(seed=seed)
        self.snapshot_every = snapshot_every
        self.spawn_states = None  # emulator state after each `snapshot_every` presses
        self.spawn_grays = None  # gray frame after env.reset, then after each press
        self._zero_stats()

    def _zero_stats(self):
        # Added (profiling the rollouts): counters and clocks only, no effect on the
        # random stream or the observations.
        self.steps = 0  # calls to `step`
        self.step_frames = 0  # emulator frames run by `step`
        self.resets = 0  # calls to `reset`, including those made by `step`
        self.reset_frames = 0  # spawn presses run by the emulator in `reset`
        self.reset_s = 0.0  # time spent in `reset`

    def pop_stats(self):
        """The counters since the last call, then zero them."""
        stats = {
            "steps": self.steps,
            "step_frames": self.step_frames,
            "resets": self.resets,
            "reset_frames": self.reset_frames,
            "reset_s": self.reset_s,
        }
        self._zero_stats()
        return stats

    def step(self, action):
        self.steps += 1
        action = complex_movement_to_button_presses(action)
        action = add_unused_buttons(list(action))
        total_reward = 0
        for _ in range(self.downsample):
            obs, reward, term, trunc, info = self.env.step(action)
            self.step_frames += 1
            self.frame_stack.append(gray_frame(obs))
            done = term or trunc
            reward = 0
            # time penalty
            reward += (
                min(info["time"] - self.last_time, 0)
                if self.last_time is not None
                else 0
            )
            # QUIRK (kept, decision 0006): `las_time` is a typo for `last_time`, so
            # `last_time` stays None and the time penalty above is always 0.
            self.las_time = info["time"]
            # movement reward
            x_pos = 256 * int(info["player_x_posHi"]) + int(info["player_x_posLo"])
            diff_x = x_pos - self.last_x
            reward += diff_x if -5 <= diff_x <= 5 else 0
            self.last_x = x_pos
            # death and game over penalty
            if info["lives"] < self.curr_lives:
                reward -= 15
                self.curr_lives = info["lives"]
            reward = max(min(reward, 15), -15)
            # score reward
            reward += min((info["score"] - self.curr_score) / 4.0, 50)
            self.curr_score = info["score"]
            if done:
                if info["lives"] < 0:
                    reward -= 50
                total_reward += reward
                obs = self.reset()
                return obs, total_reward / 10.0, done, info
            total_reward += reward
        obs = stack_gray_frames(self.frame_stack, self.n_frame, self.downsample)
        return obs, total_reward / 10.0, done, info

    def reset(self):
        start = time.perf_counter()
        n_actions = self.rng.integers(int(0.8 * len(self.player_actions)))
        self.curr_lives = 2
        self.curr_score = 0
        self.last_x = 0
        self.last_time = None
        if self.snapshot_every is None:
            self._replay(n_actions)
        else:
            self._restore(n_actions)
        obs = stack_gray_frames(self.frame_stack, self.n_frame, self.downsample)
        self.resets += 1
        self.reset_s += time.perf_counter() - start
        return obs

    def _replay(self, n_actions):
        """ppo_study's reset: replay the first `n_actions` spawn presses."""
        obs, _ = self.env.reset()
        gray = gray_frame(obs)
        for _ in range(self.n_frame * self.downsample):
            self.frame_stack.append(gray)
        for i in range(n_actions):
            obs, rew, term, trunc, info = self.env.step(self.player_actions[i])
            self.frame_stack.append(gray_frame(obs))
        self.reset_frames += int(n_actions)

    def _record_spawn(self):
        """Replay the longest spawn sequence a reset can draw, keeping its snapshots."""
        n_max = int(0.8 * len(self.player_actions)) - 1
        obs, _ = self.env.reset()
        self.spawn_states = [self.env.em.get_state()]
        self.spawn_grays = [gray_frame(obs)]
        for i in range(n_max):
            obs, *_ = self.env.step(self.player_actions[i])
            self.spawn_grays.append(gray_frame(obs))
            if (i + 1) % self.snapshot_every == 0:
                self.spawn_states.append(self.env.em.get_state())
        self.reset_frames += n_max

    def _restore(self, n_actions):
        """The state `_replay(n_actions)` reaches: the last snapshot, then the rest."""
        if self.spawn_states is None:
            self._record_spawn()
        self.env.reset()
        k = int(n_actions) // self.snapshot_every
        if k > 0:
            self.env.em.set_state(self.spawn_states[k])
            # The scenario's "stage" end condition is a change from the RAM read at
            # the previous frame: read this state, as the replay's last frame did.
            self.env.data.update_ram()
        for i in range(k * self.snapshot_every, n_actions):
            self.env.step(self.player_actions[i])
        self.reset_frames += int(n_actions) - k * self.snapshot_every
        n_stack = self.n_frame * self.downsample
        self.frame_stack.extend([self.spawn_grays[0]] * n_stack)
        self.frame_stack.extend(self.spawn_grays[max(1, n_actions + 1 - n_stack):n_actions + 1])

    def get_state(self):
        """Everything the next steps and resets depend on (added: exact resume).

        Reads only: it draws nothing from `rng` and runs no emulator frame.
        """
        return {
            "em": self.env.em.get_state(),
            "frame_stack": np.array(self.frame_stack),
            "curr_score": self.curr_score,
            "curr_lives": self.curr_lives,
            "last_x": self.last_x,
            "last_time": self.last_time,
            "las_time": getattr(self, "las_time", None),  # QUIRK attribute, see `step`
            "rng": self.rng.bit_generator.state,
        }

    def set_state(self, state):
        """Continue from a `get_state` of the same level (added: exact resume)."""
        if self.snapshot_every is not None and self.spawn_states is None:
            # Draws nothing: later resets find the snapshots an uninterrupted run has.
            self._record_spawn()
        self.env.reset()
        self.env.em.set_state(state["em"])
        self.env.data.update_ram()  # as in `_restore`: the next frame reads this RAM
        self.frame_stack.clear()
        self.frame_stack.extend(state["frame_stack"])
        self.curr_score = state["curr_score"]
        self.curr_lives = state["curr_lives"]
        self.last_x = state["last_x"]
        self.last_time = state["last_time"]
        if state["las_time"] is not None:
            self.las_time = state["las_time"]
        self.rng.bit_generator.state = state["rng"]
        self._zero_stats()


class MultipleEnvironments:
    """Class to spawn multiple environments in parrallel."""

    def __init__(
        self, player_actions_dict, int_path=None, use_gym_super_mario_bros=False
    ):
        self.agent_conns, self.env_conns = zip(
            *[mp.Pipe() for _ in range(len(player_actions_dict))]
        )
        # Changed (issue #1): ppo_study built the environments here and forked them,
        # each emulator in a `retrowrapper` subprocess. Each worker now builds its own
        # in `run`, so the parent holds no emulator.
        self.env_args = [
            (lvl, int_path, player_actions)
            for lvl, player_actions in player_actions_dict.items()
        ]
        self.num_states = 4  # self.envs[0].observation_space.shape[0]
        self.num_actions = 12
        self.processes = []
        for index in range(len(self.env_args)):
            # daemon (added): the process dies with the trainer, so a crash or the
            # end of training does not leave the trainer waiting on it forever.
            process = mp.Process(target=self.run, args=(index,), daemon=True)
            process.start()
            self.processes.append(process)
            self.env_conns[index].close()

    def close(self):
        """Stop the environment processes (added: ppo_study never stops them, so
        a finished training waits on them forever)."""
        for process in self.processes:
            process.terminate()
            process.join()

    def run(self, index):
        self.agent_conns[index].close()
        # Added (issue #1): one thread per worker, so the 20 workers do not compete
        # with each other and with the trainer for the cores.
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        env = create_train_env(*self.env_args[index])
        # Added (profiling the rollouts): `busy_s` is the worker's own time serving
        # "step" and "reset", from the request received to the reply sent; "stats"
        # replies with it and the wrapper's counters, then zeroes them. "get_state"
        # and "set_state" (added: exact resume) carry the wrapper's state, the
        # payload of "set_state" in place of an action.
        busy_s = 0.0
        while True:
            request, action = self.env_conns[index].recv()
            start = time.perf_counter()
            if request == "step":
                self.env_conns[index].send(env.step(action))
            elif request == "reset":
                self.env_conns[index].send(env.reset())
            elif request == "stats":
                self.env_conns[index].send({**env.pop_stats(), "busy_s": busy_s})
                busy_s = 0.0
                continue
            elif request == "get_state":  # added (exact resume), outside `busy_s`
                self.env_conns[index].send(env.get_state())
                continue
            elif request == "set_state":
                env.set_state(action)
                self.env_conns[index].send(None)
                continue
            else:
                raise NotImplementedError
            busy_s += time.perf_counter() - start
