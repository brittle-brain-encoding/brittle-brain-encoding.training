"""A stand-in for a stable-retro environment with save states, for tests without the ROM.

Everything it shows follows from its frame count `t` and its own random stream, which
`em.get_state` saves and `em.set_state` restores: random frames, Mario walking right,
the score rising, and a game that ends at random after 20 frames. `reset` goes back to
the same initial state each time, like a stable-retro reset.
"""

import pickle

import numpy as np


class _Em:
    def __init__(self, env):
        self.env = env

    def get_state(self):
        return pickle.dumps((self.env.t, self.env.rng.bit_generator.state))

    def set_state(self, state):
        self.env.t, self.env.rng.bit_generator.state = pickle.loads(state)


class _Data:
    def update_ram(self):
        pass


class SavableEmulator:
    def __init__(self, seed=1):
        self.seed = seed
        self.em, self.data = _Em(self), _Data()
        self.reset()

    def _frame(self):
        return self.rng.integers(0, 256, size=(224, 240, 3), dtype=np.uint8)

    def reset(self):
        self.t, self.rng = 0, np.random.default_rng(self.seed)
        return self._frame(), {}

    def step(self, action):
        self.t += 1
        info = {"time": 400, "player_x_posHi": self.t // 256, "player_x_posLo": self.t % 256,
                "lives": 2, "score": 10 * (self.t // 7)}
        done = self.t > 20 and bool(self.rng.random() < 0.03)
        return self._frame(), 0.0, done, False, info

    def close(self):
        pass
