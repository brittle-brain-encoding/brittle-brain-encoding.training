"""The input builder reproduces ppo_study's preprocessing exactly."""

import numpy as np

from analysis.inputs import CONTEXT, gray_frames, stack_samples
from analysis.ppo.preprocess import preprocess_frames


def test_stack_samples_matches_preprocess_frames():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(40, 224, 240, 3), dtype=np.uint8)
    expected = np.array([preprocess_frames(rgb[i: i + CONTEXT], 4, 4)
                         for i in range(len(rgb) - CONTEXT)])
    got = stack_samples(gray_frames(rgb))
    assert got.shape == expected.shape == (40 - CONTEXT, 4, 84, 84)
    assert got.dtype == expected.dtype
    assert np.array_equal(got, expected)


def test_uint8_samples_divide_to_floats():
    rng = np.random.default_rng(1)
    gray = rng.integers(0, 256, size=(20, 84, 84), dtype=np.uint8)
    as_uint8 = stack_samples(gray, as_uint8=True)
    assert np.array_equal(as_uint8.astype(np.float32) / 255.0, stack_samples(gray))


def test_too_short_repetition_has_no_sample():
    assert stack_samples(np.zeros((CONTEXT, 84, 84), np.uint8)).shape == (0, 4, 84, 84)
