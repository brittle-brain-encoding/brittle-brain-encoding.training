"""The split keeps ppo_study's algorithm."""

from analysis.datasets.splitting import CATEGORIES, split_from_repetitions


def _names(level, n, sub="sub-01"):
    return [f"{sub}_ses-00{i % 3 + 1}_task-mario_run-01_level-{level}_rep-{i:03d}"
            for i in range(n)]


def test_split_is_deterministic_and_disjoint():
    names = _names("w1l1", 20) + _names("w2l1", 5) + _names("w5l1", 6)
    completed = [i % 2 == 0 for i in range(len(names))]
    first = split_from_repetitions(names, completed, "almost_all")
    second = split_from_repetitions(list(reversed(names)), list(reversed(completed)),
                                    "almost_all")
    assert first == second
    tng, val, test = (set(s) for s in first)
    assert not (tng & val or tng & test or val & test)
    assert not any(lvl in n for n in tng | val | test for lvl in CATEGORIES["remaining"])
    assert len(tng | val | test) == 25
