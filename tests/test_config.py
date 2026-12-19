from analysis.config import load


def test_subject_overrides():
    assert load("imitation", "sub-01").model.params.lr_scheduler_kwargs.T_max == 30000
    assert load("imitation", "sub-02").model.params.lr_scheduler_kwargs.T_max == 1000000
    cfg = load("resnet", "sub-06")
    assert cfg.batch_size == 250 and cfg.model.params.n_out == 1000
    assert "subjects" not in cfg


def test_task_overrides():
    cfg = load("ppo", overrides={"max_episode": 2, "model.params.n_actions": 12})
    assert cfg.max_episode == 2 and cfg.n_batch == 16
    assert load("evaluate", overrides=["n_runs=1"]).n_runs == 1
