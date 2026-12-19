"""Parameter counts of the models, as stated in the article's methods."""

from analysis.models import PPO, BaseModel, ImitationModel, ResnetProxyModel


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def test_base():
    assert n_params(BaseModel(4)) == 619_264


def test_ppo():
    assert n_params(PPO(n_in=4, n_actions=12)) == 625_933


def test_imitation():
    # The methods say 625,420, which is the base plus a 12-output head (the PPO
    # actor's size). ppo_study trains a 6-output head (conf: n_actions: 6), hence
    # 622,342. Raised with the author (handbook, open questions).
    model = ImitationModel(4, 6, 1e-3, None, 0, "CosineAnnealingLR", {"T_max": 10})
    assert n_params(model) == 622_342


def test_resnet_proxy():
    model = ResnetProxyModel(4, 1000, 1e-3, 0, "CosineAnnealingLR", {"T_max": 10})
    assert n_params(model) == 1_132_264
