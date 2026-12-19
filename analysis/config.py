"""Load a config from conf/, with per-subject values and task overrides."""

from pathlib import Path

from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parent.parent / "conf"


def load(name, subject=None, overrides=None):
    """conf/<name>.yaml, merged with its `subjects.<subject>` block, then `overrides`.

    `overrides` is a dict (nested or with dotted keys) or a list of `key=value`
    strings. The `subjects` block is dropped from the result.
    """
    cfg = OmegaConf.load(CONF_DIR / f"{name}.yaml")
    per_subject = cfg.pop("subjects", None) or {}
    if subject is not None and subject in per_subject:
        cfg = OmegaConf.merge(cfg, per_subject[subject])
    if subject is not None:
        cfg.subject = subject
    if overrides:
        if isinstance(overrides, dict):
            dotlist = [f"{k}={v}" for k, v in overrides.items() if "." in k]
            nested = {k: v for k, v in overrides.items() if "." not in k}
            cfg = OmegaConf.merge(cfg, nested, OmegaConf.from_dotlist(dotlist))
        else:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg
