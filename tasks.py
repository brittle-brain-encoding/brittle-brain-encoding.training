from pathlib import Path

from invoke import task

SUBJECTS = ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _labels(value, prefix):
    """'01,sub-03' -> ['sub-01', 'sub-03']; None -> None."""
    if not value:
        return None
    return [f"{prefix}{v.strip().removeprefix(prefix)}" for v in str(value).split(",")]


def _subjects(subject):
    return _labels(subject, "sub-") or list(SUBJECTS)


def _root(c, name):
    return Path(c.config["datasets"][name]["output_dir"])


def _gamelogs(c):
    return _root(c, "algonauts") / "mario" / "gamelogs"


def _bids(c):
    return _root(c, "cneuromod_all") / "mario" / "bids"


def _stimuli(c):
    return _root(c, "mario_stimuli")


def _resnet_weights(c):
    return Path(c.config["files"]["resnet_weights"]["output_file"])


def _dirs(c, smoke=False):
    """Where each step writes. run-smoke uses its own folders, never the real ones."""
    work = Path(c.config["work_dir"])
    out = Path(c.config["output_data_dir"])
    lazy = Path(c.config.get("lazy_dir") or work / "lazy")
    if smoke:
        work = work / "smoke"
        out, lazy = work / "output_data", work / "lazy"
    return {
        "inputs": work / "inputs",
        "models": work / "models",
        "eval": work / "eval",
        "lazy": lazy,
        "spawns": work / "spawns.h5",
        "out": out,
        "splits": out / "splits",
        "behaviour": out / "behaviour",
    }


def _inputs_path(c, subject, smoke=False):
    return _dirs(c, smoke)["inputs"] / f"inputs_{subject}.h5"


def _split_path(c, subject, smoke=False):
    return _dirs(c, smoke)["splits"] / f"split_{subject}.json"


def _require(path, hint):
    if not Path(path).exists():
        raise FileNotFoundError(f"❌ {path} is missing: {hint}")


def _install(name, root, strict=False):
    """Install a subdataset tree, no content, and leave an installed one alone.

    `airoh.datalad.install_subdataset` runs `datalad update --merge` on a
    subdataset that is already installed, which would move it off the commit the
    pinned dataset records; this helper never updates.
    """
    from airoh.datalad import datalad_get

    if not (Path(root) / name / ".git").exists():
        datalad_get(name, root, get_content=False, strict=strict)
    if strict and not (Path(root) / name / ".git").exists():
        raise RuntimeError(f"Subdataset {name} was not installed under {root}")
    _skip_s3_without_credentials(Path(root) / name)


def _skip_s3_without_credentials(dataset):
    """Without AWS credentials, tell git-annex to ignore the dataset's S3 remotes.

    cneuromod datasets auto-enable a credentialed S3 remote next to the anonymous
    CONP HTTP store. Without credentials git-annex may try the S3 remote first and
    hang on it (seen on `mario/bids/stimuli`) instead of falling back to HTTP.
    Only this clone's local git config changes; with credentials nothing does.
    """
    import os
    import subprocess

    if os.environ.get("AWS_ACCESS_KEY_ID") or not (Path(dataset) / ".git").exists():
        return
    remotes = subprocess.run(
        ["git", "-C", str(dataset), "config", "--get-regexp", r"^remote\..*\.annex-s3$"],
        capture_output=True, text=True).stdout.split("\n")
    for line in filter(None, remotes):
        remote = line.split()[0].removeprefix("remote.").removesuffix(".annex-s3")
        subprocess.run(["git", "-C", str(dataset), "config",
                        f"remote.{remote}.annex-ignore", "true"], check=True)


def _checkout_pin(c, name):
    """Check the dataset out at the `commit` pinned in invoke.yaml, if any."""
    commit = c.config["datasets"][name].get("commit")
    root = _root(c, name)
    if not commit or root.is_symlink():
        return
    head = c.run(f"git -C {root} rev-parse HEAD", hide=True).stdout.strip()
    if head != commit:
        c.run(f"git -C {root} checkout -q {commit}")
        print(f"📌 {name} checked out at {commit[:7]}")


def _prefetch(root, pattern, subdir, match=None):
    from airoh.datalad import load_known_failures, prefetch_pattern, save_known_failures

    failures = load_known_failures(root)
    present, fetched, skipped, new_failures, resolved = prefetch_pattern(
        root, pattern, subdir=subdir, skip_set=failures, match=match)
    save_known_failures(root, (failures - resolved) | new_failures)
    print(f"   {pattern}: {present} present, {fetched} fetched, {skipped} skipped "
          f"(known failures), {len(new_failures)} failed")
    return new_failures


def _match(subjects=None, sessions=None):
    def match(path):
        parts = Path(path).parts
        return ((subjects is None or any(s in parts for s in subjects))
                and (sessions is None or any(s in parts for s in sessions)))
    return match


def _overrides(override):
    return [o.strip() for o in override.split(";")] if override else None


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
@task(help={"source": "Existing checkout of the release to symlink instead of cloning."})
def fetch_algonauts(c, source=None):
    """
    Clone the Algonauts 2027 release (tree only) at the commit pinned in invoke.yaml.
    """
    from airoh.datalad import install_dataset

    install_dataset(c, "algonauts", source=source)
    _checkout_pin(c, "algonauts")


@task(help={
    "subject": "Comma-separated subjects (e.g. 01,02). Default: all five.",
    "session": "Comma-separated sessions (e.g. 003). Default: all.",
    "strict": "Fail if the gamelogs subdataset cannot be installed.",
})
def fetch_gamelogs(c, subject=None, session=None, strict=False):
    """
    Get the release's mario events tables and replay videos.

    Installs `mario/gamelogs` (never recursively), then gets every annotated
    events table and every `.mp4` of the selected subjects and sessions. Content
    is served anonymously by the CONP RIA store; a file that fails warns and is
    remembered in the dataset's known-failures file.
    """
    root = _root(c, "algonauts")
    _require(root, "run `invoke fetch-algonauts` first.")
    _install("mario/gamelogs", root, strict=strict)
    match = _match(_subjects(subject), _labels(session, "ses-"))
    _prefetch(root, "*_desc-annotated_events.tsv", "mario/gamelogs", match)
    _prefetch(root, "*_recording.mp4", "mario/gamelogs", match)


@task(help={"source": "Existing cneuromod.all checkout to symlink instead of cloning."})
def fetch_cneuromod(c, source=None):
    """
    Clone cneuromod.all (tree only) at its pinned commit, for the PPO spawn replays.
    """
    from airoh.datalad import install_dataset

    install_dataset(c, "cneuromod_all", source=source)
    _checkout_pin(c, "cneuromod_all")


@task(help={
    "source": "Existing mario.stimuli checkout to symlink instead of cloning.",
    "strict": "Fail if the ROM cannot be retrieved.",
})
def fetch_stimuli(c, source=None, strict=False):
    """
    Get the stable-retro integration of Super Mario Bros (ROM, states, data.json).

    From `mario.stimuli`, cloned on its own at the commit pinned in invoke.yaml:
    the copy that cneuromod.all pins (in `mario/bids/stimuli`) has a 12-variable
    data.json without the `player_x_posHi`/`Lo` the PPO reward reads.
    """
    from airoh.datalad import datalad_get, install_dataset

    install_dataset(c, "mario_stimuli", source=source)
    _checkout_pin(c, "mario_stimuli")
    _skip_s3_without_credentials(_stimuli(c))
    datalad_get("SuperMarioBros-Nes", _stimuli(c), strict=strict)


@task(help={
    "level": "Comma-separated levels to restrict to (run-smoke). Default: the PPO's 20.",
    "strict": "Fail if a .bk2 cannot be retrieved.",
})
def fetch_bk2(c, level=None, strict=False):
    """
    Get the .bk2 replays that spawn the PPO agent (one per training level).

    The repetitions are chosen from the release's events of the spawn subject
    (conf/ppo.yaml), so `fetch-gamelogs` must have fetched that subject's tables.
    """
    from airoh.datalad import datalad_get

    from analysis.config import load
    from analysis.spawns import select

    cfg = load("ppo")
    root = _root(c, "cneuromod_all")
    _require(root, "run `invoke fetch-cneuromod` first.")
    _install("mario/bids", root, strict=strict)
    selection = select(_gamelogs(c), cfg.spawn_subject, cfg.spawn_category,
                       levels=_labels(level, ""))
    paths = [f"mario/bids/{p}" for p in selection["bk2"]]
    datalad_get(paths, root, strict=strict)
    print(f"✅ {len(paths)} spawn replays")


@task(help={"source": "Existing weights file to symlink instead of downloading.",
            "copy": "Copy instead of symlinking."})
def fetch_resnet_weights(c, source=None, copy=False):
    """
    Download torchvision's ResNet-152 IMAGENET1K_V2 weights.
    """
    from airoh.acquisition import fetch_data

    fetch_data(c, "resnet_weights", source=source, copy=copy)


@task(help={
    "subject": "Comma-separated subjects for the gamelogs. Default: all five.",
    "session": "Comma-separated sessions for the gamelogs. Default: all.",
    "algonauts_source": "Existing release checkout to symlink.",
    "cneuromod_source": "Existing cneuromod.all checkout to symlink.",
    "stimuli_source": "Existing mario.stimuli checkout to symlink.",
    "resnet_weights_source": "Existing ResNet-152 weights file to symlink.",
    "strict": "Fail on a subdataset that cannot be installed.",
})
def fetch(c, subject=None, session=None, algonauts_source=None, cneuromod_source=None,
          stimuli_source=None, resnet_weights_source=None, strict=False):
    """
    Retrieve every input: release gamelogs, emulator integration, spawn replays, weights.

    Records what each asset resolved to in source_data/MANIFEST.json.
    """
    from airoh.provenance import record_sources

    fetch_algonauts(c, source=algonauts_source)
    fetch_gamelogs(c, subject=subject, session=session, strict=strict)
    fetch_cneuromod(c, source=cneuromod_source)
    fetch_stimuli(c, source=stimuli_source, strict=strict)
    fetch_bk2(c, strict=strict)
    fetch_resnet_weights(c, source=resnet_weights_source)
    record_sources(c)


# --------------------------------------------------------------------------- #
# Analysis steps
# --------------------------------------------------------------------------- #
@task(help={
    "subject": "Comma-separated subjects. Default: all five.",
    "session": "Comma-separated sessions (run-smoke). Default: all fetched.",
    "n_jobs": "Videos decoded in parallel (default: 4).",
    "smoke": "Write to the smoke folders.",
})
def run_inputs(c, subject=None, session=None, n_jobs=4, smoke=False):
    """
    Build each subject's model inputs from the release videos and events.

    Writes work/inputs/inputs_sub-XX.h5 (gray 84 x 84 frames, button presses) and
    output_data/repetitions.tsv (one row per repetition). Skipped per subject when
    its file exists. Never fetches: a video not fetched is skipped with a warning.
    """
    import pandas as pd

    from analysis.inputs import build_subject

    dirs = _dirs(c, smoke)
    gamelogs = _gamelogs(c)
    _require(gamelogs, "run `invoke fetch-gamelogs` first.")
    table = dirs["out"] / "repetitions.tsv"
    rows = [pd.read_csv(table, sep="\t")] if table.is_file() else []
    keep = ["name", "subject", "session", "run", "level", "rep", "onset", "duration",
            "n_frames", "completed", "died", "first_in_run"]
    for sub in _subjects(subject):
        out = _inputs_path(c, sub, smoke)
        if out.is_file():
            print(f"🫧 Skipping inputs of {sub} (exists)")
            continue
        print(f"⏳ Inputs of {sub}")
        reps, warnings = build_subject(gamelogs, sub, out, dirs["inputs"] / "tmp" / sub,
                                       sessions=_labels(session, "ses-"), n_jobs=int(n_jobs))
        for w in warnings:
            print(f"⚠️  {w}")
        rows = [r[r["subject"] != sub] for r in rows] + [reps[keep]]
    if rows:
        dirs["out"].mkdir(parents=True, exist_ok=True)
        pd.concat(rows).sort_values("name").to_csv(table, sep="\t", index=False)


@task(help={"subject": "Comma-separated subjects. Default: all five.",
            "smoke": "Write to the smoke folders."})
def run_split(c, subject=None, smoke=False):
    """
    Split each subject's repetitions into training / validation / test.

    ppo_study's algorithm (per subject and level, stratified by completion, seed
    2023, 80/10/10) on the training levels; the held-out levels w5l1 and w6l3 are
    the out-of-distribution set. Writes output_data/splits/split_sub-XX.json.
    """
    import json

    import pandas as pd

    from analysis.datasets.splitting import split_from_repetitions

    dirs = _dirs(c, smoke)
    table = dirs["out"] / "repetitions.tsv"
    _require(table, "run `invoke run-inputs` first.")
    reps = pd.read_csv(table, sep="\t")
    dirs["splits"].mkdir(parents=True, exist_ok=True)
    for sub in _subjects(subject):
        out = _split_path(c, sub, smoke)
        if out.is_file():
            print(f"🫧 Skipping split of {sub} (exists)")
            continue
        sub_reps = reps[reps["subject"] == sub]
        if sub_reps.empty:
            print(f"⚠️  No repetitions of {sub} in {table}: skipped")
            continue
        tng, val, test = split_from_repetitions(
            list(sub_reps["name"]), list(sub_reps["completed"]), "almost_all")
        out.write_text(json.dumps({"training": tng, "validation": val, "test": test},
                                  indent=2) + "\n")
        print(f"✅ {sub}: {len(tng)}/{len(val)}/{len(test)} repetitions")


@task(help={"level": "Comma-separated levels (run-smoke). Default: the PPO's 20.",
            "smoke": "Write to the smoke folders."})
def run_spawns(c, level=None, smoke=False):
    """
    Write the PPO spawn sequences (work/spawns.h5) and output_data/spawns.tsv.
    """
    from analysis.config import load
    from analysis.spawns import select, write

    dirs = _dirs(c, smoke)
    if dirs["spawns"].is_file():
        print("🫧 Skipping spawns (exist)")
        return
    cfg = load("ppo")
    selection = select(_gamelogs(c), cfg.spawn_subject, cfg.spawn_category,
                       levels=_labels(level, ""))
    write(selection, _bids(c), dirs["spawns"])
    dirs["out"].mkdir(parents=True, exist_ok=True)
    selection[["level", "name", "bk2", "first_in_run"]].to_csv(
        dirs["out"] / "spawns.tsv", sep="\t", index=False)
    print(f"✅ {len(selection)} spawn sequences")


@task(help={
    "device": "Torch device (default: cuda, cpu when unavailable).",
    "override": "Config overrides, ';'-separated, e.g. 'max_episode=2;num_local_steps=8'.",
    "level": "Comma-separated levels (run-smoke). Default: all spawn levels.",
    "smoke": "Write to the smoke folders.",
})
def run_train_ppo(c, device="cuda", override=None, level=None, smoke=False):
    """
    Train the PPO agent (conf/ppo.yaml); checkpoints in work/models/ppo/.

    A stopped run continues from its resume state (work/models/ppo/ppo_resume.pt,
    saved with each checkpoint) when the same command is run again; one stopped
    before its first save starts over. Skipped when that state has reached
    `max_episode`; a larger `max_episode` extends a finished run. Summarizes the
    losses per episode into output_data/ppo_loss.tsv.
    """
    from analysis.config import load
    from analysis.ppo.resume import RESUME_NAME, resume_episode
    from analysis.summaries import ppo_loss
    from analysis.train_ppo import train

    dirs = _dirs(c, smoke)
    out = dirs["models"] / "ppo"
    cfg = load("ppo", overrides=(_overrides(override) or []) + [f"device={device}"])
    done = resume_episode(out)
    if done is not None and done >= cfg.max_episode:
        print(f"🫧 Skipping PPO training ({RESUME_NAME} is at episode {done})")
        if not (dirs["out"] / "ppo_loss.tsv").is_file():
            ppo_loss(out / "loss_log.csv", dirs["out"] / "ppo_loss.tsv")
        return
    _require(dirs["spawns"], "run `invoke run-spawns` first.")
    _require(_stimuli(c) / "SuperMarioBros-Nes" / "rom.nes", "run `invoke fetch-stimuli`.")
    train(cfg, dirs["spawns"], _stimuli(c), out, levels=_labels(level, ""))
    ppo_loss(out / "loss_log.csv", dirs["out"] / "ppo_loss.tsv")


@task(help={
    "subject": "Comma-separated subjects. Default: all five.",
    "override": "Config overrides, ';'-separated, e.g. 'trainer.max_epochs=1'.",
    "smoke": "Write to the smoke folders.",
})
def run_train_imitation(c, subject=None, override=None, smoke=False):
    """
    Train each subject's Imitation model (conf/imitation.yaml).

    Builds the lazy-load files in lazy_dir first (node-local scratch on a cluster:
    set INVOKE_LAZY_DIR). Skipped per subject when its model folder has a
    checkpoint.
    """
    from analysis.config import load
    from analysis.train_supervised import make_imitation_lazyload, train_imitation

    dirs = _dirs(c, smoke)
    for sub in _subjects(subject):
        out = dirs["models"] / "imitation" / sub
        if list(out.glob("**/*.ckpt")):
            print(f"🫧 Skipping Imitation of {sub} (checkpoints exist)")
            continue
        _require(_inputs_path(c, sub, smoke), "run `invoke run-inputs` first.")
        _require(_split_path(c, sub, smoke), "run `invoke run-split` first.")
        lazy = dirs["lazy"] / "imitation" / sub
        make_imitation_lazyload(_inputs_path(c, sub, smoke), _split_path(c, sub, smoke), lazy)
        cfg = load("imitation", sub, _overrides(override))
        train_imitation(cfg, lazy, _split_path(c, sub, smoke), out)


@task(help={
    "subject": "Comma-separated subjects. Default: all five.",
    "device": "Torch device for the ResNet-152 embeddings (default: cuda).",
    "override": "Config overrides, ';'-separated, e.g. 'n_pca=8;trainer.max_epochs=1'.",
    "smoke": "Write to the smoke folders.",
})
def run_train_resnet(c, subject=None, device="cuda", override=None, smoke=False):
    """
    Train each subject's ResNet proxy model (conf/resnet.yaml).

    Builds the PCA-reduced ResNet-152 embeddings in lazy_dir first. Skipped per
    subject when its model folder has a checkpoint.
    """
    import torch

    from analysis.config import load
    from analysis.train_supervised import make_resnet_lazyload, train_resnet

    dirs = _dirs(c, smoke)
    _require(_resnet_weights(c), "run `invoke fetch-resnet-weights` first.")
    device = device if torch.cuda.is_available() else "cpu"
    for sub in _subjects(subject):
        out = dirs["models"] / "resnet" / sub
        if list(out.glob("**/*.ckpt")):
            print(f"🫧 Skipping ResNet proxy of {sub} (checkpoints exist)")
            continue
        _require(_inputs_path(c, sub, smoke), "run `invoke run-inputs` first.")
        _require(_split_path(c, sub, smoke), "run `invoke run-split` first.")
        cfg = load("resnet", sub, _overrides(override))
        lazy = dirs["lazy"] / "resnet" / sub
        make_resnet_lazyload(cfg, _gamelogs(c), _inputs_path(c, sub, smoke),
                             _split_path(c, sub, smoke), _resnet_weights(c), lazy, device)
        train_resnet(cfg, lazy, _split_path(c, sub, smoke), out)


@task(help={"smoke": "Write to the smoke folders."})
def run_untrained(c, smoke=False):
    """
    Make the Untrained model: the PPO architecture at its seeded random init.
    """
    from analysis.untrained import make

    out = _dirs(c, smoke)["models"] / "untrained" / "untrained.pt"
    if out.is_file():
        print("🫧 Skipping Untrained model (exists)")
        return
    make(out)


@task(help={
    "subject": "Comma-separated subjects. Default: all five.",
    "checkpoint": "'all' (every saved checkpoint) or 'last'. Default: all.",
    "device": "Torch device (default: cuda).",
    "override": "conf/evaluate.yaml overrides, ';'-separated (n_runs, max_frames, ...).",
    "level": "Comma-separated levels for free play (run-smoke). Default: all 22.",
    "smoke": "Write to the smoke folders.",
})
def run_evaluate(c, subject=None, checkpoint="all", device="cuda", override=None,
                 level=None, smoke=False):
    """
    Evaluate behaviour: PPO and Imitation checkpoints, similarity and free play.

    Writes raw outputs (videos, pickles) under work/eval/ and tidy tables under
    output_data/behaviour/. Each checkpoint is skipped when its folder exists.
    Needs n_runs, max_frames and pred_rate in conf/evaluate.yaml or --override.
    """
    from analysis import evaluate_imitation, evaluate_ppo
    from analysis.config import load
    from analysis.summaries import behaviour_tables

    dirs = _dirs(c, smoke)
    cfg = load("evaluate", overrides=_overrides(override))
    subjects = [s for s in _subjects(subject) if _inputs_path(c, s, smoke).is_file()]
    levels = _labels(level, "")
    ppo_ckpts = sorted((dirs["models"] / "ppo" / "checkpoints").glob("ppo_mario_ep-*.pt"),
                       key=lambda p: int(p.stem.split("ep-")[1]))
    if checkpoint == "last":
        ppo_ckpts = ppo_ckpts[-1:]
    for ckpt in ppo_ckpts:
        out = dirs["eval"] / "ppo" / ckpt.stem
        if out.is_dir():
            continue
        evaluate_ppo.evaluate(
            cfg, ckpt, {s: _inputs_path(c, s, smoke) for s in subjects},
            {s: _split_path(c, s, smoke) for s in subjects}, _stimuli(c), out,
            device=device, levels=levels)
    for sub in subjects:
        ckpts = sorted((dirs["models"] / "imitation" / sub).glob("**/checkpoints/*.ckpt"))
        ckpts = [p for p in ckpts if p.name != "last.ckpt"]
        if checkpoint == "last":
            ckpts = ckpts[-1:]
        for ckpt in ckpts:
            out = dirs["eval"] / "imitation" / sub / ckpt.stem
            if out.is_dir():
                continue
            evaluate_imitation.evaluate(
                cfg, ckpt, _inputs_path(c, sub, smoke), _split_path(c, sub, smoke),
                _stimuli(c), out, device=device, levels=levels)
    behaviour_tables(dirs["eval"], dirs["behaviour"])


@task(help={"smoke": "Use the smoke folders."})
def run_manifest(c, smoke=False):
    """
    List every checkpoint with its size and SHA-256 in output_data/checkpoints.tsv.

    Always re-runs: it is cheap, and it must describe the checkpoints present.
    """
    from analysis.summaries import checkpoint_manifest

    dirs = _dirs(c, smoke)
    checkpoint_manifest(dirs["models"], dirs["out"] / "checkpoints.tsv")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@task(help={
    "force": "Delete every computed output first, then run from scratch.",
    "device": "Torch device for training and evaluation (default: cuda).",
})
def run(c, force=False, device="cuda"):
    """
    Full pipeline: inputs → split → spawns → PPO → Imitation → ResNet proxy →
    Untrained → evaluation → checkpoint manifest.

    Every step caches on its output, so a repeated `run` does nothing; an edited
    step will NOT re-run on its own. `--force` cleans everything first; to redo
    one step, call its `clean-{name}` task. Each step can be run alone, and the
    training steps take --subject, so that a cluster job can run one of them.
    """
    from airoh.provenance import record_run

    if force:
        print("💥 --force: removing every computed output before running")
        clean(c)
    run_inputs(c)
    run_split(c)
    run_spawns(c)
    run_train_ppo(c, device=device)
    run_train_imitation(c)
    run_train_resnet(c, device=device)
    run_untrained(c)
    run_evaluate(c, device=device)
    run_manifest(c)
    record_run(c, tasks="run-inputs,run-split,run-spawns,run-train-ppo,run-train-imitation,"
                        "run-train-resnet,run-untrained,run-evaluate,run-manifest")
    print("all analyses completed")


@task
def run_smoke(c):
    """
    Smoke test: every step on one session of one subject, on CPU.

    Fetches one session (strictly), then trains three PPO episodes on two levels
    and resumes them for a fourth, a few batches of Imitation and ResNet proxy, and
    evaluates on two levels. All outputs go to work/smoke/, never to the real
    folders; it starts from scratch each time.
    """
    import shutil

    smoke = c.config["smoke"]
    sub, ses, lvl = smoke["subject"], smoke["session"], smoke["level"]
    shutil.rmtree(Path(c.config["work_dir"]) / "smoke", ignore_errors=True)
    fetch_algonauts(c)
    fetch_gamelogs(c, subject=sub, session=ses, strict=True)
    fetch_cneuromod(c)
    fetch_stimuli(c, strict=True)
    fetch_bk2(c, level=lvl, strict=True)
    fetch_resnet_weights(c)
    run_inputs(c, subject=sub, session=ses, smoke=True)
    run_split(c, subject=sub, smoke=True)
    run_spawns(c, level=lvl, smoke=True)
    ppo_override = "save_interval=1;num_local_steps=16;num_epochs=1;num_processes=2;n_batch=2"
    run_train_ppo(c, device="cpu", level=lvl, smoke=True,
                  override=f"{ppo_override};max_episode=3")
    # the same run extended by one episode: resumes from its state, real emulator
    run_train_ppo(c, device="cpu", level=lvl, smoke=True,
                  override=f"{ppo_override};max_episode=4")
    run_train_imitation(c, subject=sub, smoke=True,
                        override="trainer.max_epochs=1;trainer.limit_train_batches=4;"
                                 "trainer.limit_val_batches=2;batch_size=32;num_workers=0;"
                                 "val_check_interval=2")
    run_train_resnet(c, subject=sub, device="cpu", smoke=True,
                     override="n_pca=8;embed_batch_size=16;max_runs=2;max_samples=64;"
                              "min_pca_samples=8;trainer.max_epochs=1;trainer.limit_train_batches=4;"
                              "trainer.limit_val_batches=2;batch_size=32;num_workers=0")
    run_untrained(c, smoke=True)
    run_evaluate(c, subject=sub, checkpoint="last", device="cpu", smoke=True,
                 level=f"{lvl},w5l1",
                 override="n_runs=1;max_frames=120;pred_rate=4;n_jobs=1;batch_size=64")
    run_manifest(c, smoke=True)
    print("✅ Smoke test complete.")


@task(help={
    "skip": "Comma-separated check names to skip.",
    "strict": "Treat warnings as failures.",
})
def verify(c, skip=None, strict=False):
    """
    Check that the code, config, data and docs still agree.

    Run this before committing. It is deliberately NOT part of `run`:
    reproducing results should never depend on documentation hygiene. See
    CLAUDE.md, "Verification", for what each check covers.
    """
    from airoh.verify import verify as airoh_verify
    airoh_verify(c, skip=skip, strict=strict)


# --------------------------------------------------------------------------- #
# Clean
# --------------------------------------------------------------------------- #
def _remove(*paths):
    import shutil

    for path in paths:
        path = Path(path)
        if path.is_dir():
            shutil.rmtree(path)
            print(f"🧹 Removed: {path}")
        elif path.exists():
            path.unlink()
            print(f"🧹 Removed: {path}")


@task
def clean_inputs(c):
    """
    Remove the model inputs and output_data/repetitions.tsv.
    """
    _remove(_dirs(c)["inputs"], _dirs(c)["out"] / "repetitions.tsv")


@task
def clean_split(c):
    """
    Remove the split files (output_data/splits/).
    """
    _remove(_dirs(c)["splits"])


@task
def clean_spawns(c):
    """
    Remove the PPO spawn sequences and output_data/spawns.tsv.
    """
    _remove(_dirs(c)["spawns"], _dirs(c)["out"] / "spawns.tsv")


@task
def clean_models(c):
    """
    Remove every trained model, the lazy-load files and the loss summary.
    """
    _remove(_dirs(c)["models"], _dirs(c)["lazy"], _dirs(c)["out"] / "ppo_loss.tsv",
            _dirs(c)["out"] / "checkpoints.tsv")


@task
def clean_evaluate(c):
    """
    Remove the behaviour evaluation (work/eval/ and output_data/behaviour/).
    """
    _remove(_dirs(c)["eval"], _dirs(c)["behaviour"])


@task
def clean_smoke(c):
    """
    Remove everything run-smoke wrote (work/smoke/).
    """
    _remove(Path(c.config["work_dir"]) / "smoke")


@task
def clean(c):
    """
    Remove all computed outputs.

    The steps are called in the body rather than declared as `pre=`, because a
    `pre=` chain only fires when invoke runs the task from the command line.
    Calling `clean(c)` from Python — which is what `run --force` does — would
    otherwise execute an empty function and silently delete nothing.
    """
    clean_inputs(c)
    clean_split(c)
    clean_spawns(c)
    clean_models(c)
    clean_evaluate(c)


@task
def clean_source(c):
    """
    Remove the fetched datasets and weights from source_data/, keeping CONTENT.md.

    Not called by `clean` or `run --force`. A symlinked checkout is unlinked, never
    emptied.
    """
    for name in ("algonauts", "cneuromod_all", "mario_stimuli"):
        root = _root(c, name)
        if root.is_symlink():
            root.unlink()
            print(f"🧹 Unlinked: {root}")
        elif root.exists():
            c.run(f"chmod -R u+w {root} && rm -rf {root}")
            print(f"🧹 Removed: {root}")
    _remove(_resnet_weights(c))
