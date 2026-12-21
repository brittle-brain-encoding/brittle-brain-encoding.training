# brittle-brain-encoding.training

Builds the model inputs and splits from the Algonauts 2027 release, trains the PPO, Imitation and ResNet proxy models of the brittle-brain-encoding study from scratch, makes the Untrained model, and evaluates their behaviour. It publishes the checkpoints and commits small tables describing them.

This is an analysis component of the study, made from the [`airoh-project`](https://github.com/airoh-pipeline/airoh-project) template and pinned by the paper hub [`brittle-brain-encoding.paper`](https://github.com/brittle-brain-encoding/brittle-brain-encoding.paper). Its code is ported from `courtois-neuromod/ppo_study` at `bf6acb9`, the code of preprint v1, with behaviour kept identical unless a decision of the study's handbook says otherwise. The brain encoding is done by the next component, `brittle-brain-encoding.encoding`.

_why don't you have a cup of relaxing jasmine tea?_

## TL;DR

```bash
uv sync
uv run invoke run-smoke     # one session, CPU, a few minutes
uv run invoke fetch         # every input (anonymous; about the size of all mario videos)
uv run invoke run --device cuda
```

## Data

Everything comes from public datalad datasets, served anonymously by the CONP RIA store; see [`source_data/CONTENT.md`](source_data/CONTENT.md):

- the [Algonauts 2027 release](https://github.com/courtois-neuromod/algonauts_2027.competitors) (CC0), at a pinned commit: the mario replay videos and annotated events tables;
- [cneuromod.all](https://github.com/courtois-neuromod/cneuromod.all), at a pinned commit, for the 20 `.bk2` replays that spawn the PPO agent, which the release lacks;
- [mario.stimuli](https://github.com/courtois-neuromod/mario.stimuli), at a pinned commit: the stable-retro integration of Super Mario Bros;
- torchvision's ResNet-152 `IMAGENET1K_V2` weights.

`fetch` retrieves and `run` computes: no `run-*` step ever downloads anything. Subdatasets are installed one at a time, never recursively. `fetch --subject 01 --session 003` narrows the videos fetched.

## Pipeline

| Step | Task | Writes |
|---|---|---|
| Model inputs | `run-inputs` | `work/inputs/inputs_sub-XX.h5`, `output_data/repetitions.tsv` |
| Splits | `run-split` | `output_data/splits/split_sub-XX.json` |
| PPO spawns | `run-spawns` | `work/spawns.h5`, `output_data/spawns.tsv` |
| PPO | `run-train-ppo` | `work/models/ppo/`, `output_data/ppo_loss.tsv` |
| Imitation | `run-train-imitation` | `work/models/imitation/sub-XX/` |
| ResNet proxy | `run-train-resnet` | `work/models/resnet/sub-XX/` |
| Untrained | `run-untrained` | `work/models/untrained/untrained.pt` |
| Behaviour | `run-evaluate` | `work/eval/`, `output_data/behaviour/` |
| Manifest | `run-manifest` | `output_data/checkpoints.tsv` |

Large files go to `work/` (gitignored); only small tables go to `output_data/`, described in [`output_data/CONTENT.md`](output_data/CONTENT.md). Hyperparameters are in `conf/`, one file per model, with per-subject values under `subjects:`; a task's `--override 'key=value;key=value'` changes them for one run.

Every step skips when its output exists, so a repeated `invoke run` costs nothing, and **a step you just edited is still skipped**. To redo one step, run its `clean-{name}` task; `invoke run --force` cleans everything first.

PPO training also resumes. With each checkpoint (every `save_interval` episodes) and at its end, it saves the run's whole state to `work/models/ppo/ppo_resume.pt`: model, optimizer, emulators, reward bookkeeping and random states. Running the same command again continues a stopped run from there; a run stopped before its first checkpoint starts over. On CPU, a resumed run is the same training, bit for bit, as one that never stopped (`tests/test_train_ppo.py`); on a GPU, runs already differ from job to job. `run-train-ppo` skips once the state has reached `max_episode`; a larger `max_episode` extends a finished run, and any other config change is refused.

### On Narval

Tasks run the code directly, so they run on any machine. On Narval (Digital Research Alliance of Canada), PPO runs as one Slurm job, [`slurm/train_ppo.sbatch`](slurm/train_ppo.sbatch), on one A100 (24 cores: 20 emulator processes and the trainer; each episode is timed into `work/models/ppo/timing_log.csv`, with its agent steps, emulator frames and resets, and `env_log.csv` gives the same per environment), or on a CPU node without a GPU with [`slurm/train_ppo_cpu.sbatch`](slurm/train_ppo_cpu.sbatch) (`PPO_DEVICE=cpu`, 24 cores). Everything lives under `$SCRATCH/brittle-brain-encoding/` and can be rebuilt: scratch is not backed up and is purged after 60 days.

Compute nodes have no internet, so the fetch steps run on a login node, in a small environment in `$HOME` (`airoh[datalad]`, `invoke`, `omegaconf`, `pandas`, `h5py`; airoh and datalad from PyPI):

```bash
module load StdEnv/2023 python/3.12.4 git-annex/10.20231129
cd $SCRATCH/brittle-brain-encoding/training
invoke fetch-algonauts fetch-cneuromod fetch-stimuli
invoke fetch-gamelogs --subject 01   # PPO reads only the events tables of sub-01
invoke fetch-bk2
```

`fetch-bk2` imports `analysis.datasets`, whose `__init__` imports torch and pytorch-lightning; without them in the fetch environment, run it with that package's `__init__` bypassed (its result does not depend on them).

The job's environment is rebuilt in `$SLURM_TMPDIR` at each job from [`requirements-narval.txt`](requirements-narval.txt), which records how it was made: Alliance wheelhouse wheels, a stable-retro wheel built once on a login node into `$SCRATCH/brittle-brain-encoding/wheels/`, and its departures from `uv.lock`. [`slurm/check_env.py`](slurm/check_env.py) checks the environment before the training starts. Then:

```bash
export SBATCH_ACCOUNT=def-<pi> BBE_ROOT=$SCRATCH/brittle-brain-encoding
mkdir -p $BBE_ROOT/logs
sbatch --output=$BBE_ROOT/logs/%x-%j.out slurm/train_ppo.sbatch
# a short profiling run, in its own folder:
BBE_RUN_DIR=$BBE_ROOT/runs/profile PPO_OVERRIDE='max_episode=30;save_interval=10' \
    sbatch --output=$BBE_ROOT/logs/%x-%j.out slurm/train_ppo.sbatch
# the same, on CPU only:
BBE_RUN_DIR=$BBE_ROOT/runs/profile-cpu PPO_OVERRIDE='max_episode=30;save_interval=10' \
    sbatch --output=$BBE_ROOT/logs/%x-%j.out slurm/train_ppo_cpu.sbatch
```

The run's `work/` and `output_data/` go to `$BBE_RUN_DIR` (`INVOKE_WORK_DIR`, `INVOKE_OUTPUT_DATA_DIR`), with the job's `pip freeze` and, on a GPU, a GPU-use log (`nvidia-smi`, every 10 s). Training lines are timestamped, to time the episodes; `seff <jobid>` and `sacct -j <jobid>` give the rest. The script asks for one hour, Narval's minimum job length: give a longer run more with `sbatch --time` (a full run, about 12 h: `sbatch --time=16:00:00`). A job stopped by its time limit or by `scancel` continues from its last checkpoint when the same `sbatch` command is submitted again, with the same `BBE_RUN_DIR`; nothing resubmits it by itself.

## Tasks

| Task | Description |
|---|---|
| `fetch` | Retrieve every input; `--subject`/`--session` narrow the videos, `--{name}-source` symlinks an existing checkout |
| `fetch-algonauts` | Clone the release (tree only) at its pinned commit |
| `fetch-gamelogs` | Get the release's mario events tables and replay videos |
| `fetch-cneuromod` | Clone cneuromod.all (tree only) at its pinned commit |
| `fetch-stimuli` | Get the stable-retro integration of Super Mario Bros |
| `fetch-bk2` | Get the `.bk2` replays that spawn the PPO agent |
| `fetch-resnet-weights` | Download the ResNet-152 weights |
| `run` | Run every step in order; `--force` cleans first |
| `run-inputs` | Build each subject's model inputs from the videos and events |
| `run-split` | Split each subject's repetitions into training / validation / test |
| `run-spawns` | Write the PPO spawn sequences |
| `run-train-ppo` | Train the PPO agent; a stopped run resumes |
| `run-train-imitation` | Train each subject's Imitation model |
| `run-train-resnet` | Train each subject's ResNet proxy model |
| `run-untrained` | Make the Untrained model |
| `run-evaluate` | Evaluate PPO and Imitation behaviour, per checkpoint |
| `run-manifest` | List every checkpoint with its size and SHA-256 |
| `run-smoke` | Every step on one session, on CPU, in `work/smoke/` |
| `verify` | Check that code, config, data and docs still agree |
| `clean` | Remove all computed outputs |
| `clean-inputs` | Remove the model inputs |
| `clean-split` | Remove the splits |
| `clean-spawns` | Remove the PPO spawn sequences |
| `clean-models` | Remove every trained model and the lazy-load files |
| `clean-evaluate` | Remove the behaviour evaluation |
| `clean-smoke` | Remove what `run-smoke` wrote |
| `clean-source` | Remove the fetched datasets and weights |

`uv run invoke --help <task>` gives each task's options.

## Checks

```bash
uv run pytest          # unit tests; with run-smoke's data, also release vs emulator replay
uv run ruff check .    # lint
uv run invoke verify   # code, config, data and docs agree
```

## Folder structure

| Folder / File | Description |
|---|---|
| `analysis/` | The code: models, PPO environment, datamodules (ported), release reader and input builder (new) |
| `conf/` | Hyperparameters of each model and of the evaluation |
| `tests/` | Unit tests (pytest) |
| `slurm/` | Narval job scripts (GPU and CPU) and environment check (see "On Narval") |
| `requirements-narval.txt` | The Narval job's environment, frozen (not used by uv) |
| `notebooks/` | Jupyter notebooks for figures (none yet) |
| `source_data/` | Fetched datasets: see [`source_data/CONTENT.md`](source_data/CONTENT.md) |
| `output_data/` | Committed tables: see [`output_data/CONTENT.md`](output_data/CONTENT.md) |
| `tasks.py` | The invoke tasks |
| `invoke.yaml` | Paths, data sources and pins, smoke settings |
