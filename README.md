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

### On a cluster

Tasks run the code directly, so they run on any machine; on a SLURM cluster, wrap one step per job, for example:

```bash
export INVOKE_WORK_DIR=$SCRATCH/bbe-training INVOKE_LAZY_DIR=$SLURM_TMPDIR/lazy
uv run invoke run-train-imitation --subject 02
```

Compute nodes often have no internet: run `invoke fetch` on a login node first.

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
| `run-train-ppo` | Train the PPO agent |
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
| `notebooks/` | Jupyter notebooks for figures (none yet) |
| `source_data/` | Fetched datasets: see [`source_data/CONTENT.md`](source_data/CONTENT.md) |
| `output_data/` | Committed tables: see [`output_data/CONTENT.md`](output_data/CONTENT.md) |
| `tasks.py` | The invoke tasks |
| `invoke.yaml` | Paths, data sources and pins, smoke settings |
