# Output Data

Small tables committed to git, read by the `encoding` component and the article. The large files (model inputs, checkpoints, evaluation videos) are in `work_dir` (default `work/`, gitignored); checkpoints are listed with their checksums in `checkpoints.tsv`.

## `repetitions.tsv`

One row per repetition whose video was built into the model inputs (`run-inputs`): `name`, `subject`, `session`, `run`, `level`, `rep`, `onset` and `duration` (s, from the start of the run), `n_frames`, `completed` (a `LevelCompleted` event inside it), `died` (a `PlayerDied/*` event inside it), `first_in_run`.

## `splits/split_sub-XX.json`

Each subject's `training`, `validation` and `test` lists of repetition names, over the 20 training levels (`run-split`). The out-of-distribution set is every repetition of `w5l1` and `w6l3`.

## `spawns.tsv`

The repetition whose `.bk2` spawns the PPO agent on each training level (`run-spawns`): `level`, `name`, `bk2` (path in cneuromod.all's `mario/bids`), `first_in_run`.

## `ppo_loss.tsv`

PPO losses averaged over the minibatches of each episode (`run-train-ppo`): `episode`, `actor_loss`, `critic_loss`, `entropy_loss`, `total_loss`.

## `checkpoints.tsv`

Every checkpoint in `work_dir/models/` (`run-manifest`): `model` (`ppo`, `imitation`, `resnet`, `untrained`), `subject`, `path` (relative to `models/`), `bytes`, `sha256`.

## `behaviour/similarity.tsv`

Similarity of model and human button presses, per checkpoint (`run-evaluate`): `model`, `subject`, `checkpoint`, `split` (`validation`, `test`, `ood`), `run` (repetition), `button`, `accuracy`, `f1`. For Imitation models the OOD rows are in `test` (decision 0006).

## `behaviour/free_play.tsv`

Free play on each level, per checkpoint (`run-evaluate`): `model`, `subject`, `checkpoint`, `level`, `game`, `life`, `max_x` (furthest horizontal position of the life), `died`.

## `PROVENANCE.json`

What produced these tables: commit, environment, inputs, checksums (written by `run`).
