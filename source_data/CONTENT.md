# Source Data

Everything here is fetched by `invoke fetch` and gitignored, except this file and `MANIFEST.json` (what each asset resolved to, written by `fetch`).

## Access

All content is public and served **anonymously** over HTTP by the CONP RIA store (`conp-ria-storage-http`): no account or credential is needed. Without AWS credentials, the datasets' S3 remotes are marked ignored in the local clone, because git-annex can hang on them instead of falling back to HTTP. A file that fails to download warns and is listed in the dataset's `.fetch_failures.json`, so the next fetch does not retry it; delete that file to retry. If every file fails, check the network before suspecting permissions. A subject's data is identifiable only through what the release itself publishes (game play and parcel time series).

## `algonauts_2027.competitors/`

The [Algonauts 2027 competitors' release](https://github.com/courtois-neuromod/algonauts_2027.competitors) (CC0), a datalad dataset, cloned tree-only and checked out at the `commit` pinned in `invoke.yaml`. Only the `mario/gamelogs` subdataset is installed (`courtois-neuromod/mario`, branch `algonauts2027`), and only these files get content:

- `mario/gamelogs/sub-XX/ses-YYY/game_events/*_desc-annotated_events.tsv`: one table per run; `Repetition` rows (onset, duration, last frame, video) and `Action/*` rows (button held from `frame_start` to `frame_stop`), described in `mario/gamelogs/task-mario_events.json`;
- `mario/gamelogs/sub-XX/ses-YYY/game_replays/*_recording.mp4`: one video per repetition, 240 x 224, 60 fps.

## `cneuromod.all/`

[cneuromod.all](https://github.com/courtois-neuromod/cneuromod.all), a datalad superdataset, cloned tree-only at its pinned `commit`. Only its `mario/bids` subdataset is installed, for the 20 replays, one per training level, that spawn the PPO agent (`mario/bids/sub-01/ses-*/gamelogs/*.bk2`, chosen by `analysis.spawns.select`). The release has no `.bk2` files.

## `mario.stimuli/`

[mario.stimuli](https://github.com/courtois-neuromod/mario.stimuli), the stable-retro integration of Super Mario Bros (`SuperMarioBros-Nes/`: ROM, level save states, `data.json`), cloned at its pinned `commit`. It is cloned on its own rather than through cneuromod.all, whose pinned copy has a `data.json` without the `player_x_posHi`/`Lo` variables the PPO reward reads.

## `resnet152-f82ba261.pth`

torchvision's ResNet-152 `IMAGENET1K_V2` weights, downloaded from `download.pytorch.org`, used to make the targets of the ResNet proxy models.
