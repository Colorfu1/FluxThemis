# HandsOn Evaluation

FluxThemis runs the official `handson-eval-v1` `multi_task` benchmark over a
running FluxVLA ZMQ policy service through the unified
`scripts/run_evaluation.sh` launcher. Model selection, checkpoint loading,
normalization, and ZMQ serving remain on the FluxVLA side.

## 1. Prerequisites and installation

Prepare a dedicated Linux Python 3.11 environment with Isaac Sim 5.1.0.0,
Isaac Lab v2.3.2 (`isaaclab==0.54.2`), `ffmpeg`, an RTX-capable NVIDIA GPU,
and the host driver's OptiX denoiser weights at `/usr/share/nvidia/nvoptix.bin`.

Install a compatible HandsOn checkout and FluxThemis into the simulator
environment with [scripts/install_handson.sh](../scripts/install_handson.sh):

```bash
export HANDSON_PYTHON=/path/to/isaacsim-py311/bin/python
export HANDSON_ROOT=/path/to/HandsOn
bash scripts/install_handson.sh
```

## 2. Running evaluation

From the FluxVLA checkout on the model host, start the HandsOn OpenWAM-E2
70k service with the checkpoint, normalization statistics and UMT5 vocabulary
described in the [FluxVLA serving guide](https://github.com/FluxVLA/FluxVLA/blob/main/docs/remote_inference_serving.md).

```bash
NPROC_PER_NODE=1 bash scripts/distributed_zmq_server.sh \
    --config configs/openwam/handson_inference.py
```

From the FluxThemis checkout, run the simulator commands below. The client
sends the three RGB views, instruction and measured state in left-first
front-camera EEF58. FluxVLA returns 32 absolute, denormalized EEF58 targets.
FluxThemis restores world positions, wrist rotation vectors and right-first
finger order, then executes the first 16 EEF52 targets before replanning.

Set `model.host`, `model.port`, and `simulator.gpu_ids` in
[configs/handson/remote.yaml](../configs/handson/remote.yaml). The evaluation
settings are in [configs/handson/openwam.py](../configs/handson/openwam.py).

```bash
# Dry-run config check (CPU only)
bash scripts/run_evaluation.sh --config configs/handson/remote.yaml --smoke --dry-run

# Single-episode smoke test (t24_place_ball_in_bowl, candidate 0)
bash scripts/run_evaluation.sh --config configs/handson/remote.yaml --smoke

# Official handson-eval-v1 leaderboard evaluation (s4: 66 tasks, 5,800 trials, 6 passes/view)
bash scripts/run_evaluation.sh --config configs/handson/remote.yaml --full
```

- Add `--save-videos` to keep the three-view MP4s under `<run_dir>/native`.
- To enable resume, set `model.result_dir` to the service directory containing
  `model_identity.json` before the first run. Use `--resume <previous_run_dir>`
  with the same evaluation settings to continue in the original native
  suite directory. Leave `environment.output_dir` unset or set it to that
  original directory; changing it during resume is rejected. A retry waits
  for the previous native process for that candidate. Earlier completed
  attempts and reset rejections without an
  `ATTEMPT.json` receipt move to `superseded-attempt_*` in the candidate
  directory. Ordinary errors and partial attempts stay in place. Interrupted
  trials and trials with invalid receipts retain their scene cache.
- Multiple simulator GPUs can be listed in `simulator.gpu_ids`; each worker
  routes Vulkan rendering to its assigned physical GPU and coordinates
  candidate trials into `<run_dir>/native`.

### Development subsets (`s1` and `s2`)

Use `--full` with `--cfg-options` for development subsets so `remote.yaml`
does not override their task selection and quotas with its single-episode
defaults. The 3-pass subsets write `DEV_SUITE.json` instead of `SUITE.json`
and are not leaderboard submissions.

| Preset | Tasks | Trials / task | Episodes | Render passes / view |
| --- | --- | ---: | ---: | --- |
| `s1` | 10 Core tasks (`t03`, `t05`, `t09`, `t10`, `t14`, `t16`, `t21`, `t24`, `t32`, `t35`) | 20 | 200 | 3 |
| `s2` | Core-50 | 20 | 1,000 | 3 |
| `s4` (`--full` defaults) | Core-50 + Transfer-16 | 100 / 50 | 5,800 | 6 (official) |

```bash
# S1: 200 trials across 10 Core tasks
bash scripts/run_evaluation.sh --config configs/handson/remote.yaml --full \
  --cfg-options themis.evaluation.episodes_per_task=20 \
  themis.evaluation.environment.suite=s1 \
  themis.evaluation.environment.renders_per_view=3

# S2: 1,000 trials across all 50 Core tasks
bash scripts/run_evaluation.sh --config configs/handson/remote.yaml --full \
  --cfg-options themis.evaluation.episodes_per_task=20 \
  themis.evaluation.environment.suite=core \
  themis.evaluation.environment.renders_per_view=3
```

## 3. Packaging and verifying a leaderboard submission

The HandsOn Overall score gives each selected task equal weight. Each task's
rate uses its planned number of trials, including missing or invalid trials
as failures. Reset-rejected candidates are skipped. For a full run the
denominators are 100 per Core task and 50 per Transfer task. FluxThemis
records the official Overall, Core and Transfer scores under
`metrics.handson` in `result.json`. FluxVLA copies these to `handson` in
`summary.json`. Episode step counts come from executed simulator actions.

For a completed official 6-pass `--full` run (`<run_dir>/native`), summarize
and verify the submission bundle in `$HANDSON_ROOT`:

```bash
"$HANDSON_PYTHON" -m handson.evaluation.suite summarize \
  "<run_dir>/native" \
  --out "$HANDSON_ROOT/leaderboard/submissions/<YYYYMMDD>_<team>_<model>"
"$HANDSON_PYTHON" -m handson.evaluation.suite check \
  "$HANDSON_ROOT/leaderboard/submissions/<YYYYMMDD>_<team>_<model>" \
  --git-repo "$HANDSON_ROOT" --git-ref origin/main
```
