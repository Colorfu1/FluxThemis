# PEAR pickup and alignment evaluation

FluxThemis schedules one episode per row of PEAR's published
`pickup_align_all.json`. The full run covers 163 `general_pickup` and
165 `align_blocks` cases. Each row specifies the robot configuration, layout
set, layout ID and simulator seed. A lost simulator process retries the same
row. The policy seed is assigned separately. [PEAR manifest](https://github.com/mit-han-lab/pear/blob/main/pear/envs/robodojo/configs/pickup_align_all.json)

## Prepare the two hosts

On the simulator host use the Isaac Python environment with the RoboDojo
checkout and its assets. `bash scripts/install_robodojo.sh` prepares this
environment. Make the upstream PEAR checkout importable in the same Python.
Only PEAR's simulator and manifest modules are used.

```bash
conda activate RoboDojo
export ROBODOJO_ROOT=/path/to/RoboDojo
export PEAR_ROOT=/path/to/pear
export PYTHONPATH="$PEAR_ROOT${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from pear.envs.robodojo.env import RoboDojoEnv'
```

On the model host, start the PEAR checkpoint's vLLM endpoint and the FluxVLA
ZMQ server with `configs/pear/qwen3_8_27b_pear_robodojo_inference.py` and
`--request-timeout-s 1500`. Set the reachable model address in
`configs/pear/remote.yaml` or pass `--server-endpoint tcp://HOST:15555` on the
simulator host. [FluxVLA serving instructions](https://github.com/FluxVLA/FluxVLA/blob/main/docs/pear.md)

## Run on the simulator host

```bash
bash scripts/run_evaluation.sh --config configs/pear/remote.yaml --smoke
bash scripts/run_evaluation.sh --config configs/pear/remote.yaml --full
```

With the supplied single-worker configuration, smoke uses the first pickup
layout. Full schedules the published manifest once, preserving the two
omitted pickup layouts. Keep the original layout files, including the two
skipped files. The simulator resolves layout IDs by their position in the
sorted file list, and preflight checks that order. The episode journal records the actual `pear_case`
and the native `env_end_reason`. FluxVLA's `summary.json` divides successes
by completed episodes and reports the scheduled count alongside that rate.
A complete full run contains 328 completed episodes.

## Model interface

Each request contains the instruction, head/left-wrist/right-wrist RGB views,
and `pear_state` measured by the native controller. Both the state vector and
the action row follow the upstream schema order. The left and right arms each
carry `x, y, z, roll, pitch, yaw`, followed by the left and right gripper
widths. Lengths are in centimetres and angles in radians. One prediction
returns one row of relative changes. The adapter passes that decision to
`RoboDojoEnv.step`, which can take multiple physics steps and reports the
terminal reward. Themis counts an episode as successful only when PEAR
returns the native success outcome.
