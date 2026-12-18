# HUA for AgiBot A3

[中文说明](README_zh.md) · [Mac setup](MAC_HANDOFF.md) · [Body and assets](docs/a3.md) · [Policy](docs/sonic.md) · [Protocol](docs/protocol.md)

HUA runs AgiBot A3 in a MuJoCo kitchen. A vision model observes three current RGB views, calibration and proprioception, then commands the pelvis, wrists and ankles. SONIC A3-fast handles whole-body tracking. Two OmniPicker 3 tools are mounted. The left jaw is controllable and the right stays open.

## Set up

Use Python 3.12 in the project root. A local checkout includes the mesh files and CPU policy.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[a3]'
python -m hua.a3 check
```

## Run a fresh experiment

With a signed-in Codex CLI and access to GPT-6.2 Sol, the following command opens a fresh kitchen and allows up to three online decisions. Press **Start** or **Step**. Each decision sends the current simulated camera images, task, public observation and recent history to the selected service. Rejected proposals also consume a request. This uses your account quota.

```sh
python -m hua.a3 run --codex --limit 3 --viewer --viewer-port 0
```

The default goal is to move a beverage can from the table to the top shelf. Three decisions exercise the feedback loop. See the run's `verification.json` for placement checks. The `finish` action only ends the episode. The evaluator independently integrates recorded controls from a cold start. Use [the provider guide](docs/protocol.md) for a custom task or another model.

## Other modes

| Purpose | Command |
| --- | --- |
| Manual movement without a model | `python -m hua.a3 skydive` |
| Local scripted walking and jaw exercise | `python -m hua.a3 demo --viewer` |
| Automated offline exercise and verification | `bash tools/check_a3_offline.sh` |
| Print the decision schema | `python -m hua schema a3` |
| Check the separate historical R2V2 trace | `python -m hua replay examples/S6-D-T6/r2v2.json` |

See the [operator guide](docs/skydive_en.md) and [test instructions](AGENTS.md). The serial body and gripper contact parameters are simulation approximations. There is no hardware deployment path in this adapter. See [credits and licenses](NOTICE.md).
